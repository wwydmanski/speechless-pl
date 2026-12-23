#!/usr/bin/env python3
"""Zero-cost local CPU diverse Polish webcam/talking-head ingestion -> Modal Volume.

Pulls diverse everyday conversational Polish from Twitch 'Just Chatting' &
'Talk Shows & Podcasts' VODs (close-up desk webcams matching MacBook IRL usage,
male & female speakers, natural everyday Polish — zero YouTube bot blocks!).

Filters strictly for crisp close-up faces (interocular span >= 38 px at 720p)
and active lip motion, runs Speechless's exact MediaPipe alignment at 25 fps,
and uploads shards directly to Modal Volume `speechless-pl-data:/shards/`.

Usage:
    nice -n 10 .venv-ingest/bin/python3 -u training/local_ingest.py --max-chunks 80
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import wave

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Engine"))
sys.path.insert(0, str(ROOT / "training"))

from flanchors import anchors, interpolate, mouth_open
from flcrops import CropParams, face_crops, lip_crops
from flface import FaceTracker
from text_norm import normalize_polish

LIP_REF = [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]]
DATA_VOL = "speechless-pl-data"
REMOTE_SHARDS_DIR = "/data/shards"
TWITCH_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"
YTDLP_BIN = str(ROOT / ".venv-ingest/bin/yt-dlp")


def list_existing_remote_shards() -> set[str]:
    res = subprocess.run(["modal", "volume", "ls", DATA_VOL, "/shards"], capture_output=True, text=True)
    hashes = set()
    for line in res.stdout.splitlines():
        name = Path(line.strip()).name
        if name.endswith(".index.json"):
            hashes.add(name[:-len(".index.json")])
    return hashes


def query_twitch_pl_vods(max_streamers: int = 40, chunks_per_vod: int = 3, chunk_sec: int = 600) -> list[tuple[str, str]]:
    """Return list of (stable_chunk_id_url, speaker_login) for Polish Just Chatting & Talk Show VODs."""
    categories = ["Just Chatting", "Talk Shows & Podcasts", "IRL"]
    vods: list[tuple[str, str, int]] = []
    seen_vods: set[str] = set()

    for cat in categories:
        query = (
            '{ game(name: "' + cat + '") { '
            f'streams(first: {max_streamers}, options: {{languages: ["PL"]}}) {{ '
            'edges { node { broadcaster { login videos(first: 2, type: ARCHIVE) { '
            'edges { node { id lengthSeconds } } } } } } } } }'
        )
        req = urllib.request.Request(
            "https://gql.twitch.tv/gql",
            data=json.dumps({"query": query}).encode("utf-8"),
            headers={"Client-Id": TWITCH_CLIENT_ID, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[local_ingest] Twitch GQL error for {cat}: {e}", flush=True)
            continue

        edges = (((data.get("data") or {}).get("game") or {}).get("streams") or {}).get("edges") or []
        for edge in edges:
            bc = (edge.get("node") or {}).get("broadcaster") or {}
            login = bc.get("login", "unknown")
            for v in (bc.get("videos") or {}).get("edges") or []:
                node = v.get("node") or {}
                vid = node.get("id")
                length = int(node.get("lengthSeconds") or 0)
                if vid and vid not in seen_vods and length >= 900:
                    seen_vods.add(vid)
                    vods.append((vid, login, length))

    # Interleave across different streamers so we get maximum speaker diversity first!
    chunks: list[tuple[str, str]] = []
    for c in range(chunks_per_vod):
        for vid, login, length in vods:
            # Sample spaced 10-min segments starting after 5 min intro
            ss = 300 + c * max(chunk_sec, (length - 600) // max(1, chunks_per_vod))
            if ss + chunk_sec <= length:
                chunks.append((f"https://www.twitch.tv/videos/{vid}#ss={ss}&t={chunk_sec}", login))
    return chunks


def resolve_hls(url: str) -> tuple[str | None, list[str], list[str]]:
    base_url, _, frag = url.partition("#")
    ss_arg, t_arg = [], []
    for kv in frag.split("&"):
        if kv.startswith("ss="):
            ss_arg = ["-ss", kv[3:]]
        elif kv.startswith("t="):
            t_arg = ["-t", kv[2:]]
    if ".m3u8" in base_url:
        return base_url, ss_arg, t_arg
    res = subprocess.run(
        [YTDLP_BIN, "-f", "720p60/720p30/480p30/best[height<=720]", "-g", base_url],
        capture_output=True, text=True, timeout=60,
    )
    for line in res.stdout.splitlines():
        if line.strip().startswith("http"):
            return line.strip(), ss_arg, t_arg
    return None, ss_arg, t_arg


def process_chunk(
    video_url: str,
    speaker: str,
    whisper,
    landmarks_path: Path,
    crop_params: CropParams,
    min_eye_span_px: float = 38.0,
) -> tuple[int, float]:
    vid_hash = hashlib.sha1(video_url.encode("utf-8")).hexdigest()[:12]
    hls_url, ss_arg, t_arg = resolve_hls(video_url)
    if not hls_url:
        print(f"[local_ingest] {vid_hash} ({speaker}): failed to resolve HLS", flush=True)
        return 0, 0.0

    with tempfile.TemporaryDirectory(prefix=f"sp_{vid_hash}_") as td:
        tmp = Path(td)
        raw_mp4 = tmp / "raw.mp4"
        fps25_mp4 = tmp / "video_25fps.mp4"
        audio_wav = tmp / "audio_16k.wav"

        dl = subprocess.run(
            ["ffmpeg", "-y", "-rw_timeout", "15000000", *ss_arg, "-i", hls_url, *t_arg,
             "-c", "copy", "-bsf:a", "aac_adtstoasc", str(raw_mp4)],
            capture_output=True, text=True, timeout=240,
        )
        if dl.returncode != 0 or not raw_mp4.is_file():
            print(f"[local_ingest] {vid_hash} ({speaker}): download failed", flush=True)
            return 0, 0.0

        # Keep 720p resolution so webcam lip crops are razor-sharp (matching MacBook IRL!)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-r", "25", "-vf", "scale=-2:720",
             "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", str(fps25_mp4)],
            check=True, capture_output=True, timeout=300,
        )

        # Fast 8-frame close-up face pre-check BEFORE running Whisper (skips tiny corner cams in ~2s!)
        probe_cap = cv2.VideoCapture(str(fps25_mp4))
        probe_total = int(probe_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        probe_tracker = FaceTracker(landmarks_path)
        probe_hits = 0
        try:
            for p_idx in range(8):
                probe_cap.set(cv2.CAP_PROP_POS_FRAMES, int((p_idx + 1) * probe_total / 9))
                ok, frame = probe_cap.read()
                if not ok:
                    continue
                lm = probe_tracker.detect(frame, (p_idx + 1) * 5000)
                if lm is not None and float(np.linalg.norm(lm[33] - lm[263])) >= min_eye_span_px:
                    probe_hits += 1
        finally:
            probe_tracker.close()
            probe_cap.release()
        if probe_hits < 2:
            print(f"[local_ingest] {vid_hash} ({speaker}): skipped (no close-up facecam in probe: {probe_hits}/8)", flush=True)
            return 0, 0.0

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-ac", "1", "-ar", "16000", "-vn", str(audio_wav)],
            check=True, capture_output=True, timeout=120,
        )
        raw_mp4.unlink(missing_ok=True)

        with wave.open(str(audio_wav), "rb") as wf:
            audio_np = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        audio_wav.unlink(missing_ok=True)

        segments, _ = whisper.transcribe(
            audio_np, language="pl", beam_size=3, vad_filter=True, word_timestamps=False
        )
        utterances = []
        for seg in segments:
            dur = seg.end - seg.start
            if dur < 1.0 or dur > 12.0:
                continue
            clean = normalize_polish(seg.text)
            if not clean:
                continue
            if getattr(seg, "avg_logprob", 0.0) < -0.65 or getattr(seg, "no_speech_prob", 0.0) > 0.45:
                continue
            utterances.append((max(0.0, seg.start - 0.12), seg.end + 0.12, clean))

        if not utterances:
            print(f"[local_ingest] {vid_hash} ({speaker}): 0 valid utterances", flush=True)
            return 0, 0.0

        cap = cv2.VideoCapture(str(fps25_mp4))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        index_entries = []
        shard_local = tmp / f"{vid_hash}.tar"
        meta_local = tmp / f"{vid_hash}.index.json"
        remote_shard_path = f"{REMOTE_SHARDS_DIR}/{vid_hash}.tar"

        tracker = FaceTracker(landmarks_path)
        monotonic_ts = 0
        try:
            with tarfile.open(shard_local, "w") as tf:
                for idx, (start_s, end_s, text) in enumerate(utterances):
                    f_start = max(0, int(round(start_s * 25)))
                    f_end = min(total_frames, int(round(end_s * 25)))
                    n_frames = f_end - f_start
                    if n_frames < 15 or n_frames > 350:
                        continue

                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
                    grays, raw_anchors, mouth_openings, eye_spans = [], [], [], []
                    detected = 0
                    monotonic_ts += 5000
                    for _ in range(n_frames):
                        ok, frame = cap.read()
                        if not ok:
                            break
                        monotonic_ts += 40
                        lm = tracker.detect(frame, monotonic_ts)
                        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                        if lm is not None:
                            detected += 1
                            raw_anchors.append(anchors(lm))
                            mouth_openings.append(mouth_open(lm))
                            eye_spans.append(float(np.linalg.norm(lm[33] - lm[263])))
                        else:
                            raw_anchors.append(None)

                    if len(grays) < 15 or detected / len(grays) < 0.92:
                        continue
                    # Reject tiny blurred corner webcams; keep crisp close-up faces!
                    if not eye_spans or float(np.median(eye_spans)) < min_eye_span_px:
                        continue
                    if len(mouth_openings) < 10 or (max(mouth_openings) - min(mouth_openings)) < 0.035:
                        continue

                    interp = interpolate(raw_anchors)
                    if interp is None:
                        continue
                    lips = lip_crops(grays, interp, crop_params)
                    faces = face_crops(grays, interp, crop_params)

                    key = f"{vid_hash}_{idx:05d}"
                    for suffix, arr in ((".lip.npy", lips), (".face.npy", faces)):
                        buf = io.BytesIO()
                        np.save(buf, arr)
                        data = buf.getvalue()
                        info = tarfile.TarInfo(name=f"{key}{suffix}")
                        info.size = len(data)
                        tf.addfile(info, io.BytesIO(data))

                    meta = {
                        "key": key,
                        "video_id": f"tw_{speaker}_{vid_hash}",
                        "source": "twitch_pl",
                        "text": text,
                        "frames": int(lips.shape[0]),
                        "duration": round(lips.shape[0] / 25.0, 2),
                    }
                    mb = json.dumps(meta, ensure_ascii=False).encode("utf-8")
                    info = tarfile.TarInfo(name=f"{key}.json")
                    info.size = len(mb)
                    tf.addfile(info, io.BytesIO(mb))
                    index_entries.append({**meta, "shard": remote_shard_path})
        finally:
            tracker.close()
            cap.release()

        if not index_entries:
            print(f"[local_ingest] {vid_hash} ({speaker}): 0 clips passed close-up face/motion filter", flush=True)
            return 0, 0.0

        meta_local.write_text(json.dumps(index_entries, ensure_ascii=False, indent=2), encoding="utf-8")
        subprocess.run(
            ["modal", "volume", "put", "--force", DATA_VOL, str(shard_local), f"/shards/{vid_hash}.tar"],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["modal", "volume", "put", "--force", DATA_VOL, str(meta_local), f"/shards/{vid_hash}.index.json"],
            check=True, capture_output=True,
        )
        secs = sum(e["duration"] for e in index_entries)
        print(f"[local_ingest] {vid_hash} ({speaker}): uploaded {len(index_entries)} clips ({secs/60:.1f} min)", flush=True)
        return len(index_entries), secs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-chunks", type=int, default=80)
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--landmarks", type=Path, default=ROOT / "training/landmarks.task")
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    existing = list_existing_remote_shards()
    print(f"[local_ingest] {len(existing)} shards already on Modal Volume", flush=True)

    candidates = query_twitch_pl_vods(max_streamers=40, chunks_per_vod=3, chunk_sec=600)
    todo = [
        (u, spk) for u, spk in candidates
        if hashlib.sha1(u.encode("utf-8")).hexdigest()[:12] not in existing
    ][:args.max_chunks]
    speakers = sorted({spk for _, spk in todo})
    print(f"[local_ingest] queued {len(todo)} Polish Twitch webcam chunks across {len(speakers)} speakers (0$ Modal!)", flush=True)

    whisper = WhisperModel(args.whisper_model, device="cpu", compute_type="int8", cpu_threads=args.cpu_threads)
    crop_params = CropParams(
        size=96,
        lip_reference=np.asarray(LIP_REF, dtype=np.float32),
        face_reference=np.asarray(LIP_REF, dtype=np.float32),
        reference_canvas=256,
        face_canvas=256,
        smoothing_window=12,
    )

    total_clips = 0
    total_secs = 0.0
    for i, (url, spk) in enumerate(todo, start=1):
        try:
            c, s = process_chunk(url, spk, whisper, args.landmarks, crop_params)
            total_clips += c
            total_secs += s
            print(f"[local_ingest] progress {i}/{len(todo)} | cumulative new webcam PL: {total_clips} clips ({total_secs/3600:.2f} h)", flush=True)
        except Exception as e:
            print(f"[local_ingest] error on chunk {i} ({spk}): {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
