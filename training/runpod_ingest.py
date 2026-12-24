#!/usr/bin/env python3
"""High-speed GPU Polish close-up webcam ingestion for RunPod.

1. Queries Polish Twitch streamers across conversational categories (Just Chatting,
   Talk Shows & Podcasts, IRL, Music, Art, Special Events).
2. Runs a 1-SECOND 1-frame HLS probe BEFORE downloading any video — rejects tiny
   corner facecams in 1s instead of wasting minutes downloading 10-min chunks!
3. For each verified close-up Polish speaker (eye_span >= 38 px at 720p), downloads
   up to N spaced 10-min chunks, transcribes with faster-whisper large-v3-turbo on
   GPU, aligns lips/face with Speechless's exact MediaPipe pipeline, and writes
   shards directly to --shards-dir.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import threading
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
TWITCH_CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"


VERIFIED_SEED_SPEAKERS = [
    "awizotv", "b4jeczk4", "bernaska", "blachu_", "diabucha", "diskelheit",
    "domimazurek", "laczuparynka", "lupisora", "motylkowa_", "mrdzinold",
    "mrs_nocka", "naoriaa_", "navcia", "nieuczesana", "niiightm4r3",
    "rojek_san", "rudyxk", "snakeiter1", "springfield__art", "suberami",
    "tamae_", "yomis_", "zwierzaaak",
]


def query_polish_vods(max_streamers: int = 100) -> list[tuple[str, str, int]]:
    """Return list of (vod_id, speaker_login, length_sec) from verified seed speakers + live Polish categories."""
    categories = [
        "Just Chatting", "Talk Shows & Podcasts", "IRL", "Music",
        "Art", "Special Events", "Food & Drink", "ASMR",
    ]
    vods: list[tuple[str, str, int]] = []
    seen_vods: set[str] = set()

    # 1. Pull up to 10 archived VODs from each already-verified close-up Polish webcam speaker
    for login in VERIFIED_SEED_SPEAKERS:
        query = (
            f'{{ user(login: "{login}") {{ '
            'videos(first: 10, type: ARCHIVE) { edges { node { id lengthSeconds } } } } }'
        )
        req = urllib.request.Request(
            "https://gql.twitch.tv/gql",
            data=json.dumps({"query": query}).encode("utf-8"),
            headers={"Client-Id": TWITCH_CLIENT_ID, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            edges = (((data.get("data") or {}).get("user") or {}).get("videos") or {}).get("edges") or []
            for v in edges:
                node = v.get("node") or {}
                vid = node.get("id")
                length = int(node.get("lengthSeconds") or 0)
                if vid and vid not in seen_vods and length >= 900:
                    seen_vods.add(vid)
                    vods.append((vid, login, length))
        except Exception:
            continue

    # 2. Discover new Polish speakers currently live across conversational categories
    for cat in categories:
        query = (
            '{ game(name: "' + cat + '") { '
            f'streams(first: {max_streamers}, options: {{languages: ["PL"]}}) {{ '
            'edges { node { broadcaster { login videos(first: 6, type: ARCHIVE) { '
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
            print(f"[ingest] Twitch GQL error ({cat}): {e}", flush=True)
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
    return vods


def resolve_hls(vod_id: str) -> str | None:
    res = subprocess.run(
        ["yt-dlp", "-f", "720p60/720p30/480p30/best[height<=720]", "-g", f"https://www.twitch.tv/videos/{vod_id}"],
        capture_output=True, text=True, timeout=45,
    )
    for line in res.stdout.splitlines():
        if line.strip().startswith("http"):
            return line.strip()
    return None


def fast_probe_vod(vod_id: str, login: str, length: int, landmarks_path: Path, min_eye_span: float) -> tuple[str, str, str, int] | None:
    """1-second single-frame probe at 2 timestamps directly from HLS (zero full-video download!)."""
    hls = resolve_hls(vod_id)
    if not hls:
        return None
    tracker = FaceTracker(landmarks_path)
    try:
        for idx, frac in enumerate((0.25, 0.55)):
            ss = max(180, int(length * frac))
            res = subprocess.run(
                ["ffmpeg", "-y", "-rw_timeout", "10000000", "-ss", str(ss), "-i", hls,
                 "-frames:v", "1", "-vf", "scale=-2:720", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                capture_output=True, timeout=25,
            )
            if res.returncode != 0 or not res.stdout:
                continue
            frame = cv2.imdecode(np.frombuffer(res.stdout, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            lm = tracker.detect(frame, (idx + 1) * 5000)
            if lm is not None and float(np.linalg.norm(lm[33] - lm[263])) >= min_eye_span:
                return (vod_id, login, hls, length)
    except Exception:
        return None
    finally:
        tracker.close()
    return None


def process_chunk(
    vod_id: str,
    login: str,
    hls: str,
    ss: int,
    chunk_sec: int,
    whisper,
    whisper_lock: threading.Lock,
    landmarks_path: Path,
    crop_params: CropParams,
    shards_dir: Path,
    min_eye_span: float,
) -> tuple[int, float]:
    url_key = f"https://www.twitch.tv/videos/{vod_id}#ss={ss}&t={chunk_sec}"
    vid_hash = hashlib.sha1(url_key.encode("utf-8")).hexdigest()[:12]
    shard_path = shards_dir / f"{vid_hash}.tar"
    meta_path = shards_dir / f"{vid_hash}.index.json"
    if shard_path.is_file() and meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        return len(existing), sum(e["duration"] for e in existing)

    with tempfile.TemporaryDirectory(prefix=f"rp_{vid_hash}_") as td:
        tmp = Path(td)
        raw_mp4 = tmp / "raw.mp4"
        fps25_mp4 = tmp / "video_25fps.mp4"
        audio_wav = tmp / "audio_16k.wav"

        dl = subprocess.run(
            ["ffmpeg", "-y", "-rw_timeout", "15000000", "-ss", str(ss), "-i", hls, "-t", str(chunk_sec),
             "-c", "copy", "-bsf:a", "aac_adtstoasc", str(raw_mp4)],
            capture_output=True, text=True, timeout=180,
        )
        if dl.returncode != 0 or not raw_mp4.is_file():
            return 0, 0.0

        subprocess.run(
            ["ffmpeg", "-y", "-threads", "2", "-i", str(raw_mp4), "-r", "25", "-vf", "scale=-2:720",
             "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-threads", "2", str(fps25_mp4)],
            check=True, capture_output=True, timeout=300,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-ac", "1", "-ar", "16000", "-vn", str(audio_wav)],
            check=True, capture_output=True, timeout=90,
        )
        raw_mp4.unlink(missing_ok=True)

        with wave.open(str(audio_wav), "rb") as wf:
            audio_np = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        audio_wav.unlink(missing_ok=True)

        with whisper_lock:
            segments, _ = whisper.transcribe(
                audio_np, language="pl", beam_size=5, vad_filter=True, word_timestamps=False
            )
            segments = list(segments)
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
            return 0, 0.0

        cap = cv2.VideoCapture(str(fps25_mp4))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        index_entries = []
        tracker = FaceTracker(landmarks_path)
        monotonic_ts = 0
        tmp_tar = tmp / f"{vid_hash}.tar"
        try:
            with tarfile.open(tmp_tar, "w") as tf:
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
                    if not eye_spans or float(np.median(eye_spans)) < min_eye_span:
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
                        "video_id": f"tw_{login}_{vid_hash}",
                        "source": "twitch_pl",
                        "text": text,
                        "frames": int(lips.shape[0]),
                        "duration": round(lips.shape[0] / 25.0, 2),
                    }
                    mb = json.dumps(meta, ensure_ascii=False).encode("utf-8")
                    info = tarfile.TarInfo(name=f"{key}.json")
                    info.size = len(mb)
                    tf.addfile(info, io.BytesIO(mb))
                    index_entries.append({**meta, "shard": str(shard_path)})
        finally:
            tracker.close()
            cap.release()

        if not index_entries:
            return 0, 0.0

        import shutil
        shutil.move(str(tmp_tar), str(shard_path))
        meta_path.write_text(json.dumps(index_entries, ensure_ascii=False, indent=2), encoding="utf-8")
        secs = sum(e["duration"] for e in index_entries)
        print(f"[ingest] {vid_hash} ({login}): saved {len(index_entries)} clips ({secs/60:.1f} min)", flush=True)
        return len(index_entries), secs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--landmarks", type=Path, required=True)
    ap.add_argument("--target-hours", type=float, default=8.0)
    ap.add_argument("--chunks-per-vod", type=int, default=6)
    ap.add_argument("--chunk-sec", type=int, default=600)
    ap.add_argument("--min-eye-span", type=float, default=38.0)
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    args.shards_dir.mkdir(parents=True, exist_ok=True)
    vods = query_polish_vods(max_streamers=80)
    print(f"[ingest] found {len(vods)} candidate Polish VODs — running fast 1-second close-up probes...", flush=True)

    verified = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fast_probe_vod, vid, login, length, args.landmarks, args.min_eye_span)
                for vid, login, length in vods]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                verified.append(res)
    speakers = sorted({v[1] for v in verified})
    print(f"[ingest] {len(verified)} verified close-up webcam VODs across {len(speakers)} speakers: {speakers[:15]}", flush=True)

    # Interleave across speakers so we maximize speaker diversity
    jobs = []
    for c in range(args.chunks_per_vod):
        for vid, login, hls, length in verified:
            ss = 300 + c * max(args.chunk_sec, (length - 600) // max(1, args.chunks_per_vod))
            if ss + args.chunk_sec <= length:
                jobs.append((vid, login, hls, ss))

    whisper = WhisperModel(args.whisper_model, device="cuda", compute_type="float16")
    whisper_lock = threading.Lock()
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
    done = 0
    stop_event = threading.Event()

    def run_one(job):
        if stop_event.is_set():
            return 0, 0.0
        vid, login, hls, ss = job
        try:
            return process_chunk(
                vid, login, hls, ss, args.chunk_sec, whisper, whisper_lock,
                args.landmarks, crop_params, args.shards_dir, args.min_eye_span,
            )
        except Exception as e:
            print(f"[ingest] error on {vid} ({login}): {type(e).__name__}: {e}", flush=True)
            return 0, 0.0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, job) for job in jobs]
        for fut in as_completed(futs):
            c, s = fut.result()
            done += 1
            total_clips += c
            total_secs += s
            if c > 0 or done % 10 == 0:
                print(f"[ingest] {done}/{len(jobs)} | cumulative webcam PL: {total_clips} clips ({total_secs/3600:.2f} h / {args.target_hours:.1f} h)", flush=True)
            if total_secs / 3600.0 >= args.target_hours and not stop_event.is_set():
                print("[ingest] reached target hours! Stopping remaining jobs...", flush=True)
                stop_event.set()


if __name__ == "__main__":
    main()
