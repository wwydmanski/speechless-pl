#!/usr/bin/env python3
"""Zero-cost local CPU Polish video ingestion -> uploads shards directly to Modal Volume.

Runs 100% on local CPU (no Modal GPU spend):
  1. Fetches Polish talking-head chunks from Sejm API (direct HLS) and/or YouTube URLs.
  2. Transcribes with faster-whisper (small, int8 on CPU) with Polish VAD.
  3. Extracts Speechless-exact 96x96 grayscale lip & face crops at 25fps via MediaPipe.
  4. Uploads <hash>.tar + <hash>.index.json directly to Modal Volume `speechless-pl-data:/shards/`
     and deletes all local temporary files immediately to keep disk usage tiny (<500 MB).

Usage:
    .venv-ingest/bin/python3 training/local_ingest.py --max-chunks 80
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


def list_existing_remote_shards() -> set[str]:
    res = subprocess.run(["modal", "volume", "ls", DATA_VOL, "/shards"], capture_output=True, text=True)
    hashes = set()
    for line in res.stdout.splitlines():
        name = Path(line.strip()).name
        if name.endswith(".index.json"):
            hashes.add(name[:-len(".index.json")])
    return hashes


def expand_sejm_chunks(
    terms: list[tuple[str, str, str]],
    chunk_sec: int = 900,
    chunks_per_session: int = 6,
    max_chunks: int = 100,
) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for term, since, till in terms:
        api = f"https://api.sejm.gov.pl/sejm/{term}/videos?limit=100&type=posiedzenie&since={since}&till={till}"
        try:
            with urllib.request.urlopen(api, timeout=30) as resp:
                sessions = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[local_ingest] failed to query {api}: {e}", flush=True)
            continue
        for s in sessions:
            link = s.get("videoLink")
            if not link or ".m3u8" not in link:
                continue
            for c in range(chunks_per_session):
                ss = 300 + c * chunk_sec
                u = f"{link}#ss={ss}&t={chunk_sec}"
                if u not in seen:
                    seen.add(u)
                    urls.append(u)
                    if len(urls) >= max_chunks:
                        return urls
    return urls


def process_chunk(
    video_url: str,
    whisper,
    landmarks_path: Path,
    crop_params: CropParams,
) -> tuple[int, float]:
    vid_hash = hashlib.sha1(video_url.encode("utf-8")).hexdigest()[:12]
    with tempfile.TemporaryDirectory(prefix=f"sp_{vid_hash}_") as td:
        tmp = Path(td)
        raw_mp4 = tmp / "raw.mp4"
        fps25_mp4 = tmp / "video_25fps.mp4"
        audio_wav = tmp / "audio_16k.wav"

        if ".m3u8" in video_url:
            base_url, _, frag = video_url.partition("#")
            ss_arg, t_arg = [], []
            for kv in frag.split("&"):
                if kv.startswith("ss="):
                    ss_arg = ["-ss", kv[3:]]
                elif kv.startswith("t="):
                    t_arg = ["-t", kv[2:]]
            dl = subprocess.run(
                ["ffmpeg", "-y", *ss_arg, "-i", base_url, *t_arg,
                 "-c", "copy", "-bsf:a", "aac_adtstoasc", str(raw_mp4)],
                capture_output=True, text=True,
            )
        else:
            dl = subprocess.run(
                ["yt-dlp", "--no-playlist",
                 "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]",
                 "--merge-output-format", "mp4", "--max-filesize", "400M",
                 "-o", str(raw_mp4), video_url],
                capture_output=True, text=True,
            )
        if dl.returncode != 0 or not raw_mp4.is_file():
            print(f"[local_ingest] {vid_hash}: download failed", flush=True)
            return 0, 0.0

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-r", "25", "-vf", "scale=-2:480",
             "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", str(fps25_mp4)],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-ac", "1", "-ar", "16000", "-vn", str(audio_wav)],
            check=True, capture_output=True,
        )
        # Free raw_mp4 immediately to minimize disk usage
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
            if getattr(seg, "avg_logprob", 0.0) < -0.7 or getattr(seg, "no_speech_prob", 0.0) > 0.5:
                continue
            utterances.append((max(0.0, seg.start - 0.12), seg.end + 0.12, clean))

        if not utterances:
            print(f"[local_ingest] {vid_hash}: 0 valid utterances", flush=True)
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
                    grays, raw_anchors, mouth_openings = [], [], []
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
                        else:
                            raw_anchors.append(None)

                    if len(grays) < 15 or detected / len(grays) < 0.92:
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
                        "video_id": vid_hash,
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
            print(f"[local_ingest] {vid_hash}: 0 clips passed face/motion filter", flush=True)
            return 0, 0.0

        meta_local.write_text(json.dumps(index_entries, ensure_ascii=False, indent=2), encoding="utf-8")
        # Upload directly to Modal Volume (free, zero compute cost!)
        subprocess.run(
            ["modal", "volume", "put", "--force", DATA_VOL, str(shard_local), f"/shards/{vid_hash}.tar"],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["modal", "volume", "put", "--force", DATA_VOL, str(meta_local), f"/shards/{vid_hash}.index.json"],
            check=True, capture_output=True,
        )
        secs = sum(e["duration"] for e in index_entries)
        print(f"[local_ingest] {vid_hash}: uploaded {len(index_entries)} clips ({secs/60:.1f} min)", flush=True)
        return len(index_entries), secs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-chunks", type=int, default=80)
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--cpu-threads", type=int, default=6)
    ap.add_argument("--landmarks", type=Path, default=ROOT / "training/landmarks.task")
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    existing = list_existing_remote_shards()
    print(f"[local_ingest] {len(existing)} shards already on Modal Volume", flush=True)

    # Pull older Sejm term10 (2023-11 to 2024-05) and term9 (2022-2023) so we add NEW sessions!
    terms = [
        ("term10", "2023-11-01", "2024-05-31"),
        ("term9", "2022-06-01", "2023-10-31"),
        ("term10", "2024-06-01", "2025-12-31"),
    ]
    candidates = expand_sejm_chunks(terms, chunk_sec=900, chunks_per_session=6, max_chunks=args.max_chunks * 3)
    todo = [u for u in candidates if hashlib.sha1(u.encode("utf-8")).hexdigest()[:12] not in existing][:args.max_chunks]
    print(f"[local_ingest] queued {len(todo)} new chunks (0$ Modal GPU!)", flush=True)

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
    for i, url in enumerate(todo, start=1):
        try:
            c, s = process_chunk(url, whisper, args.landmarks, crop_params)
            total_clips += c
            total_secs += s
            print(f"[local_ingest] progress {i}/{len(todo)} | cumulative new: {total_clips} clips ({total_secs/3600:.2f} h)", flush=True)
        except Exception as e:
            print(f"[local_ingest] error on chunk {i}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
