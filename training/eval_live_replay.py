#!/usr/bin/env python3
"""Emulate a real MacBook webcam session through Speechless's exact Engine/live.py protocol.

Feeds a real .mp4/.mov video file (e.g. a Mac Photo Booth clip or unseen webcam video)
as big-endian UInt32-prefixed JPEGs over stdin to Engine/live.py — exercising the EXACT
same live Capture motion detector, 13-frame crop smoother, frames25 resampler, FLARE
encoder, fast_beam decoder, and Polish ONNX punctuator that run on macOS!

Usage:
    python3 training/eval_live_replay.py \
        --video /path/to/test_clip.mp4 \
        --assets .build/flare-large-pl \
        --ref "cześć czy możemy przełożyć spotkanie na piątek"
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from text_norm import compute_wer_cer, normalize_polish


def run_live_replay(video_path: Path, assets_dir: Path, python_bin: str = sys.executable) -> dict:
    env = os.environ.copy()
    env["SPEECHLESS_ASSETS"] = str(assets_dir.resolve())
    env["SPEECHLESS_PUNCTUATION"] = "1"
    env["LIVE_REPLAY_FPS"] = "25"

    proc = subprocess.Popen(
        [python_bin, "-B", "-u", str(ROOT / "Engine/live.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    ready = threading.Event()
    boundary = threading.Event()
    events: list[dict] = []
    finals: list[str] = []
    partials: list[str] = []
    formatted_text = None
    formatted_done = threading.Event()

    def reader() -> None:
        nonlocal formatted_text
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            events.append(ev)
            kind = ev.get("event")
            if kind == "ready":
                ready.set()
            elif kind == "partial" and ev.get("text"):
                partials.append(ev["text"])
            elif kind == "final" and ev.get("text"):
                finals.append(ev["text"])
            elif kind == "boundary":
                boundary.set()
            elif kind == "formatted":
                formatted_text = ev.get("text")
                formatted_done.set()

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    if not ready.wait(timeout=60):
        proc.kill()
        raise RuntimeError("Engine/live.py did not emit ready within 60s")

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx = 0
    sent = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Downsample/keep ~25-30 fps JPEG stream just like Camera.swift
        ok_enc, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok_enc:
            data = jpg.tobytes()
            pts_us = int(round((frame_idx / fps) * 1_000_000))
            header = struct.pack(">IQ", len(data) | 0x8000_0000, pts_us)
            proc.stdin.write(header + data)
            proc.stdin.flush()
            sent += 1
        frame_idx += 1
    cap.release()

    # Send opcode 5 (queue full-phrase finish with beam=10) and wait for boundary + final
    proc.stdin.write(struct.pack(">I", 5))
    proc.stdin.flush()
    boundary.wait(timeout=30)

    # Wait briefly for final_worker to emit all pending finals
    import time
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        pending_ids = {e["id"] for e in events if e.get("event") == "pending"}
        final_ids = {e["id"] for e in events if e.get("event") == "final"}
        if pending_ids <= final_ids:
            break
        time.sleep(0.1)

    raw_text = " ".join(finals).strip()
    if raw_text:
        payload = json.dumps({"id": 1, "text": raw_text}, ensure_ascii=False).encode("utf-8")
        proc.stdin.write(struct.pack(">II", 6, len(payload)) + payload)
        proc.stdin.flush()
        formatted_done.wait(timeout=10)

    proc.stdin.close()
    proc.wait(timeout=10)
    return {
        "frames_sent": sent,
        "partials": partials,
        "raw_final": raw_text,
        "formatted": formatted_text or raw_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--assets", type=Path, default=ROOT / ".build/flare-large-pl")
    ap.add_argument("--ref", default="", help="Optional reference Polish transcript to score WER/CER")
    args = ap.parse_args()

    res = run_live_replay(args.video, args.assets)
    print(f"Frames sent : {res['frames_sent']}")
    print(f"Partials    : {res['partials'][-5:]}")
    print(f"Raw final   : {res['raw_final']!r}")
    print(f"Punctuated  : {res['formatted']!r}")
    if args.ref:
        ref_norm = normalize_polish(args.ref) or args.ref.lower().strip()
        hyp_norm = normalize_polish(res["raw_final"]) or res["raw_final"].lower().strip()
        wer, cer = compute_wer_cer([ref_norm], [hyp_norm])
        print(f"WER={wer*100:.1f}%  CER={cer*100:.1f}%")


if __name__ == "__main__":
    main()
