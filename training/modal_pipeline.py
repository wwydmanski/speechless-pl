"""End-to-end Modal pipeline for training Speechless (FLARE Large) in Polish.

Steps:
    1. modal run training/modal_pipeline.py --step fetch_assets
    2. modal run training/modal_pipeline.py --step ingest --max-videos 200
    3. modal run training/modal_pipeline.py --step tokenizer
    4. modal run training/modal_pipeline.py --step train --epochs-stage1 8 --epochs-stage2 20
    5. modal run training/modal_pipeline.py --step export
    6. modal run training/modal_pipeline.py --step evaluate

Download the final ready-to-bundle Polish FLARE package to your Mac:
    modal volume get speechless-pl-checkpoints /flare-large-pl .build/flare-large-pl
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import modal

APP_NAME = "speechless-pl"
DATA_VOL_NAME = "speechless-pl-data"
CKPT_VOL_NAME = "speechless-pl-checkpoints"

DATA_DIR = Path("/data")
CKPT_DIR = Path("/checkpoints")
BASE_DIR = CKPT_DIR / "base"
SHARDS_DIR = DATA_DIR / "shards"
TOKENIZER_DIR = DATA_DIR / "tokenizer"
RUN_DIR = CKPT_DIR / "runs" / "flare-pl"
EXPORT_DIR = CKPT_DIR / "flare-large-pl"

REPO_ROOT = Path(__file__).resolve().parents[1]

PUNCT_47_REV = "1b9d51fc7989ebc61e844d407d9dadd08ff4ba28"
PUNCT_47_BASE = f"https://huggingface.co/1-800-BAD-CODE/punct_cap_seg_47_language/resolve/{PUNCT_47_REV}/"
LANDMARKS_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FLARE_REV = "4274a85d71186eda7ac425e13e0de27596b3265a"
FLARE_URL = (
    f"https://huggingface.co/Anony94/FLARE-checkpoints/resolve/{FLARE_REV}/"
    "exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt"
)
FLARE_SHA256 = "ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25"

LIP_REF = [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]]

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(DATA_VOL_NAME, create_if_missing=True)
ckpt_vol = modal.Volume.from_name(CKPT_VOL_NAME, create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "curl", "libgl1", "libglib2.0-0", "libsm6", "libxext6")
    .pip_install(
        "torch==2.5.1",
        "numpy==1.26.4",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "onnxruntime>=1.19.0",
        "opencv-python-headless==4.10.0.84",
        "mediapipe==0.10.21",
        "faster-whisper>=1.1.0",
        "yt-dlp>=2025.1.0",
        "tqdm>=4.66.0",
    )
    .pip_install("einops==0.8.1")
    .env({
        "LD_LIBRARY_PATH": (
            "/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:"
            "/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:"
            "/usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
        )
    })
    .add_local_dir(str(REPO_ROOT / "Engine"), remote_path="/app/Engine")
    .add_local_dir(str(REPO_ROOT / "training"), remote_path="/app/training")
    .add_local_file(str(REPO_ROOT / "script/convert_flare.py"), remote_path="/app/script/convert_flare.py")
)


def _add_app_paths() -> None:
    for p in ("/app", "/app/Engine", "/app/training"):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Step 1: Fetch base pretrained FLARE Large encoder + Polish support assets
# ---------------------------------------------------------------------------
@app.function(
    image=base_image,
    volumes={str(CKPT_DIR): ckpt_vol},
    cpu=4,
    memory=16384,
    timeout=3600,
)
def fetch_assets() -> dict:
    """Download MIT FLARE Large checkpoint (extract FP16 encoder), MediaPipe landmarks,
    and the 47-language Polish ONNX punctuation/truecasing model onto Modal Volume."""
    _add_app_paths()
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    def download(url: str, dest: Path) -> None:
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"[fetch] cached: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
            return
        print(f"[fetch] downloading {dest.name} from {url} ...")
        tmp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "3", "--output", str(tmp), url],
            check=True,
        )
        tmp.rename(dest)
        print(f"[fetch] saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")

    download(LANDMARKS_URL, BASE_DIR / "landmarks.task")
    download(PUNCT_47_BASE + "spe_unigram_64k_lowercase_47lang.model", BASE_DIR / "polish.model")
    download(PUNCT_47_BASE + "punct_cap_seg_47lang.onnx", BASE_DIR / "polish.onnx")

    enc_out = BASE_DIR / "encoder.safetensors"
    if not enc_out.is_file():
        ckpt_path = BASE_DIR / "checkpoint_last.pt"
        download(FLARE_URL, ckpt_path)
        print("[fetch] verifying SHA-256 and extracting FLARE Large visual encoder...")
        # Reuse Speechless's safe, fairseq-free checkpoint extractor
        sys.path.insert(0, "/app/script")
        import convert_flare

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            convert_flare.convert(ckpt_path, out)
            shutil.move(str(out / "encoder.safetensors"), str(enc_out))
        # Remove the 4.85 GB raw training checkpoint once FP16 encoder is extracted
        ckpt_path.unlink(missing_ok=True)
        print(f"[fetch] extracted {enc_out} ({enc_out.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"[fetch] cached: {enc_out.name} ({enc_out.stat().st_size / 1e6:.1f} MB)")

    ckpt_vol.commit()
    files = {p.name: p.stat().st_size for p in sorted(BASE_DIR.iterdir()) if p.is_file()}
    print("[fetch] ready:", files)
    return files


# ---------------------------------------------------------------------------
# Step 2: Distributed Polish video ingestion (yt-dlp + Whisper + MediaPipe)
# ---------------------------------------------------------------------------
@app.function(
    image=base_image,
    volumes={str(DATA_DIR): data_vol, str(CKPT_DIR): ckpt_vol},
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
    max_containers=16,
)
def ingest_video(video_url: str, whisper_model_name: str = "large-v3-turbo") -> dict:
    """Download one Polish talking-head video, transcribe with Whisper, align with
    Speechless's exact MediaPipe lip/face cropper at 25fps, and save a .tar shard."""
    _add_app_paths()
    import cv2
    import numpy as np
    from faster_whisper import WhisperModel
    from flanchors import anchors, interpolate, mouth_open
    from flcrops import CropParams, face_crops, lip_crops
    from flface import FaceTracker
    from text_norm import normalize_polish

    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    vid_hash = hashlib.sha1(video_url.encode("utf-8")).hexdigest()[:12]
    shard_path = SHARDS_DIR / f"{vid_hash}.tar"
    meta_path = SHARDS_DIR / f"{vid_hash}.index.json"

    if shard_path.is_file() and meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[ingest] already processed {vid_hash}: {len(existing)} clips")
        return {"video_url": video_url, "video_id": vid_hash, "clips": len(existing), "skipped": True}

    landmarks_path = BASE_DIR / "landmarks.task"
    if not landmarks_path.is_file():
        raise FileNotFoundError("Run --step fetch_assets first to download landmarks.task")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw_mp4 = tmp / "raw.mp4"
        fps25_mp4 = tmp / "video_25fps.mp4"
        audio_wav = tmp / "audio_16k.wav"

        # 1. Download video (supports direct HLS .m3u8 with optional #ss=X&t=Y fragment, or yt-dlp URLs)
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
                [
                    "yt-dlp",
                    "--no-playlist",
                    "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]",
                    "--merge-output-format", "mp4",
                    "--max-filesize", "500M",
                    "-o", str(raw_mp4),
                    video_url,
                ],
                capture_output=True,
                text=True,
            )
        if dl.returncode != 0 or not raw_mp4.is_file():
            print(f"[ingest] download failed for {video_url}: {dl.stderr[-300:]}")
            return {"video_url": video_url, "video_id": vid_hash, "clips": 0, "error": "download_failed"}

        # 2. Resample to exact 25 fps video and 16 kHz mono WAV for Whisper
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-r", "25", "-vf", "scale=-2:480",
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(fps25_mp4)],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-ac", "1", "-ar", "16000", "-vn", str(audio_wav)],
            check=True, capture_output=True,
        )

        # 3. Transcribe Polish speech with word timestamps (read 16kHz mono WAV directly
        # as float32 numpy to avoid PyAV version mismatch in faster_whisper.decode_audio)
        import wave

        with wave.open(str(audio_wav), "rb") as wf:
            audio_np = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        whisper = WhisperModel(whisper_model_name, device="cuda", compute_type="float16")
        segments, info = whisper.transcribe(
            audio_np,
            language="pl",
            beam_size=5,
            vad_filter=True,
            word_timestamps=True,
        )
        utterances = []
        for seg in segments:
            dur = seg.end - seg.start
            if dur < 1.0 or dur > 12.0:
                continue
            clean = normalize_polish(seg.text)
            if not clean:
                continue
            # Filter out very low-confidence Whisper hallucinations
            if getattr(seg, "avg_logprob", 0.0) < -0.7 or getattr(seg, "no_speech_prob", 0.0) > 0.5:
                continue
            utterances.append((max(0.0, seg.start - 0.12), seg.end + 0.12, clean))

        if not utterances:
            print(f"[ingest] no valid Polish utterances in {video_url}")
            return {"video_url": video_url, "video_id": vid_hash, "clips": 0}

        # 4. Extract Speechless-exact 96x96 grayscale lip & face crops at 25fps
        crop_params = CropParams(
            size=96,
            lip_reference=np.asarray(LIP_REF, dtype=np.float32),
            face_reference=np.asarray(LIP_REF, dtype=np.float32),
            reference_canvas=256,
            face_canvas=256,
            smoothing_window=12,
        )
        cap = cv2.VideoCapture(str(fps25_mp4))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        index_entries = []

        # Reuse ONE FaceTracker across all utterances in the chunk (4x faster!).
        # Whisper segments are sorted by start time, so monotonic_ts strictly increases.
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
                    grays = []
                    raw_anchors = []
                    mouth_openings = []
                    detected = 0
                    # Jump timestamp by +5000ms between utterances so MediaPipe resets tracking cleanly
                    monotonic_ts += 5000
                    for k in range(n_frames):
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
                    # Active-speaker mouth motion check: reject static images / off-screen voiceovers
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
                        info_tar = tarfile.TarInfo(name=f"{key}{suffix}")
                        info_tar.size = len(data)
                        tf.addfile(info_tar, io.BytesIO(data))

                    meta = {
                        "key": key,
                        "video_id": vid_hash,
                        "text": text,
                        "frames": int(lips.shape[0]),
                        "duration": round(lips.shape[0] / 25.0, 2),
                    }
                    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
                    info_tar = tarfile.TarInfo(name=f"{key}.json")
                    info_tar.size = len(meta_bytes)
                    tf.addfile(info_tar, io.BytesIO(meta_bytes))

                    index_entries.append({**meta, "shard": str(shard_path)})
        finally:
            tracker.close()

        cap.release()
        if index_entries:
            shutil.move(str(tmp_tar), str(shard_path))
            meta_path.write_text(json.dumps(index_entries, ensure_ascii=False, indent=2), encoding="utf-8")
            data_vol.commit()

        total_sec = sum(e["duration"] for e in index_entries)
        print(f"[ingest] {vid_hash}: saved {len(index_entries)} clips ({total_sec/60:.1f} min)")
        return {"video_url": video_url, "video_id": vid_hash, "clips": len(index_entries), "seconds": total_sec}


@app.function(
    image=base_image,
    cpu=2,
    timeout=900,
)
def expand_urls(sources: list[str], max_videos: int = 200) -> list[str]:
    """Expand Sejm API streams, YouTube channels/playlists, or direct video URLs."""
    import urllib.request

    urls: list[str] = []
    seen: set[str] = set()
    for src in sources:
        if len(urls) >= max_videos:
            break
        if src.startswith("sejm:"):
            # Format: sejm:term10:2024-01-01:2025-12-31[:chunk_sec=600][:chunks_per_session=6]
            parts = src.split(":")
            term = parts[1] if len(parts) > 1 else "term10"
            since = parts[2] if len(parts) > 2 else "2024-06-01"
            till = parts[3] if len(parts) > 3 else "2025-12-31"
            chunk_sec = int(parts[4]) if len(parts) > 4 else 600
            chunks_per_session = int(parts[5]) if len(parts) > 5 else 6
            api = f"https://api.sejm.gov.pl/sejm/{term}/videos?limit=100&type=posiedzenie&since={since}&till={till}"
            with urllib.request.urlopen(api, timeout=30) as resp:
                sessions = json.loads(resp.read().decode("utf-8"))
            for s in sessions:
                link = s.get("videoLink")
                if not link or ".m3u8" not in link:
                    continue
                for c in range(chunks_per_session):
                    # Skip first 5 min (often intro/procedural silence)
                    ss = 300 + c * chunk_sec
                    u = f"{link}#ss={ss}&t={chunk_sec}"
                    if u not in seen:
                        seen.add(u)
                        urls.append(u)
                        if len(urls) >= max_videos:
                            break
                if len(urls) >= max_videos:
                    break
            continue
        res = subprocess.run(
            ["yt-dlp", "--flat-playlist", "--print", "webpage_url", "--playlist-end", str(max_videos), src],
            capture_output=True,
            text=True,
        )
        for line in res.stdout.splitlines():
            u = line.strip()
            if u.startswith("http") and u not in seen:
                seen.add(u)
                urls.append(u)
                if len(urls) >= max_videos:
                    break
    print(f"[expand] collected {len(urls)} unique video chunks/URLs from {len(sources)} sources")
    return urls


# ---------------------------------------------------------------------------
# Step 3: Train Polish 1000-token SentencePiece vocabulary + train/val split
# ---------------------------------------------------------------------------
@app.function(
    image=base_image,
    volumes={str(DATA_DIR): data_vol},
    cpu=4,
    memory=8192,
    timeout=900,
)
def build_tokenizer(vocab_size: int = 1000, val_ratio: float = 0.05) -> dict:
    """Build deterministic speaker-disjoint train/val manifests and a 1000-token Polish BPE dict."""
    import sentencepiece as spm

    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    all_entries = []
    for p in sorted(SHARDS_DIR.glob("*.index.json")):
        all_entries.extend(json.loads(p.read_text(encoding="utf-8")))

    if not all_entries:
        raise RuntimeError("No shards found in /data/shards. Run --step ingest first.")

    # Split by video_id so the same speaker/video never appears in both train and val
    by_video: dict[str, list[dict]] = {}
    for e in all_entries:
        by_video.setdefault(e["video_id"], []).append(e)

    vids = sorted(by_video.keys())
    rng = random.Random(42)
    rng.shuffle(vids)
    n_val = max(1, int(round(len(vids) * val_ratio)))
    val_vids = set(vids[:n_val])

    train_entries = [e for v in vids if v not in val_vids for e in by_video[v]]
    val_entries = [e for v in vids if v in val_vids for e in by_video[v]]

    (DATA_DIR / "train_manifest.json").write_text(json.dumps(train_entries, ensure_ascii=False), encoding="utf-8")
    (DATA_DIR / "val_manifest.json").write_text(json.dumps(val_entries, ensure_ascii=False), encoding="utf-8")

    # Train SentencePiece BPE on Polish training transcripts.
    # fairseq reserves 4 special tokens (<s>, <pad>, </s>, <unk>), so we train
    # vocab_size - 4 regular subword pieces -> total decoder vocab = vocab_size (1000).
    corpus_txt = TOKENIZER_DIR / "corpus_pl.txt"
    corpus_txt.write_text("\n".join(e["text"] for e in train_entries) + "\n", encoding="utf-8")

    prefix = str(TOKENIZER_DIR / "spm_pl")
    sp_vocab = vocab_size - 4 + 3  # SP has <unk>, <s>, </s> (3 control tokens) -> vocab_size - 4 pieces
    spm.SentencePieceTrainer.train(
        input=str(corpus_txt),
        model_prefix=prefix,
        vocab_size=sp_vocab,
        model_type="unigram",
        character_coverage=1.0,
        bos_id=1,
        eos_id=2,
        unk_id=0,
        pad_id=-1,
        user_defined_symbols=[],
    )

    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    # Export fairseq-compatible dict.wrd.txt (one piece per line: "<piece> 1")
    pieces = [sp.id_to_piece(i) for i in range(3, sp.get_piece_size())]
    dict_path = TOKENIZER_DIR / "dict.wrd.txt"
    dict_path.write_text("\n".join(f"{p} 1" for p in pieces) + "\n", encoding="utf-8")

    data_vol.commit()
    train_hrs = sum(e["duration"] for e in train_entries) / 3600.0
    val_hrs = sum(e["duration"] for e in val_entries) / 3600.0
    stats = {
        "train_clips": len(train_entries),
        "val_clips": len(val_entries),
        "train_hours": round(train_hrs, 2),
        "val_hours": round(val_hrs, 2),
        "vocab_size": len(pieces) + 4,
    }
    print("[tokenizer] ready:", stats)
    return stats


# ---------------------------------------------------------------------------
# Step 4: 2-stage FLARE-Polish training on Modal H100
# ---------------------------------------------------------------------------
@app.function(
    image=base_image,
    volumes={str(DATA_DIR): data_vol, str(CKPT_DIR): ckpt_vol},
    gpu="H100",
    cpu=8,
    memory=32768,
    timeout=43200,  # 12 hours
)
def train_flare_pl(
    epochs_stage1: int = 8,
    epochs_stage2: int = 20,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr_decoder: float = 5e-4,
    lr_encoder: float = 1e-4,
    ctc_weight: float = 0.3,
    fresh: bool = False,
) -> dict:
    """Two-stage Polish FLARE training:
    Stage 1: Freeze pretrained visual encoder, train Polish SmallDecoder + CTC head.
    Stage 2: Unfreeze full FlareEncoder + SmallDecoder with discriminative cosine LR.
    """
    _add_app_paths()
    import torch
    from torch.utils.data import DataLoader
    from safetensors.torch import load_file
    from flare.small_decoder import detokenise, load_symbols
    from dataset import PolishVSRDataset, collate_vsr
    from model_train import FlarePolishModel, compute_joint_loss
    from text_norm import compute_wer_cer

    device = torch.device("cuda")
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    dict_path = TOKENIZER_DIR / "dict.wrd.txt"
    sp_path = TOKENIZER_DIR / "spm_pl.model"
    symbols = load_symbols(dict_path)
    vocab_size = len(symbols)

    train_entries = json.loads((DATA_DIR / "train_manifest.json").read_text(encoding="utf-8"))
    val_entries = json.loads((DATA_DIR / "val_manifest.json").read_text(encoding="utf-8"))

    # Stage shards onto local NVMe (/tmp/shards) so DataLoader doesn't bottleneck on network Volume I/O
    local_shards = Path("/tmp/shards")
    local_shards.mkdir(parents=True, exist_ok=True)
    needed_shards = sorted({Path(e["shard"]) for e in train_entries + val_entries})
    print(f"[train] staging {len(needed_shards)} shards to local NVMe...")
    for src in needed_shards:
        dst = local_shards / src.name
        if not dst.is_file():
            shutil.copyfile(src, dst)
    for e in train_entries:
        e["shard"] = str(local_shards / Path(e["shard"]).name)
    for e in val_entries:
        e["shard"] = str(local_shards / Path(e["shard"]).name)

    train_ds = PolishVSRDataset(train_entries, sp_path, symbols, train=True)
    val_ds = PolishVSRDataset(val_entries, sp_path, symbols, train=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=6,
        pin_memory=True, persistent_workers=True, collate_fn=collate_vsr, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2,
        pin_memory=True, persistent_workers=True, collate_fn=collate_vsr,
    )

    model = FlarePolishModel(vocab_size=vocab_size).to(device)
    last_ckpt = RUN_DIR / "last.pt"
    best_ckpt = RUN_DIR / "best.pt"
    start_epoch = 0
    best_val_loss = float("inf")

    if not fresh and last_ckpt.is_file():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        if state.get("vocab_size") == vocab_size:
            print(f"[train] resuming from {last_ckpt}")
            model.load_state_dict(state["model"])
            start_epoch = state["epoch"] + 1
            best_val_loss = state.get("best_val_loss", float("inf"))
        else:
            print(f"[train] vocab changed ({state.get('vocab_size')} -> {vocab_size}), starting fresh!")
            enc_path = BASE_DIR / "encoder.safetensors"
            model.encoder.load_state_dict(load_file(str(enc_path)))
    else:
        enc_path = BASE_DIR / "encoder.safetensors"
        print(f"[train] initialising FlareEncoder from pretrained MIT FLARE Large: {enc_path}")
        model.encoder.load_state_dict(load_file(str(enc_path)))

    total_epochs = epochs_stage1 + epochs_stage2
    print(f"[train] vocab={vocab_size}, train={len(train_ds)}, val={len(val_ds)}, epochs={start_epoch}..{total_epochs}")

    def make_optimizer(stage: int) -> torch.optim.Optimizer:
        if stage == 1:
            for p in model.encoder.parameters():
                p.requires_grad = False
            # Keep post_extract_proj trainable in Stage 1 for fast adaptation
            for p in model.encoder.post_extract_proj.parameters():
                p.requires_grad = True
            params = [
                {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr_decoder},
            ]
        else:
            for p in model.parameters():
                p.requires_grad = True
            params = [
                {"params": list(model.encoder.parameters()), "lr": lr_encoder},
                {"params": list(model.decoder.parameters()) + list(model.ctc_proj.parameters()), "lr": lr_decoder},
            ]
        return torch.optim.AdamW(params, weight_decay=0.01, betas=(0.9, 0.98))

    current_stage = 0
    optimizer = None
    scheduler = None

    for epoch in range(start_epoch, total_epochs):
        stage = 1 if epoch < epochs_stage1 else 2
        if stage != current_stage:
            current_stage = stage
            optimizer = None
            torch.cuda.empty_cache()
            optimizer = make_optimizer(stage)
            stage_epochs = epochs_stage1 if stage == 1 else epochs_stage2
            steps_per_epoch = max(1, len(train_loader) // grad_accum)
            total_steps = stage_epochs * steps_per_epoch
            warmup_steps = max(10, int(0.08 * total_steps))

            def lr_lambda(step: int, ws: int = warmup_steps, ts: int = total_steps) -> float:
                if step < ws:
                    return float(step + 1) / float(ws)
                prog = (step - ws) / max(1, ts - ws)
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            print(f"[train] === Entering Stage {stage} (epoch {epoch+1}/{total_epochs}) ===")

        model.train()
        t0 = time.monotonic()
        running_loss = running_ce = running_ctc = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            lip = batch["lip"].to(device, non_blocking=True)
            face = batch["face"].to(device, non_blocking=True)
            enc_mask = batch["enc_pad_mask"].to(device, non_blocking=True)
            dec_in = batch["dec_in"].to(device, non_blocking=True)
            dec_tgt = batch["dec_tgt"].to(device, non_blocking=True)
            ctc_tgts = batch["ctc_tgts"].to(device, non_blocking=True)
            frame_lens = batch["frame_lens"].to(device, non_blocking=True)
            tgt_lens = batch["tgt_lens"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dec_logp, ctc_logp = model(lip, face, enc_mask, dec_in)
                loss, ce_v, ctc_v = compute_joint_loss(
                    dec_logp, ctc_logp, dec_tgt, ctc_tgts, frame_lens, tgt_lens, ctc_weight=ctc_weight
                )
                scaled = loss / grad_accum

            scaled.backward()
            running_loss += float(loss.detach())
            running_ce += ce_v
            running_ctc += ctc_v

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        n_steps = max(1, len(train_loader))
        train_loss = running_loss / n_steps

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        sample_refs, sample_hyps = [], []
        with torch.no_grad():
            for b_idx, batch in enumerate(val_loader):
                lip = batch["lip"].to(device, non_blocking=True)
                face = batch["face"].to(device, non_blocking=True)
                enc_mask = batch["enc_pad_mask"].to(device, non_blocking=True)
                dec_in = batch["dec_in"].to(device, non_blocking=True)
                dec_tgt = batch["dec_tgt"].to(device, non_blocking=True)
                ctc_tgts = batch["ctc_tgts"].to(device, non_blocking=True)
                frame_lens = batch["frame_lens"].to(device, non_blocking=True)
                tgt_lens = batch["tgt_lens"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dec_logp, ctc_logp = model(lip, face, enc_mask, dec_in)
                    vloss, _, _ = compute_joint_loss(
                        dec_logp, ctc_logp, dec_tgt, ctc_tgts, frame_lens, tgt_lens, ctc_weight=ctc_weight
                    )
                val_loss_sum += float(vloss)
                val_batches += 1

                # Decode a few validation samples every 2 epochs to monitor Polish quality
                if b_idx == 0 and ((epoch + 1) % 2 == 0 or epoch == total_epochs - 1):
                    enc_out = model.encode_padded(lip[:4], face[:4], enc_mask[:4])
                    ctc_pred = model.ctc_proj(enc_out).argmax(dim=-1)
                    for k in range(min(4, lip.shape[0])):
                        t_len = int(frame_lens[k].item())
                        ids = model.decoder.beam_search(enc_out[k:k+1, :t_len], beam=4, max_len=min(110, t_len // 3 + 8))
                        sample_refs.append(batch["texts"][k])
                        sample_hyps.append(detokenise(ids, symbols))
                        # Also print CTC greedy decode for first 2 samples
                        if k < 2:
                            raw_ctc = ctc_pred[k, :t_len].tolist()
                            collapsed = [t for idx_c, t in enumerate(raw_ctc) if t != 1 and (idx_c == 0 or t != raw_ctc[idx_c - 1])]
                            print(f"    CTC[{k}]: {detokenise(collapsed, symbols)}")

        val_loss = val_loss_sum / max(1, val_batches)
        dt = time.monotonic() - t0
        print(
            f"[epoch {epoch+1:02d}/{total_epochs} S{stage}] "
            f"train={train_loss:.3f} (ce={running_ce/n_steps:.3f} ctc={running_ctc/n_steps:.3f}) "
            f"val={val_loss:.3f} ({dt:.1f}s)"
        )
        if sample_refs:
            wer, cer = compute_wer_cer(sample_refs, sample_hyps)
            print(f"  sample WER={wer*100:.1f}% CER={cer*100:.1f}%")
            for r, h in zip(sample_refs[:2], sample_hyps[:2]):
                print(f"    REF: {r}")
                print(f"    HYP: {h}")

        ckpt_payload = {
            "epoch": epoch,
            "stage": stage,
            "model": model.state_dict(),
            "best_val_loss": min(best_val_loss, val_loss),
            "vocab_size": vocab_size,
        }
        torch.save(ckpt_payload, last_ckpt)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt_payload, best_ckpt)
            print(f"  -> new best checkpoint (val={best_val_loss:.3f})")
        ckpt_vol.commit()

    return {"best_val_loss": best_val_loss, "epochs_completed": total_epochs}


# ---------------------------------------------------------------------------
# Step 5: Export Speechless FLARE/ bundle + end-to-end smoke test
# ---------------------------------------------------------------------------
@app.function(
    image=base_image,
    volumes={str(DATA_DIR): data_vol, str(CKPT_DIR): ckpt_vol},
    cpu=4,
    memory=16384,
    timeout=1800,
)
def export_package() -> dict:
    """Export best Polish FLARE checkpoint into Speechless's exact FLARE/ asset folder
    and verify it loads & decodes cleanly through Engine/flare + fast_beam + punctuation."""
    _add_app_paths()
    import numpy as np
    import torch
    import flare
    from fast_beam import decode
    from punctuation import Punctuator
    from model_train import FlarePolishModel, export_speechless_bundle

    ckpt_path = RUN_DIR / "best.pt"
    if not ckpt_path.is_file():
        ckpt_path = RUN_DIR / "last.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError("No trained checkpoint found. Run --step train first.")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = FlarePolishModel(vocab_size=state["vocab_size"])
    model.load_state_dict(state["model"])

    export_speechless_bundle(
        model=model,
        dict_path=TOKENIZER_DIR / "dict.wrd.txt",
        support_dir=BASE_DIR,
        out_dir=EXPORT_DIR,
        source_note=f"flare-large-pl-epoch-{state['epoch']+1}",
    )

    # Smoke-test the exported package with Speechless's actual inference engine!
    loaded = flare.load(EXPORT_DIR, device="cpu")
    dummy = np.zeros((25, 96, 96), dtype=np.uint8)
    enc = loaded.encode(dummy, dummy)
    _ = decode(loaded, enc, lambda: False, beam=4)
    punct = Punctuator(EXPORT_DIR)
    sample_punct = punct.format("cześć czy możemy przełożyć spotkanie na piątek")
    print(f"[export] smoke test OK! Punctuator output: {sample_punct!r}")

    ckpt_vol.commit()
    files = {p.name: p.stat().st_size for p in sorted(EXPORT_DIR.iterdir()) if p.is_file()}
    print("[export] bundle ready at /checkpoints/flare-large-pl:", files)
    return {"files": files, "punct_smoke": sample_punct}


# ---------------------------------------------------------------------------
# Step 6: Evaluate exported Polish FLARE bundle on held-out validation set
# ---------------------------------------------------------------------------
@app.function(
    image=base_image,
    volumes={str(DATA_DIR): data_vol, str(CKPT_DIR): ckpt_vol},
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
)
def evaluate_package(max_samples: int = 200, beam: int = 10) -> dict:
    """Measure WER and CER of the exported Polish FLARE bundle on validation clips."""
    _add_app_paths()
    import numpy as np
    import flare
    from text_norm import compute_wer_cer

    loaded = flare.load(EXPORT_DIR, device="cuda", beam=beam)
    val_entries = json.loads((DATA_DIR / "val_manifest.json").read_text(encoding="utf-8"))[:max_samples]

    refs, hyps = [], []
    for entry in val_entries:
        with tarfile.open(entry["shard"], "r") as tf:
            lip = np.load(io.BytesIO(tf.extractfile(f"{entry['key']}.lip.npy").read()))
            face = np.load(io.BytesIO(tf.extractfile(f"{entry['key']}.face.npy").read()))
        hyp = loaded.transcribe(lip, face)
        refs.append(entry["text"])
        hyps.append(hyp)

    wer, cer = compute_wer_cer(refs, hyps)
    print(f"[eval] {len(refs)} val clips (beam={beam}): WER={wer*100:.2f}% CER={cer*100:.2f}%")
    for r, h in zip(refs[:10], hyps[:10]):
        print(f"  REF: {r}")
        print(f"  HYP: {h}")
    return {"samples": len(refs), "beam": beam, "wer": round(wer, 4), "cer": round(cer, 4)}


@app.function(
    image=base_image,
    volumes={str(CKPT_DIR): ckpt_vol},
    cpu=2,
    timeout=120,
)
def inspect_punct() -> None:
    import numpy as np
    import onnxruntime as ort
    import sentencepiece as sp

    tok = sp.SentencePieceProcessor(model_file=str(BASE_DIR / "polish.model"))
    sess = ort.InferenceSession(str(BASE_DIR / "polish.onnx"), providers=["CPUExecutionProvider"])
    print("inputs:", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
    print("outputs:", [(o.name, o.shape, o.type) for o in sess.get_outputs()])
    text = "cześć czy możemy przełożyć spotkanie na piątek"
    ids = tok.encode(text, add_bos=True, add_eos=True)
    print("ids:", ids)
    print("pieces:", [tok.id_to_piece(i) for i in ids])
    outs = sess.run(None, {"input_ids": np.asarray([ids], dtype=np.int64)})
    for o, arr in zip(sess.get_outputs(), outs):
        print(o.name, arr.shape, arr.dtype)
        if arr.ndim <= 2:
            print("  val:", arr.tolist())
        else:
            print("  val[0,:,:4]:", arr[0, :, :4].tolist())


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    step: str = "fetch_assets",
    sources_file: str = "training/polish_sources.json",
    max_videos: int = 200,
    vocab_size: int = 1000,
    epochs_stage1: int = 8,
    epochs_stage2: int = 20,
    batch_size: int = 16,
    grad_accum: int = 2,
    fresh: bool = False,
):
    if step == "fetch_assets":
        fetch_assets.remote()
    elif step == "ingest":
        cfg = json.loads(Path(sources_file).read_text(encoding="utf-8"))
        sources = cfg.get("sources", [])
        if not sources:
            raise ValueError(f"Add YouTube playlist/channel/video URLs to {sources_file}")
        urls = expand_urls.remote(sources, max_videos=max_videos)
        results = list(ingest_video.map(urls))
        total_clips = sum(r.get("clips", 0) for r in results)
        total_hrs = sum(r.get("seconds", 0.0) for r in results) / 3600.0
        print(f"[done] ingested {len(results)} videos -> {total_clips} clips ({total_hrs:.2f} hours)")
    elif step == "tokenizer":
        build_tokenizer.remote(vocab_size=vocab_size)
    elif step == "train":
        train_flare_pl.remote(
            epochs_stage1=epochs_stage1,
            epochs_stage2=epochs_stage2,
            batch_size=batch_size,
            grad_accum=grad_accum,
            fresh=fresh,
        )
    elif step == "export":
        export_package.remote()
    elif step == "evaluate":
        evaluate_package.remote()
    elif step == "inspect_punct":
        inspect_punct.remote()
    else:
        raise ValueError(f"Unknown step: {step}. Use: fetch_assets, ingest, tokenizer, train, export, evaluate")
