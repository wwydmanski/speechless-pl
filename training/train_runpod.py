#!/usr/bin/env python3
"""Standalone PyTorch training + export script for RunPod (RTX 4090 / A100 / H100).

Trains or fine-tunes Speechless FLARE Large PL on combined Polish webcam (Twitch IRL)
and Sejm shards, upsampling webcam clips so the model adapts strongly to close-up
MacBook webcam dictation and everyday conversational Polish.

Example on a RunPod GPU pod:
    pip install -q einops safetensors sentencepiece onnxruntime huggingface_hub modal
    # 1) Pull shards from Modal Volume (free download, no Modal GPU):
    modal volume get speechless-pl-data /shards /workspace/data/shards
    # 2) Run fine-tuning from existing HF model (wwydmanski/speechless-flare-large-pl):
    python3 training/train_runpod.py \
        --shards-dir /workspace/data/shards \
        --init-hf wwydmanski/speechless-flare-large-pl \
        --out-dir /workspace/out/flare-large-pl \
        --webcam-upsample 4 \
        --epochs 15 --batch-size 8 --grad-accum 4
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Engine"))
sys.path.insert(0, str(ROOT / "training"))

from flare.small_decoder import detokenise, load_symbols
from dataset import PolishVSRDataset, collate_vsr
from model_train import FlarePolishModel, compute_joint_loss, export_speechless_bundle
from text_norm import compute_wer_cer


def build_splits(shards_dir: Path, val_ratio: float = 0.06, webcam_upsample: int = 4) -> tuple[list[dict], list[dict]]:
    all_entries = []
    for p in sorted(shards_dir.glob("*.index.json")):
        items = json.loads(p.read_text(encoding="utf-8"))
        shard_file = str(p.with_name(p.name.replace(".index.json", ".tar")))
        for e in items:
            e["shard"] = shard_file
            all_entries.append(e)

    if not all_entries:
        raise RuntimeError(f"No *.index.json shards found in {shards_dir}")

    # Speaker/video-disjoint split stratified by source (twitch_pl vs sejm)
    rng = random.Random(42)
    train_entries, val_entries = [], []
    for is_webcam in (True, False):
        by_vid: dict[str, list[dict]] = {}
        for e in all_entries:
            flag = e.get("source") == "twitch_pl" or str(e.get("video_id", "")).startswith("tw_")
            if flag != is_webcam:
                continue
            by_vid.setdefault(e["video_id"], []).append(e)
        vids = sorted(by_vid.keys())
        rng.shuffle(vids)
        if not vids:
            continue
        n_val = max(1, int(round(len(vids) * val_ratio)))
        val_set = set(vids[:n_val])
        for v in vids:
            if v in val_set:
                val_entries.extend(by_vid[v])
            else:
                mult = webcam_upsample if is_webcam else 1
                for _ in range(mult):
                    train_entries.extend(by_vid[v])

    return train_entries, val_entries


def train_tokenizer(train_entries: list[dict], out_dir: Path, vocab_size: int = 512) -> tuple[Path, Path]:
    import sentencepiece as spm

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = out_dir / "corpus_pl.txt"
    corpus.write_text("\n".join(e["text"] for e in train_entries) + "\n", encoding="utf-8")
    prefix = str(out_dir / "spm_pl")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=prefix,
        vocab_size=vocab_size - 4 + 3,
        model_type="unigram",
        character_coverage=1.0,
        bos_id=1, eos_id=2, unk_id=0, pad_id=-1,
    )
    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    pieces = [sp.id_to_piece(i) for i in range(3, sp.get_piece_size())]
    dict_path = out_dir / "dict.wrd.txt"
    dict_path.write_text("\n".join(f"{p} 1" for p in pieces) + "\n", encoding="utf-8")
    return Path(f"{prefix}.model"), dict_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--init-hf", default="wwydmanski/speechless-flare-large-pl",
                    help="HF model repo to initialize encoder (+ decoder if vocab matches) and support files from")
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/out/flare-large-pl"))
    ap.add_argument("--work-dir", type=Path, default=Path("/workspace/work"))
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--webcam-upsample", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-encoder", type=float, default=6e-5)
    ap.add_argument("--lr-decoder", type=float, default=2e-4)
    ap.add_argument("--ctc-weight", type=float, default=0.3)
    ap.add_argument("--push-hf", default="", help="Optional HF repo ID to upload the exported bundle to")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(snapshot_download(args.init_hf, local_dir=str(args.work_dir / "base_hf")))

    train_entries, val_entries = build_splits(args.shards_dir, webcam_upsample=args.webcam_upsample)
    n_tw_train = sum(1 for e in train_entries if e.get("source") == "twitch_pl" or str(e.get("video_id", "")).startswith("tw_"))
    n_tw_val = sum(1 for e in val_entries if e.get("source") == "twitch_pl" or str(e.get("video_id", "")).startswith("tw_"))
    print(f"[runpod] train={len(train_entries)} (webcam={n_tw_train}) | val={len(val_entries)} (webcam={n_tw_val})", flush=True)

    sp_path, dict_path = train_tokenizer(train_entries, args.work_dir / "tokenizer", vocab_size=args.vocab_size)
    symbols = load_symbols(dict_path)
    vocab_size = len(symbols)

    train_ds = PolishVSRDataset(train_entries, sp_path, symbols, train=True)
    val_ds = PolishVSRDataset(val_entries, sp_path, symbols, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=6,
                              pin_memory=True, persistent_workers=True, collate_fn=collate_vsr, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
                            pin_memory=True, persistent_workers=True, collate_fn=collate_vsr)

    model = FlarePolishModel(vocab_size=vocab_size).to(device)
    model.encoder.load_state_dict(load_file(str(base_dir / "encoder.safetensors")))
    print(f"[runpod] loaded encoder from {base_dir / 'encoder.safetensors'}", flush=True)

    optimizer = torch.optim.AdamW([
        {"params": list(model.encoder.parameters()), "lr": args.lr_encoder},
        {"params": list(model.decoder.parameters()) + list(model.ctc_proj.parameters()), "lr": args.lr_decoder},
    ], weight_decay=0.01, betas=(0.9, 0.98))

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(10, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup_steps if s < warmup_steps
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    best_val = float("inf")
    best_ckpt = args.work_dir / "best.pt"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for epoch in range(args.epochs):
        model.train()
        t0 = time.monotonic()
        r_loss = r_ce = r_ctc = 0.0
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

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                dec_logp, ctc_logp = model(lip, face, enc_mask, dec_in)
                loss, ce_v, ctc_v = compute_joint_loss(
                    dec_logp, ctc_logp, dec_tgt, ctc_tgts, frame_lens, tgt_lens, ctc_weight=args.ctc_weight
                )
            (loss / args.grad_accum).backward()
            r_loss += float(loss.detach())
            r_ce += ce_v
            r_ctc += ctc_v
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        model.eval()
        v_sum = 0.0
        v_n = 0
        refs, hyps = [], []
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
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    dec_logp, ctc_logp = model(lip, face, enc_mask, dec_in)
                    vloss, _, _ = compute_joint_loss(
                        dec_logp, ctc_logp, dec_tgt, ctc_tgts, frame_lens, tgt_lens, ctc_weight=args.ctc_weight
                    )
                v_sum += float(vloss)
                v_n += 1
                if b_idx == 0 and ((epoch + 1) % 2 == 0 or epoch == args.epochs - 1):
                    enc_out = model.encode_padded(lip[:4], face[:4], enc_mask[:4])
                    for k in range(min(4, lip.shape[0])):
                        t_len = int(frame_lens[k].item())
                        ids = model.decoder.beam_search(enc_out[k:k+1, :t_len], beam=4, max_len=min(110, t_len // 3 + 8))
                        refs.append(batch["texts"][k])
                        hyps.append(detokenise(ids, symbols))

        val_loss = v_sum / max(1, v_n)
        n = max(1, len(train_loader))
        print(f"[epoch {epoch+1:02d}/{args.epochs}] train={r_loss/n:.3f} (ce={r_ce/n:.3f} ctc={r_ctc/n:.3f}) "
              f"val={val_loss:.3f} ({time.monotonic()-t0:.1f}s)", flush=True)
        if refs:
            wer, cer = compute_wer_cer(refs, hyps)
            print(f"  sample WER={wer*100:.1f}% CER={cer*100:.1f}%", flush=True)
            for r, h in zip(refs[:2], hyps[:2]):
                print(f"    REF: {r}\n    HYP: {h}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"epoch": epoch, "model": model.state_dict(), "vocab_size": vocab_size}, best_ckpt)
            print(f"  -> new best checkpoint (val={best_val:.3f})", flush=True)

    state = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    export_speechless_bundle(
        model=model, dict_path=dict_path, support_dir=base_dir, out_dir=args.out_dir,
        source_note=f"flare-large-pl-runpod-epoch-{state['epoch']+1}",
    )
    print(f"[runpod] exported bundle to {args.out_dir}", flush=True)

    if args.push_hf:
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=str(args.out_dir), repo_id=args.push_hf, repo_type="model",
                              commit_message="Update FLARE Large PL trained on RunPod (webcam + Sejm)")
        print(f"[runpod] uploaded to https://huggingface.co/{args.push_hf}", flush=True)


if __name__ == "__main__":
    main()
