#!/usr/bin/env python3
"""Standalone PyTorch training + Polish LM pretraining + export script for RunPod (48GB/80GB GPU).

Pipeline:
  1. Builds speaker-disjoint train/val splits (stratified by webcam IRL vs Sejm).
  2. Optionally downloads 300k everyday Polish spoken sentences (Helsinki-NLP/opus-100 en-pl)
     to build a rich 1000-token everyday Polish BPE vocabulary AND pre-train SmallDecoder
     as a Polish causal LM (~3 min on GPU) so beam search produces real Polish words
     instead of random syllables!
  3. Fine-tunes FlareEncoder (initialized from --init-hf) + LM-pretrained SmallDecoder + CTC
     on the combined Polish webcam IRL + Sejm shards.
  4. Exports the Speechless FLARE/ bundle, evaluates separately on unseen WEBCAM_IRL & SEJM
     clips (beam=10), and optionally uploads directly to Hugging Face.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tarfile
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Engine"))
sys.path.insert(0, str(ROOT / "training"))

from flare.encoder import EMBED_DIM
from flare.small_decoder import EOS, PAD, UNK, detokenise, load_symbols
from dataset import PolishVSRDataset, collate_vsr
from model_train import FlarePolishModel, compute_joint_loss, export_speechless_bundle, label_smoothed_nll_loss
from text_norm import compute_wer_cer, normalize_polish


def build_splits(shards_dir: Path, val_ratio: float = 0.05, webcam_upsample: int = 2) -> tuple[list[dict], list[dict]]:
    all_entries = []
    for p in sorted(shards_dir.glob("*.index.json")):
        items = json.loads(p.read_text(encoding="utf-8"))
        shard_file = str(p.with_name(p.name.replace(".index.json", ".tar")))
        for e in items:
            e["shard"] = shard_file
            all_entries.append(e)

    if not all_entries:
        raise RuntimeError(f"No *.index.json shards found in {shards_dir}")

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


def fetch_polish_lm_sentences(cache_path: Path, max_sentences: int = 300_000) -> list[str]:
    """Download clean everyday Polish spoken sentences from Helsinki-NLP/opus-100 (en-pl)."""
    if cache_path.is_file():
        lines = [l for l in cache_path.read_text(encoding="utf-8").splitlines() if l]
        print(f"[lm] loaded {len(lines)} cached Polish sentences from {cache_path}", flush=True)
        return lines[:max_sentences]

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    print("[lm] downloading Helsinki-NLP/opus-100 en-pl parquet (73 MB)...", flush=True)
    pq_path = hf_hub_download(
        repo_id="Helsinki-NLP/opus-100",
        filename="en-pl/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(pq_path, columns=["translation"])
    sentences: list[str] = []
    for row in table["translation"].to_pylist():
        pl = row.get("pl") if isinstance(row, dict) else None
        clean = normalize_polish(pl) if pl else None
        if clean and 3 <= len(clean.split()) <= 25:
            sentences.append(clean)
            if len(sentences) >= max_sentences:
                break
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    print(f"[lm] prepared {len(sentences)} clean everyday Polish sentences", flush=True)
    return sentences


def train_tokenizer(
    train_entries: list[dict],
    lm_sentences: list[str],
    out_dir: Path,
    vocab_size: int = 1000,
) -> tuple[Path, Path]:
    import sentencepiece as spm

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = out_dir / "corpus_pl.txt"
    # Mix video transcripts (upsampled 3x) with everyday spoken Polish sentences
    video_lines = [e["text"] for e in train_entries]
    all_lines = video_lines * 3 + lm_sentences[:150_000]
    corpus.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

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


class _LMDataset(Dataset):
    def __init__(self, sentences: list[str], sp_path: Path, symbols: list[str]) -> None:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(sp_path))
        sym_to_id = {s: i for i, s in enumerate(symbols)}
        self.seqs = []
        for s in sentences:
            ids = [sym_to_id.get(p, UNK) for p in sp.encode(s, out_type=str)]
            if 2 <= len(ids) <= 64:
                self.seqs.append(ids)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> list[int]:
        return self.seqs[idx]


def _collate_lm(batch: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    b = len(batch)
    max_l = max(len(x) for x in batch)
    dec_in = torch.full((b, max_l + 1), PAD, dtype=torch.long)
    dec_tgt = torch.full((b, max_l + 1), PAD, dtype=torch.long)
    for i, toks in enumerate(batch):
        l = len(toks)
        dec_in[i, 0] = EOS
        dec_in[i, 1:1 + l] = torch.tensor(toks, dtype=torch.long)
        dec_tgt[i, :l] = torch.tensor(toks, dtype=torch.long)
        dec_tgt[i, l] = EOS
    return dec_in, dec_tgt


def pretrain_decoder_lm(
    model: FlarePolishModel,
    sentences: list[str],
    sp_path: Path,
    symbols: list[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    epochs: int = 2,
    batch_size: int = 256,
) -> None:
    """Pre-train SmallDecoder as a Polish causal LM (~2-3 min on GPU) with dummy zero encoder."""
    ds = _LMDataset(sentences, sp_path, symbols)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4,
                        pin_memory=True, collate_fn=_collate_lm, drop_last=True)
    opt = torch.optim.AdamW(model.decoder.parameters(), lr=6e-4, weight_decay=0.01, betas=(0.9, 0.98))
    total_steps = epochs * len(loader)
    warmup = max(20, int(0.08 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / warmup if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
    )

    print(f"[lm] pre-training SmallDecoder on {len(ds)} Polish sentences ({epochs} epochs)...", flush=True)
    model.decoder.train()
    for ep in range(epochs):
        t0 = time.monotonic()
        loss_sum = 0.0
        for dec_in, dec_tgt in loader:
            dec_in = dec_in.to(device, non_blocking=True)
            dec_tgt = dec_tgt.to(device, non_blocking=True)
            b = dec_in.shape[0]
            zero_enc = torch.zeros(b, 1, EMBED_DIM, device=device, dtype=amp_dtype)
            zero_mask = torch.zeros(b, 1, dtype=torch.bool, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logp = model.decode_train(dec_in, zero_enc, zero_mask)
                loss = label_smoothed_nll_loss(logp, dec_tgt, eps=0.05, ignore_index=PAD)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.detach())
        avg = loss_sum / max(1, len(loader))
        print(f"[lm epoch {ep+1}/{epochs}] nll={avg:.3f} ppl={math.exp(min(20.0, avg)):.1f} ({time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--init-hf", default="wwydmanski/speechless-flare-large-pl")
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/out/flare-large-pl"))
    ap.add_argument("--work-dir", type=Path, default=Path("/workspace/work"))
    ap.add_argument("--vocab-size", type=int, default=1000)
    ap.add_argument("--lm-sentences", type=int, default=300_000)
    ap.add_argument("--lm-epochs", type=int, default=2)
    ap.add_argument("--webcam-upsample", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=5)
    ap.add_argument("--lr-encoder", type=float, default=6e-5)
    ap.add_argument("--lr-decoder", type=float, default=2e-4)
    ap.add_argument("--ctc-weight", type=float, default=0.3)
    ap.add_argument("--push-hf", default="")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    import flare
    from punctuation import Punctuator

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    args.work_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(snapshot_download(args.init_hf, local_dir=str(args.work_dir / "base_hf")))

    train_entries, val_entries = build_splits(args.shards_dir, webcam_upsample=args.webcam_upsample)
    n_tw_train = sum(1 for e in train_entries if e.get("source") == "twitch_pl" or str(e.get("video_id", "")).startswith("tw_"))
    n_tw_val = sum(1 for e in val_entries if e.get("source") == "twitch_pl" or str(e.get("video_id", "")).startswith("tw_"))
    print(f"[runpod] train={len(train_entries)} (webcam={n_tw_train}) | val={len(val_entries)} (webcam={n_tw_val})", flush=True)

    lm_sentences = fetch_polish_lm_sentences(args.work_dir / "lm_pl.txt", max_sentences=args.lm_sentences) if args.lm_sentences > 0 else []
    sp_path, dict_path = train_tokenizer(train_entries, lm_sentences, args.work_dir / "tokenizer", vocab_size=args.vocab_size)
    symbols = load_symbols(dict_path)
    vocab_size = len(symbols)
    print(f"[runpod] tokenizer ready: vocab={vocab_size}", flush=True)

    model = FlarePolishModel(vocab_size=vocab_size).to(device)
    model.encoder.load_state_dict(load_file(str(base_dir / "encoder.safetensors")))
    print(f"[runpod] loaded encoder from {base_dir / 'encoder.safetensors'}", flush=True)

    if lm_sentences and args.lm_epochs > 0:
        pretrain_decoder_lm(model, lm_sentences, sp_path, symbols, device, amp_dtype, epochs=args.lm_epochs)
        # Zero-init cross-attention output projections (Flamingo-style) so visual features
        # ramp in smoothly without shocking / destroying the pre-trained Polish LM!
        for layer in model.decoder.layers:
            torch.nn.init.zeros_(layer.encoder_attn.out_proj.weight)
            if layer.encoder_attn.out_proj.bias is not None:
                torch.nn.init.zeros_(layer.encoder_attn.out_proj.bias)
        print("[lm] zero-initialized decoder cross-attention out_proj for stable visual ramp-in", flush=True)
        torch.cuda.empty_cache()

    train_ds = PolishVSRDataset(train_entries, sp_path, symbols, train=True)
    val_ds = PolishVSRDataset(val_entries, sp_path, symbols, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=6,
                              pin_memory=True, persistent_workers=True, collate_fn=collate_vsr, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
                            pin_memory=True, persistent_workers=True, collate_fn=collate_vsr)

    optimizer = torch.optim.AdamW([
        {"params": list(model.encoder.parameters()), "lr": args.lr_encoder},
        {"params": list(model.decoder.parameters()) + list(model.ctc_proj.parameters()), "lr": args.lr_decoder},
    ], weight_decay=0.01, betas=(0.9, 0.98))

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(20, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup_steps if s < warmup_steps
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    best_val = float("inf")
    best_ckpt = args.work_dir / "best.pt"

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
        source_note=f"flare-large-pl-v3-lm-epoch-{state['epoch']+1}",
    )
    print(f"[runpod] exported bundle to {args.out_dir}", flush=True)
    punct = Punctuator(args.out_dir)
    print("[runpod] punct smoke:", repr(punct.format("cześć czy możemy przełożyć spotkanie na piątek")), flush=True)

    # Full dual-domain evaluation (beam=10)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    loaded = flare.load(args.out_dir, device="cuda", beam=10)
    webcam_val = [e for e in val_entries if e.get("source") == "twitch_pl" or str(e.get("video_id", "")).startswith("tw_")][:200]
    sejm_val = [e for e in val_entries if not (e.get("source") == "twitch_pl" or str(e.get("video_id", "")).startswith("tw_"))][:200]
    for label, subset in [("WEBCAM_IRL", webcam_val), ("SEJM", sejm_val)]:
        if not subset:
            continue
        r_list, h_list = [], []
        for e in subset:
            k = e["key"]
            with tarfile.open(e["shard"], "r") as tf:
                lip = np.load(io.BytesIO(tf.extractfile(f"{k}.lip.npy").read()))
                face = np.load(io.BytesIO(tf.extractfile(f"{k}.face.npy").read()))
            r_list.append(e["text"])
            h_list.append(loaded.transcribe(lip, face))
        wer, cer = compute_wer_cer(r_list, h_list)
        print(f"[eval {label}] {len(r_list)} clips (beam=10): WER={wer*100:.2f}% CER={cer*100:.2f}%", flush=True)
        shown = 0
        for r, h in zip(r_list, h_list):
            if len(r.split()) >= 4:
                print(f"  REF: {r}\n  HYP: {h}", flush=True)
                shown += 1
                if shown >= 6:
                    break

    if args.push_hf:
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=str(args.out_dir), repo_id=args.push_hf, repo_type="model",
                              commit_message="Update FLARE Large PL v3 (Polish LM-pretrained decoder + ~25h webcam & Sejm)")
        print(f"[runpod] uploaded to https://huggingface.co/{args.push_hf}", flush=True)


if __name__ == "__main__":
    main()
