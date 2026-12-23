"""PyTorch Dataset and FLARE-aligned augmentations for Polish VSR training."""
from __future__ import annotations

import io
import json
from pathlib import Path
import random
import tarfile

import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_MEAN = 0.421
IMAGE_STD = 0.165
CROP = 88
BOS, PAD, EOS, UNK = 0, 1, 2, 3


def augment_frames(lip: np.ndarray, face: np.ndarray, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """T×96×96 uint8 -> T×88×88 float32 normalised with FLARE's exact statistics."""
    h, w = lip.shape[1:]
    if train:
        top = random.randint(0, h - CROP)
        left = random.randint(0, w - CROP)
        flip = random.random() < 0.5
    else:
        top = (h - CROP) // 2
        left = (w - CROP) // 2
        flip = False

    lip_c = lip[:, top:top + CROP, left:left + CROP]
    face_c = face[:, top:top + CROP, left:left + CROP]
    if flip:
        lip_c = lip_c[:, :, ::-1].copy()
        face_c = face_c[:, :, ::-1].copy()

    lip_f = (lip_c.astype(np.float32) / 255.0 - IMAGE_MEAN) / IMAGE_STD
    face_f = (face_c.astype(np.float32) / 255.0 - IMAGE_MEAN) / IMAGE_STD

    if train and lip_f.shape[0] >= 12:
        # Temporal masking (SpecAugment-style frame masking, as in FLARE / Auto-AVSR).
        t = lip_f.shape[0]
        num_masks = max(1, t // 25)
        for _ in range(num_masks):
            mask_len = random.randint(1, min(10, max(1, t // 5)))
            start = random.randint(0, t - mask_len)
            lip_f[start:start + mask_len] = 0.0
            face_f[start:start + mask_len] = 0.0

    return lip_f, face_f


class PolishVSRDataset(Dataset):
    """Reads utterance samples from sharded .tar archives created by modal_pipeline.py.

    Each utterance inside a shard consists of:
        <key>.lip.npy   (T, 96, 96) uint8
        <key>.face.npy  (T, 96, 96) uint8
        <key>.json      {"text": "...", "video_id": "...", "duration": ...}
    """

    def __init__(
        self,
        manifest_entries: list[dict],
        sp_model_path: Path,
        symbols: list[str],
        train: bool = True,
        max_frames: int = 350,
    ) -> None:
        import sentencepiece as spm

        self.entries = [e for e in manifest_entries if 8 <= e["frames"] <= max_frames]
        self.train = train
        self.sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
        self.sym_to_id = {s: i for i, s in enumerate(symbols)}
        self._tar_cache: dict[str, tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]] = {}

    def _get_tar(self, shard_path: str) -> tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]:
        cached = self._tar_cache.get(shard_path)
        if cached is None:
            tf = tarfile.open(shard_path, "r")
            members = {m.name: m for m in tf.getmembers()}
            cached = (tf, members)
            self._tar_cache[shard_path] = cached
        return cached

    def encode_text(self, text: str) -> list[int]:
        pieces = self.sp.encode(text, out_type=str)
        return [self.sym_to_id.get(p, UNK) for p in pieces]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        shard_path = entry["shard"]
        key = entry["key"]
        tf, members = self._get_tar(shard_path)
        lip = np.load(io.BytesIO(tf.extractfile(members[f"{key}.lip.npy"]).read()))
        face = np.load(io.BytesIO(tf.extractfile(members[f"{key}.face.npy"]).read()))
        lip_f, face_f = augment_frames(lip, face, train=self.train)
        tokens = self.encode_text(entry["text"])
        return {
            "lip": torch.from_numpy(lip_f),      # T × 88 × 88
            "face": torch.from_numpy(face_f),    # T × 88 × 88
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "text": entry["text"],
        }


def collate_vsr(batch: list[dict]) -> dict:
    """Pad variable-length lip/face clips and target token sequences."""
    b = len(batch)
    max_t = max(item["lip"].shape[0] for item in batch)
    max_l = max(item["tokens"].shape[0] for item in batch)

    lips = torch.zeros(b, 1, max_t, CROP, CROP, dtype=torch.float32)
    faces = torch.zeros(b, 1, max_t, CROP, CROP, dtype=torch.float32)
    frame_lens = torch.zeros(b, dtype=torch.long)
    enc_pad_mask = torch.ones(b, max_t, dtype=torch.bool)

    # Fairseq SmallDecoder uses EOS (=2) as the start-of-sequence token,
    # matching SmallDecoder.beam_search and fast_beam.decode!
    dec_in = torch.full((b, max_l + 1), PAD, dtype=torch.long)
    dec_tgt = torch.full((b, max_l + 1), PAD, dtype=torch.long)
    ctc_tgts = []
    tgt_lens = torch.zeros(b, dtype=torch.long)

    for i, item in enumerate(batch):
        t = item["lip"].shape[0]
        lips[i, 0, :t] = item["lip"]
        faces[i, 0, :t] = item["face"]
        frame_lens[i] = t
        enc_pad_mask[i, :t] = False

        toks = item["tokens"]
        l = toks.shape[0]
        dec_in[i, 0] = EOS
        dec_in[i, 1:1 + l] = toks
        dec_tgt[i, :l] = toks
        dec_tgt[i, l] = EOS
        ctc_tgts.append(toks)
        tgt_lens[i] = l

    return {
        "lip": lips,
        "face": faces,
        "frame_lens": frame_lens,
        "enc_pad_mask": enc_pad_mask,
        "dec_in": dec_in,
        "dec_tgt": dec_tgt,
        "ctc_tgts": torch.cat(ctc_tgts, dim=0),
        "tgt_lens": tgt_lens,
        "texts": [item["text"] for item in batch],
    }
