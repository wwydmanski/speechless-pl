#!/usr/bin/env python3
"""Rebuild Speechless FLARE Large directly from the pinned upstream MIT release."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
from zipfile import ZipFile

REV = "4274a85d71186eda7ac425e13e0de27596b3265a"
REPO = "https://huggingface.co/Anony94/FLARE-checkpoints"
PATH = "exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt"
CHECKPOINT = f"{REPO}/resolve/{REV}/{PATH}"
SHA256 = "ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25"
SIZE = 4_847_720_701
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Engine"))


class Metadata:
    """Inert placeholder for training-only dictionary/tokenizer metadata."""
    def __setstate__(self, state):
        self.fields = state


@dataclass(frozen=True)
class Tensor:
    storage: tuple
    offset: int
    shape: tuple
    stride: tuple


def describe(storage, offset, shape, stride, *_):
    return Tensor(storage, offset, shape, stride)


def latin1(value, encoding):
    if encoding != "latin1":
        raise ValueError("Unexpected encoding")
    return value.encode("latin1")


class Index(pickle.Unpickler):
    """Read only a pinned checkpoint's tensor index without executing training code."""
    symbols = {
        ("collections", "OrderedDict"): OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): describe,
        ("torch", "FloatStorage"): "<f4",
        ("torch", "DoubleStorage"): "<f8",
        ("fairseq.data.dictionary", "Dictionary"): Metadata,
        ("fairseq.data.encoders.sentencepiece_bpe", "SentencepieceBPE"): Metadata,
        ("sentencepiece", "SentencePieceProcessor"): Metadata,
        ("_codecs", "encode"): latin1,
    }

    def find_class(self, module, name):
        if (module, name) not in self.symbols:
            raise pickle.UnpicklingError("Unexpected checkpoint metadata type")
        return self.symbols[module, name]

    def persistent_load(self, entry):
        tag, dtype, key, _, count = entry
        if tag != "storage" or dtype not in ("<f4", "<f8") or not key.isdecimal():
            raise ValueError("Unexpected storage reference")
        return dtype, key, count


def digest(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def fingerprint(path):
    with path.open('rb') as f:
        return digest(f)


def export_weights(archive, entries, output):
    import numpy as np
    from safetensors.numpy import save_file
    tensors = {}
    for name, value in entries.items():
        dtype, key, count = value.storage
        strides = tuple(math.prod(value.shape[i+1:]) for i in range(len(value.shape)))
        if (value.offset != 0 or dtype != "<f4" or math.prod(value.shape) != count
                or strides != value.stride):
            raise ValueError(f"Unexpected tensor layout for {name}")
        raw = archive.read("archive/data/" + key)
        arr = np.frombuffer(raw, dtype=dtype).reshape(value.shape).astype("<f2")
        if not np.isfinite(arr).all():
            raise ValueError(f"Invalid values in {name}")
        tensors[name] = arr
    save_file(tensors, str(output))


def convert(path, output):
    # Check the bytes before interpreting *any* of the checkpoint metadata.
    from flare.encoder import encoder_state_from_checkpoint
    from flare.small_decoder import decoder_state_from_checkpoint, load_symbols
    with path.open("rb") as file:
        if (file.seek(0, 2) != SIZE or file.seek(0) != 0
                or digest(file) != SHA256):
            raise ValueError(f"Expected the original FLARE Large checkpoint from {CHECKPOINT}")
        file.seek(0)
        with ZipFile(file) as archive:
            index = Index(BytesIO(archive.read("archive/data.pkl"))).load()
            symbols = index["task_state"]["target_dictionary"].fields["symbols"]
            if symbols != load_symbols(ROOT / "Engine/flare/dict.wrd.txt"):
                raise ValueError("Decoder vocabulary mismatch")
            state = index['model']
            enc = encoder_state_from_checkpoint(state)
            dec = decoder_state_from_checkpoint(state)
            if (len(enc), len(dec)) != (636, 159):
                raise ValueError("Unexpected FLARE architecture")
            export_weights(archive, enc, output / "encoder.safetensors")
            export_weights(archive, dec, output / "decoder.safetensors")
    # Four alignment points used by the MIT-licensed face and mouth crop pipeline.
    ref = [[102.074,94.272], [156.361,93.578], [129.004,135.903], [129.313,157.823]]
    manifest = {
        "name":"flare-large-mit", "decoder":"small", "licence":"MIT",
        "source":CHECKPOINT, "source_sha256": SHA256, "dtype":"float16",
        "preprocess":{"fps":25, "size":96, "reference_canvas":256,
                      "smoothing_window":12, "lip_reference":ref, "face_reference":ref,
                      "face_canvas":256, "input_crop":88, "image_mean":0.421,
                      "image_std":0.165, "gray":True}
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    shutil.copyfile(ROOT / "Engine/flare/LICENSE.FLARE", output / "LICENSE")


PUNCT = "https://huggingface.co/1-800-BAD-CODE/punctuation_fullstop_truecase_english/resolve/b26fd1c40e88678859048898218ea4edcc24c84a/"
SUPPORT = {
    "landmarks.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "english.model": PUNCT + "spe_32k_lc_en.model",
    "english.onnx": PUNCT + "punct_cap_seg_en.onnx",
}


def fetch(url, path):
    import subprocess
    subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                    "--proto", "=https", "--output", str(path), url], check=True)


def verify(folder, reader_only=False):
    bundle_digests = folder / "flare.sha256"
    digest_file = bundle_digests if bundle_digests.is_file() else (ROOT / "script/flare.sha256")
    required = [line for line in digest_file.read_text().splitlines() if line.strip()]
    if len(required) < 7:
        raise ValueError("Incomplete digest list")
    for line in required:
        expected, name = line.split()
        if reader_only and name in SUPPORT:
            continue
        path = folder / name
        if path.is_symlink() or not path.is_file() or fingerprint(path) != expected:
            raise ValueError(f"Invalid asset: {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, help="Verified upstream checkpoint, if downloaded separately")
    ap.add_argument("--out", type=Path, default=ROOT / ".build/flare-large-mit")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify(args.out)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp)
        if args.out.exists():
            verify(args.out, reader_only=True)
            output = args.out
        else:
            source = args.source
            if not source:
                source = temp / "checkpoint_last.pt"
                fetch(CHECKPOINT, source)
            output = temp / "converted"
            output.mkdir()
            convert(source, output)
        pins = {name: value for value, name in (line.split() for line in
                (ROOT / "script/flare.sha256").read_text().splitlines())}
        for name, url in SUPPORT.items():
            if (output / name).exists():
                continue
            staged = temp / name
            fetch(url, staged)
            if fingerprint(staged) != pins[name]:
                raise ValueError(f"Downloaded asset failed verification: {name}")
            staged.rename(output / name)
        verify(output)
        if output != args.out:
            output.rename(args.out)
    print(f"Verified Speechless assets at {args.out}")


if __name__ == "__main__":
    main()
