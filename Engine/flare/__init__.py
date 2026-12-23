"""FLARE lip reading on current PyTorch, without fairseq.

`load(model_dir, device)` reads an inference-only FLARE model package:

    manifest.json        name, decoder and preprocessing parameters
    encoder.safetensors  the FLARE Large visual encoder
    decoder.safetensors  FLARE's small Transformer decoder

The returned object has `.transcribe(lip, face) -> str`, where `lip` and `face` are
T×96×96 uint8 crops at 25 fps (`face` may be None), and `.preprocess`, a dict of crop
parameters.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .encoder import FlareEncoder, frames_to_tensor

HERE = Path(__file__).parent


class FlareModel:
    def __init__(self, model_dir: Path, device: str = "cuda",
                 beam: int | None = None) -> None:
        from safetensors.torch import load_file

        model_dir = Path(model_dir)
        self.manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
        self.name = self.manifest["name"]
        self.language = self.manifest.get("language", "en")
        self.preprocess = self.manifest["preprocess"]
        self.device = device
        on_gpu = device.startswith("cuda")
        self.dtype = torch.float16 if on_gpu else torch.float32
        if self.manifest.get("decoder") != "small":
            raise ValueError("Expected the bundled FLARE Large reader")

        self.encoder = FlareEncoder()
        self.encoder.load_state_dict(load_file(model_dir / "encoder.safetensors"))
        self.encoder.to(device=device, dtype=self.dtype).eval()

        from .small_decoder import SmallDecoder, load_symbols
        sd = load_file(model_dir / "decoder.safetensors")
        self.decoder = SmallDecoder(vocab=sd["embed_tokens.weight"].shape[0])
        self.decoder.load_state_dict(sd)
        self.decoder.to(device=device, dtype=self.dtype).eval()
        vocab_path = model_dir / "dict.wrd.txt"
        self.symbols = load_symbols(vocab_path if vocab_path.is_file() else HERE / "dict.wrd.txt")
        self.beam = beam or 10

    @torch.no_grad()
    def encode(self, lip: np.ndarray | None, face: np.ndarray | None) -> torch.Tensor:
        return self.encoder(frames_to_tensor(lip, self.device, self.dtype),
                            frames_to_tensor(face, self.device, self.dtype))

    @torch.no_grad()
    def transcribe(self, lip: np.ndarray | None, face: np.ndarray | None = None) -> str:
        enc = self.encode(lip, face)
        from .small_decoder import detokenise
        return detokenise(self.decoder.beam_search(enc, beam=self.beam), self.symbols)

    def close(self) -> None:
        del self.encoder, self.decoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load(model_dir: Path, device: str = "cuda", **kwargs) -> FlareModel:
    return FlareModel(model_dir, device, **kwargs)
