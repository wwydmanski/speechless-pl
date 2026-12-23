"""FLARE Polish training wrapper (Joint CTC + Attention) compatible with Speechless inference."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "Engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "Engine"))

from flare.encoder import EMBED_DIM, FlareEncoder
from flare.small_decoder import PAD, SmallDecoder, load_symbols


class FlarePolishModel(nn.Module):
    """Wraps Speechless's exact FlareEncoder + SmallDecoder with an auxiliary CTC head.

    The CTC head is used ONLY during training to speed up monotonic visual-text
    alignment; at export time, only `encoder.safetensors` and `decoder.safetensors`
    are saved, so inference in Speechless's `Engine/live.py` + `fast_beam.py` is
    100% identical to the upstream English model.
    """

    def __init__(self, vocab_size: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.encoder = FlareEncoder()
        self.decoder = SmallDecoder(vocab=vocab_size)
        self.ctc_proj = nn.Linear(EMBED_DIM, vocab_size)
        self.dropout = dropout
        self._init_decoder()

    def _init_decoder(self) -> None:
        """Balance token embedding norm (~7) against sinusoidal positions (~19.6) without exploding logits."""
        nn.init.normal_(self.decoder.embed_tokens.weight, mean=0.0, std=0.25)
        self.decoder.embed_tokens.weight.data[PAD].zero_()
        for module in self.decoder.layers.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.ctc_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.ctc_proj.bias)

    def encode_padded(
        self,
        lip: torch.Tensor,
        face: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Batch visual encoding with proper padding_mask for variable-length training batches."""
        b, _, t = lip.shape[:3]
        zeros = lip.new_zeros(b, EMBED_DIM, t)
        f_face = self.encoder.feature_extractor_video_face(face)
        f_lip = self.encoder.feature_extractor_video_lip(lip)
        x = torch.cat([zeros, f_face, f_lip], dim=1).transpose(1, 2)
        x = self.encoder.post_extract_proj(self.encoder.layer_norm(x))
        return self.encoder.encoder(x, padding_mask=padding_mask)[0]

    def decode_train(
        self,
        tokens: torch.Tensor,
        enc: torch.Tensor,
        enc_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Training forward through SmallDecoder weights with encoder key-padding mask & dropout."""
        d = self.decoder
        b, l = tokens.shape
        t = enc.shape[1]
        pos = torch.arange(l, device=tokens.device) + PAD + 1
        x = F.dropout(d.embed_tokens(tokens) + d.positions[pos].to(enc.dtype), p=self.dropout, training=self.training)
        # Cross-attention mask: True = attend, False = masked out (B, 1, 1, T)
        cross_mask = (~enc_pad_mask)[:, None, None, :]
        p_drop = self.dropout if self.training else 0.0

        for layer in d.layers:
            # 1. Causal self-attention
            nx = layer.self_attn_layer_norm(x)
            sa = layer.self_attn
            h = sa.heads
            dh = nx.shape[-1] // h
            q = sa.q_proj(nx).view(b, l, h, dh).transpose(1, 2)
            k = sa.k_proj(nx).view(b, l, h, dh).transpose(1, 2)
            v = sa.v_proj(nx).view(b, l, h, dh).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=p_drop, is_causal=True)
            x = x + F.dropout(sa.out_proj(out.transpose(1, 2).reshape(b, l, -1)), p=self.dropout, training=self.training)

            # 2. Cross-attention with encoder key-padding mask
            nx = layer.encoder_attn_layer_norm(x)
            ca = layer.encoder_attn
            q = ca.q_proj(nx).view(b, l, h, dh).transpose(1, 2)
            k = ca.k_proj(enc).view(b, t, h, dh).transpose(1, 2)
            v = ca.v_proj(enc).view(b, t, h, dh).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=cross_mask, dropout_p=p_drop, is_causal=False)
            x = x + F.dropout(ca.out_proj(out.transpose(1, 2).reshape(b, l, -1)), p=self.dropout, training=self.training)

            # 3. FFN
            nx = layer.final_layer_norm(x)
            ff = layer.fc2(F.dropout(F.relu(layer.fc1(nx)), p=self.dropout, training=self.training))
            x = x + F.dropout(ff, p=self.dropout, training=self.training)

        x = d.layer_norm(x)
        return F.log_softmax(F.linear(x, d.embed_tokens.weight).float(), dim=-1)

    def forward(
        self,
        lip: torch.Tensor,
        face: torch.Tensor,
        enc_pad_mask: torch.Tensor,
        dec_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.encode_padded(lip, face, enc_pad_mask)
        dec_logp = self.decode_train(dec_in, enc, enc_pad_mask)
        ctc_logp = F.log_softmax(self.ctc_proj(enc).float(), dim=-1)
        return dec_logp, ctc_logp


def label_smoothed_nll_loss(
    log_probs: torch.Tensor,
    target: torch.Tensor,
    eps: float = 0.1,
    ignore_index: int = PAD,
) -> torch.Tensor:
    """Label-smoothed cross-entropy on log-probabilities (B×L×V, B×L)."""
    mask = target != ignore_index
    safe_target = target.masked_fill(~mask, 0)
    nll = -log_probs.gather(dim=-1, index=safe_target.unsqueeze(-1)).squeeze(-1)
    smooth = -log_probs.mean(dim=-1)
    loss = (1.0 - eps) * nll + eps * smooth
    return loss[mask].mean()


def compute_joint_loss(
    dec_logp: torch.Tensor,
    ctc_logp: torch.Tensor,
    dec_tgt: torch.Tensor,
    ctc_tgts: torch.Tensor,
    frame_lens: torch.Tensor,
    tgt_lens: torch.Tensor,
    ctc_weight: float = 0.3,
    label_smoothing: float = 0.1,
) -> tuple[torch.Tensor, float, float]:
    ce = label_smoothed_nll_loss(dec_logp, dec_tgt, eps=label_smoothing, ignore_index=PAD)
    # CTC expects (T, B, V)
    ctc = F.ctc_loss(
        ctc_logp.transpose(0, 1),
        ctc_tgts,
        frame_lens,
        tgt_lens,
        blank=PAD,
        zero_infinity=True,
    )
    total = (1.0 - ctc_weight) * ce + ctc_weight * ctc
    return total, float(ce.detach()), float(ctc.detach())


def export_speechless_bundle(
    model: FlarePolishModel,
    dict_path: Path,
    support_dir: Path,
    out_dir: Path,
    source_note: str = "flare-large-pl-modal",
) -> None:
    """Export trained Polish FLARE model into Speechless's exact FLARE/ asset layout."""
    from hashlib import sha256
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    enc_sd = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in model.encoder.state_dict().items()}
    dec_sd = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in model.decoder.state_dict().items()}
    save_file(enc_sd, str(out_dir / "encoder.safetensors"))
    save_file(dec_sd, str(out_dir / "decoder.safetensors"))
    shutil.copyfile(dict_path, out_dir / "dict.wrd.txt")
    shutil.copyfile(ROOT / "Engine/flare/LICENSE.FLARE", out_dir / "LICENSE")

    for name in ("landmarks.task", "polish.model", "polish.onnx"):
        src = support_dir / name
        if src.is_file():
            shutil.copyfile(src, out_dir / name)

    ref = [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]]
    manifest = {
        "name": "flare-large-pl",
        "language": "pl",
        "decoder": "small",
        "licence": "MIT",
        "source": source_note,
        "dtype": "float16",
        "vocab_size": len(load_symbols(dict_path)),
        "preprocess": {
            "fps": 25,
            "size": 96,
            "reference_canvas": 256,
            "smoothing_window": 12,
            "lip_reference": ref,
            "face_reference": ref,
            "face_canvas": 256,
            "input_crop": 88,
            "image_mean": 0.421,
            "image_std": 0.165,
            "gray": True,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Write SHA-256 manifest for verification in script/convert_flare.py / build_and_run.sh
    digest_lines = []
    for name in sorted(p.name for p in out_dir.iterdir() if p.is_file() and p.name != "flare.sha256"):
        h = sha256((out_dir / name).read_bytes()).hexdigest()
        digest_lines.append(f"{h}  {name}")
    (out_dir / "flare.sha256").write_text("\n".join(digest_lines) + "\n", encoding="utf-8")
