---
language:
- pl
license: mit
tags:
- visual-speech-recognition
- lip-reading
- flare
- speechless
- polish
- onnx
- safetensors
base_model:
- Anony94/FLARE-checkpoints
---

# Speechless FLARE Large — Polish (`flare-large-pl`)

Polish visual speech recognition (silent lip-reading) model bundle for **[Speechless PL](https://github.com/wwydmanski/speechless-pl)** — a Polish localization and adaptation of [andytyler/speechless](https://github.com/andytyler/speechless).

## Bundle contents

This repository contains the complete, self-contained offline asset bundle expected by Speechless PL:

- `encoder.safetensors` — FP16 FLARE Large dual-stream visual encoder (3D-ConvNeXt lip + face + 18-layer Conformer), initialized from the MIT-licensed [Anony94/FLARE-checkpoints](https://huggingface.co/Anony94/FLARE-checkpoints) and fine-tuned on Polish video.
- `decoder.safetensors` — FP16 6-layer `SmallDecoder` trained on a 512-token Polish SentencePiece vocabulary (`dict.wrd.txt`) with joint CTC + Attention loss.
- `dict.wrd.txt` — 512-token Polish vocabulary covering all 35 Polish letters (`a-z` + `ąćęłńóśźż`).
- `landmarks.task` — MediaPipe FaceLandmarker float16 model.
- `polish.model` & `polish.onnx` — `1-800-BAD-CODE/punct_cap_seg_47_language` ONNX punctuation & truecasing model (CPU-only, native Polish support).
- `manifest.json` & `flare.sha256` — preprocessing metadata and SHA-256 checksums.

## Evaluation

Evaluated on 200 unseen Polish speaker clips (`beam=10`, zero audio, silent video only) after 2-stage training on ~8.6 hours of Polish talking-head footage:

- **CER:** `41.95%`
- **WER:** `73.20%`

Sample unseen-speaker silent predictions:
- `REF:` `na celu zapewnienie bezpieczeństwa energetycznego i bezpieczeństwa polaków`
  `HYP:` `celu zapewnienie bezpieczeństwa energetycznego i bezpieczeństwa polaków`
- `REF:` `więc te wszystkie działania które podejmujemy mają na celu obniżenie cen`
  `HYP:` `więc te wszystkie działania które podejmujemy mają na celu obniżenia celu`

## Usage with Speechless PL (macOS)

```sh
git clone https://github.com/wwydmanski/speechless-pl.git
cd speechless-pl
./script/setup_runtime.sh
hf download wwydmanski/speechless-flare-large-pl --local-dir .build/flare-large-pl
SPEECHLESS_SIGN_IDENTITY=- ./script/build_and_run.sh
```

## Licence

MIT (see `LICENSE`). Third-party component notices are in [THIRD_PARTY.md](https://github.com/wwydmanski/speechless-pl/blob/main/THIRD_PARTY.md).
