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

# Speechless FLARE Large — Polish (`flare-large-pl` v2)

Polish visual speech recognition (silent lip-reading) model bundle for **[Speechless PL](https://github.com/wwydmanski/speechless-pl)** — a Polish localization and adaptation of [andytyler/speechless](https://github.com/andytyler/speechless).

## Bundle contents

This repository contains the complete, self-contained offline asset bundle expected by Speechless PL:

- `encoder.safetensors` — FP16 FLARE Large dual-stream visual encoder (3D-ConvNeXt lip + face + 18-layer Conformer), initialized from the MIT-licensed [Anony94/FLARE-checkpoints](https://huggingface.co/Anony94/FLARE-checkpoints) and fine-tuned on ~13.2 hours of Polish video (everyday close-up Polish webcams + Polish parliamentary speeches).
- `decoder.safetensors` — FP16 6-layer `SmallDecoder` trained on a 512-token Polish SentencePiece vocabulary (`dict.wrd.txt`) with joint CTC + Attention loss.
- `dict.wrd.txt` — 512-token Polish vocabulary covering all 35 Polish letters (`a-z` + `ąćęłńóśźż`).
- `landmarks.task` — MediaPipe FaceLandmarker float16 model.
- `polish.model` & `polish.onnx` — `1-800-BAD-CODE/punct_cap_seg_47_language` ONNX punctuation & truecasing model (CPU-only, native Polish support).
- `manifest.json` & `flare.sha256` — preprocessing metadata and SHA-256 checksums.

## Evaluation (`beam=10`, zero audio, unseen speakers)

| Domain | Unseen clips | **CER** | **WER** |
|---|---:|---:|---:|
| **Formal clear Polish speech (Sejm)** | 200 | **`13.17%`** | **`34.15%`** |
| **Casual everyday Polish webcams (IRL)** | 200 | **`50.23%`** | **`79.28%`** |

### Sample unseen-speaker silent predictions (zero audio)

- `REF:` `te statystyki mogłyby być inne gdybyśmy wprowadzili rozwiązanie które dotyczyłoby wszystkich dróg`  
  `HYP:` `te statystyki mogłyby być inne dybyśmy wprowadzili rozwiązane które dotyczyłoby wszystkich dług`
- `REF:` `zechce podnieść rękę i nacisnąć przycisk`  
  `HYP:` `zechce podnieść rękę i nacisnąć przycisk`
- `REF:` `i głosujemy nad całością projektu ustawy`  
  `HYP:` `i głosujemy nad całością projektu ustawy`
- `REF:` `patrzcie idzie dzisiaj huda beauty`  
  `HYP:` `patrzcie idzie jakoś kunapiusz`
- `REF:` `no właśnie jest przypał z tymi lampkami`  
  `HYP:` `no właśnie kiedyś przyjebał ze lampisał`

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
