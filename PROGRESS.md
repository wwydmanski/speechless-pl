# Speechless PL v3 — Live Training Status

> **Ostatnia aktualizacja:** `2026-12-24 14:18 UTC`  
> **GPU na żywo:** `NVIDIA RTX 6000 Ada Generation, 100 %, 35381 MiB, 49140 MiB` (`$0.74/h`, pod `p0b3nr15mtop6c`)  
> **Dane:** `412` shardów (`12.15 h` bliskich kamerek IRL + `9.2 h` Sejm = `39 197` próbek `train`, `936` `val`)

## Pre-training językowy `SmallDecoder` (`opus-100 en-pl`, 298 550 zdań) ✅

| Epoka LM | NLL | Perplexity | Czas |
|---:|---:|---:|---:|
| 1 / 2 | `5.808` | **`333.0`** | `84.5s` |
| 2 / 2 | `4.639` | **`103.4`** | `86.0s` |

## Trening wizualny v3 (`12` epok, `1000` BPE, `81.4%` kamerek IRL)

| Epoka | `train` | `ce` | `ctc` | `val` | `sample WER` | `sample CER` | Czas |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 / 12 | `6.572` | `4.976` | `10.297` | **`5.201`** | — | — | `2465.0s` |

## Ostatnie próbki na walidacji (zero audio)

*(pierwsze próbki pojawią się po epoce 2)*

---
*Odświeżane automatycznie co ~15 min. Link do modelu: [wwydmanski/speechless-flare-large-pl](https://huggingface.co/wwydmanski/speechless-flare-large-pl)*
