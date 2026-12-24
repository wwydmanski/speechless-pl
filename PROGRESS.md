# Speechless PL v3 — Live Training Status

> **Ostatnia aktualizacja:** `2026-12-24 15:33 UTC`  
> **GPU na żywo:** `NVIDIA RTX 6000 Ada Generation, 67 %, 35381 MiB, 49140 MiB` (`$0.74/h`, pod `p0b3nr15mtop6c`)  
> **Dane:** `412` shardów (`12.15 h` bliskich kamerek IRL + `9.2 h` Sejm = `39 197` próbek `train`, `936` `val`)

## Pre-training językowy `SmallDecoder` (`opus-100 en-pl`, 298 550 zdań) ✅

| Epoka LM | NLL | Perplexity | Czas |
|---:|---:|---:|---:|
| 1 / 2 | `5.783` | **`324.8`** | `86.9s` |
| 2 / 2 | `4.600` | **`99.5`** | `87.0s` |

## Trening wizualny v3 (`12` epok, `1000` BPE, `81.4%` kamerek IRL)

| Epoka | `train` | `ce` | `ctc` | `val` | `sample WER` | `sample CER` | Czas |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 / 10 | `6.299` | `4.856` | `9.668` | **`4.852`** | — | — | `2510.9s` |

## Ostatnie próbki na walidacji (zero audio)

*(pierwsze próbki pojawią się po epoce 2)*

---
*Odświeżane automatycznie co ~15 min. Link do modelu: [wwydmanski/speechless-flare-large-pl](https://huggingface.co/wwydmanski/speechless-flare-large-pl)*
