# Speechless PL v3 — Live Training Status

> **Ostatnia aktualizacja:** `2026-12-24 18:18 UTC`  
> **GPU na żywo:** `NVIDIA RTX 6000 Ada Generation, 94 %, 35403 MiB, 49140 MiB` (`$0.74/h`, pod `p0b3nr15mtop6c`)  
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
| 02 / 10 | `4.510` | `4.363` | `4.851` | **`4.023`** | `100.0%` | **`76.7%`** | `2465.9s` |
| 03 / 10 | `3.863` | `3.788` | `4.040` | **`3.627`** | — | — | `2489.3s` |
| 04 / 10 | `3.458` | `3.373` | `3.656` | **`3.483`** | `86.8%` | **`60.6%`** | `2517.8s` |
| 05 / 10 | `3.209` | `3.124` | `3.410` | **`3.431`** | — | — | `2492.1s` |

## Ostatnie próbki na walidacji (zero audio)

- `REF: niestety zasady są bezwzględne i tytuł musi być co do słowa zgodny z tabliczką w naszym domu aukcyjnym`
- `HYP: ja jestem zainteresowanym pozdrawiam i to żebym posłownie dosłownie wsparcia`
- `REF: podsumujmy aktualny stan kont finalistów`
- `HYP: pozdrawiamy atualizację kotia`
- `REF: niestety zasady są bezwzględne i tytuł musi być co do słowa zgodny z tabliczką w naszym domu aukcyjnym`
- `HYP: nie jesteś zainteresowany i to może być co dosłowa z końca z końca z komisje`

---
*Odświeżane automatycznie co ~15 min. Link do modelu: [wwydmanski/speechless-flare-large-pl](https://huggingface.co/wwydmanski/speechless-flare-large-pl)*
