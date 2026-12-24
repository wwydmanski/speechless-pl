# Speechless PL v3 — Live Training Status

> **Ostatnia aktualizacja:** `2026-12-24 21:03 UTC`  
> **GPU na żywo:** `NVIDIA RTX 6000 Ada Generation, 70 %, 35403 MiB, 49140 MiB` (`$0.74/h`, pod `p0b3nr15mtop6c`)  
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
| 06 / 10 | `3.036` | `2.952` | `3.234` | **`3.379`** | `76.3%` | **`46.2%`** | `2608.9s` |
| 07 / 10 | `2.890` | `2.801` | `3.098` | **`3.377`** | — | — | `2519.2s` |
| 08 / 10 | `2.811` | `2.724` | `3.015` | **`3.390`** | `76.3%` | **`41.0%`** | `2526.8s` |
| 09 / 10 | `2.779` | `2.700` | `2.964` | **`3.394`** | — | — | `2634.1s` |

## Ostatnie próbki na walidacji (zero audio)

- `REF: niestety zasady są bezwzględne i tytuł musi być co do słowa zgodny z tabliczką w naszym domu aukcyjnym`
- `HYP: niestety za tydzieństą bez cudem i tytu musi być co dosłowa zdabiczką w każdym do małosy`
- `REF: podsumujmy aktualny stan kont finalistów`
- `HYP: podsumujemy atualistali gotfika`
- `REF: niestety zasady są bezwzględne i tytuł musi być co do słowa zgodny z tabliczką w naszym domu aukcyjnym`
- `HYP: niestety za tydzieństąpiskerę i tytułu musi być co dosłowa zbiczką w każdym domało`

---
*Odświeżane automatycznie co ~15 min. Link do modelu: [wwydmanski/speechless-flare-large-pl](https://huggingface.co/wwydmanski/speechless-flare-large-pl)*
