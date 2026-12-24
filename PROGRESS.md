# Speechless PL v3 — Live Training Status

> **Ostatnia aktualizacja:** `2026-12-24 13:10 UTC`  
> **Pod:** RunPod `RTX 6000 Ada` (`48 GiB`, `$0.74/h`, `p0b3nr15mtop6c`)  
> **Dane:** `412` shardów (`12.15 h` bliskich kamerek IRL + `9.2 h` Sejm = `39 197` próbek `train`, `936` `val`)

## Pre-training językowy `SmallDecoder` (`opus-100 en-pl`, 298 550 polskich zdań) ✅

| Epoka LM | NLL | Perplexity | Czas |
|---:|---:|---:|---:|
| 1 / 2 | `5.808` | `333.0` | `84.5s` |
| 2 / 2 | **`4.639`** | **`103.4`** | `86.0s` |

## Trening wizualny v3 (`12` epok, `1000` BPE, `81.4%` kamerek IRL)

| Epoka | `train` | `ce` | `ctc` | `val` | `sample WER` | `sample CER` | Czas |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 / 12 | *w trakcie…* | — | — | — | — | — | ~40 min |

*(Strona odświeża się automatycznie co 10 minut — odśwież kartę w telefonie, żeby zobaczyć kolejne epoki i próbki `REF` vs `HYP`.)*
