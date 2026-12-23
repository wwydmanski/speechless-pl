# Trening Speechless PL (FLARE Large → Polski) na Modal

Ten katalog zawiera kompletny, gotowy do uruchomienia pipeline na **Modal** do adaptacji modelu czytania z ruchu warg **FLARE Large** (MIT) na język polski.

## Jak działa adaptacja na język polski?

1. **Enkoder wizualny (`FlareEncoder`)** — inicjalizowany bezpośrednio z przetrenowanego checkpointu MIT FLARE Large (`Anony94/FLARE-checkpoints`). Enkoder (dwustrumieniowy 3D-ConvNeXt usta+twarz + 18-warstwowy Conformer) potrafi już wyciągać bogate cechy ruchu warg.
2. **Dekoder (`SmallDecoder`) + pomocnicza głowica CTC** — trenowany od podstaw na **polskim słowniku BPE (1000 tokenów, z polskimi znakami `ąćęłńóśźż`)** z łączną funkcją straty `0.7 * CE + 0.3 * CTC` (głowica CTC jest używana tylko podczas treningu dla stabilnego wyrównania czasowego, a przy eksporcie jest usuwana — inferencja w `Engine/live.py` i `fast_beam.py` jest 100% kompatybilna).
3. **Interpunkcja i wielkie litery (`Engine/punctuation.py`)** — gotowy wielojęzyczny model ONNX `1-800-BAD-CODE/punct_cap_seg_47_language` (natywnie obsługuje język polski `pl`, 233 MB, CPU-only).

## Konfiguracja klucza Modal

```bash
modal token set --token-id <TWOJ_TOKEN_ID> --token-secret <TWOJ_TOKEN_SECRET>
```

## Uruchomienie krok po kroku

### 1. Pobranie bazowego enkodera FLARE + MediaPipe + polskiego modelu interpunkcji (na Modal Volume)
```bash
modal run training/modal_pipeline.py --step fetch_assets
```

### 2. Zbieranie i przetwarzanie polskich nagrań wideo (równolegle na GPU L4)
Pobiera źródła z `training/polish_sources.json` (możesz dopisać własne playlisty/kanały z wyraźną twarzą mówcy), transkrybuje przez `faster-whisper` (`large-v3-turbo`, `pl`) i wycina dokładnie te same klatki 96×96 (25 fps) co aplikacja Speechless (`flanchors.py` + `flcrops.py`):
```bash
modal run training/modal_pipeline.py --step ingest --max-videos 200
```
*(Im więcej godzin danych, tym niższy WER: ~20–50 h daje działający prototyp, 150–400+ h daje wysoką jakość w codziennym dyktowaniu.)*

### 3. Budowa polskiego tokenizera (1000 tokenów) i podziału train/val (rozłącznego względem mówców)
```bash
modal run training/modal_pipeline.py --step tokenizer
```

### 4. Dwuetapowy trening na Modal H100
- **Etap 1 (`--epochs-stage1 8`)**: zamrożony enkoder wizualny, szybka adaptacja dekodera + CTC + `post_extract_proj`.
- **Etap 2 (`--epochs-stage2 20`)**: odmrożenie pełnego enkodera z niższym LR (`8e-5`) i harmonogramem cosinusowym.
- Trening automatycznie wznawia z ostatniego checkpointu (`last.pt`).

```bash
modal run training/modal_pipeline.py --step train --epochs-stage1 8 --epochs-stage2 20
```

### 5. Eksport gotowej paczki `FLARE/` dla aplikacji macOS + smoke test
```bash
modal run training/modal_pipeline.py --step export
```

### 6. Ewaluacja (WER / CER na zbiorze walidacyjnym)
```bash
modal run training/modal_pipeline.py --step evaluate
```

### 7. Pobranie gotowego modelu na Maca i uruchomienie aplikacji
```bash
modal volume get speechless-pl-checkpoints /flare-large-pl .build/flare-large-pl
SPEECHLESS_FLARE_DIR="$PWD/.build/flare-large-pl" SPEECHLESS_SIGN_IDENTITY=- ./script/build_and_run.sh
```
