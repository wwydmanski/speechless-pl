<p align="center">
  <a href="https://github.com/wwydmanski/speechless-pl"><img src="docs/speechless.jpg" width="430" alt="Speechless PL"></a>
</p>

<h1 align="center">Pisz bez dźwięku. Po polsku.</h1>

<p align="center">
  <strong>Speechless PL</strong> to polska lokalizacja i fork projektu <a href="https://github.com/andytyler/speechless"><strong>andytyler/speechless</strong></a>.<br>
  Czyta z ruchu warg przez kamerę Maca — Twoje słowa pojawiają się pod notchem na żywo, a mikrofon pozostaje wyłączony.
</p>

<p align="center">
  <strong><a href="https://huggingface.co/wwydmanski/speechless-flare-large-pl">Model na Hugging Face</a></strong> ·
  <a href="https://github.com/wwydmanski/speechless-pl/actions">Build macOS (Actions)</a> ·
  <a href="training/README.md">Pipeline treningowy (Modal)</a> ·
  <a href="https://github.com/andytyler/speechless">Oryginalny projekt (EN)</a>
</p>

<p align="center">Apple Silicon · macOS 14 lub nowszy · Język polski · 100% offline</p>

> **⚠️ UWAGA — BARDZO WCZESNY PROTOTYP EKSPERYMENTALNY (NIEGOTOWY DO CODZIENNEGO UŻYTKU)**  
> Ten fork oraz polski model [`wwydmanski/speechless-flare-large-pl`](https://huggingface.co/wwydmanski/speechless-flare-large-pl) to **wczesny prototyp badawczy**. W przeciwieństwie do oryginalnego angielskiego FLARE (trenowanego na >1 700 godzinach wideo), obecny polski model powstał na znacznie mniejszym zbiorze danych i na potocznej, codziennej mowie z kamerki wciąż popełnia dużo błędów. Repozytorium zawiera kompletny kod aplikacji, lokalnej interpunkcji oraz pipeline'y treningowe jako otwarty punkt startowy do dalszego skalowania.

<p align="center">
  <img src="docs/dictation.gif" width="672" alt="Demo działania Speechless (z oryginalnego projektu)"><br>
  <em>Interfejs Speechless (z oryginalnego projektu <a href="https://github.com/andytyler/speechless">andytyler/speechless</a>), zaadaptowany na język polski z nowym modelem FLARE Large PL i polską interpunkcją ONNX.</em>
</p>

---

## O tym forku

To repozytorium jest forkiem i pełną polską adaptacją **[andytyler/speechless](https://github.com/andytyler/speechless)**:

- **Polski model czytania z warg (`FLARE Large PL`)** — opublikowany na Hugging Face jako [`wwydmanski/speechless-flare-large-pl`](https://huggingface.co/wwydmanski/speechless-flare-large-pl). Enkoder wizualny zainicjalizowany z MIT FLARE Large (`Anony94/FLARE-checkpoints`), dotrenowany dwuetapowo (CTC + Attention, polski słownik 512 tokenów BPE z pełnym zestawem `ąćęłńóśźż`) na ~9 godzinach polskich nagrań wideo.
- **Lokalna polska interpunkcja i wielkie litery** — `Engine/punctuation.py` rozszerzony o pełną obsługę polskich znaków diakrytycznych i wielojęzyczny model ONNX `1-800-BAD-CODE/punct_cap_seg_47_language` (CPU-only, offline).
- **Spolszczona aplikacja macOS** — interfejs HUD, menu, kreator uprawnień oraz **66 polskich zdań ćwiczeniowych (`pl-PL-v1`)** w `PracticePhrase.swift` i `PracticeMatch.swift`.
- **Otwarty pipeline treningowy** — gotowe skrypty w [`training/`](training/README.md) do dalszego skalowania na Modal H100 oraz lokalnego zbierania danych na CPU.

### Wyniki modelu (`beam=10`, zero audio, niewidziani wcześniej mówcy)

| Domena / wersja | Dane treningowe | **CER** | **WER** |
|---|---:|---:|---:|
| Prototyp v1 (Sejm) | 2.3 h | `66.63%` | `94.88%` |
| v1 (Sejm) | 8.6 h | `41.95%` | `73.20%` |
| **v2 [`flare-large-pl`](https://huggingface.co/wwydmanski/speechless-flare-large-pl) — wyraźna mowa (Sejm, 200 klipów)** | **13.2 h** | **`13.17%`** | **`34.15%`** |
| **v2 [`flare-large-pl`](https://huggingface.co/wwydmanski/speechless-flare-large-pl) — potoczna polszczyzna z kamerek IRL (200 klipów)** | **13.2 h** | **`50.23%`** | **`79.28%`** |

Przykłady odczytane **całkowicie bez dźwięku** z samych warg niewidzianych wcześniej mówców:
- `REF:` *te statystyki mogłyby być inne gdybyśmy wprowadzili rozwiązanie które dotyczyłoby wszystkich dróg*  
  `HYP:` **te statystyki mogłyby być inne dybyśmy wprowadzili rozwiązane które dotyczyłoby wszystkich dług**
- `REF:` *zechce podnieść rękę i nacisnąć przycisk*  
  `HYP:` **zechce podnieść rękę i nacisnąć przycisk**
- `REF:` *i głosujemy nad całością projektu ustawy*  
  `HYP:` **i głosujemy nad całością projektu ustawy**
- `REF:` *patrzcie idzie dzisiaj huda beauty* (kamerka IRL)  
  `HYP:` **patrzcie idzie** *jakoś kunapiusz*
- `REF:` *no właśnie jest przypał z tymi lampkami* (kamerka IRL)  
  `HYP:` **no właśnie** *kiedyś przyjebał ze lampisał*

---

## Jak używać

1. Zbuduj aplikację lokalnie (instrukcja poniżej) lub pobierz gotowy build `Speechless-PL-macOS-arm64.zip` z zakładki **[Actions](https://github.com/wwydmanski/speechless-pl/actions)**, przeciągnij `Speechless.app` do **Aplikacji** i uruchom. Zezwól na **Dostępność (Accessibility)** i **Aparat (Camera)**.
2. Kliknij w pole tekstowe i przytrzymaj prawy klawisz <img src="docs/option.svg" width="40" align="middle" alt="Option">. Gdy srebrna kropla błyśnie na czerwono (*„Mów teraz”*), mów bardzo cicho po polsku. Trzymaj twarz w kadrze i poruszaj ustami naturalnie.
3. Puść klawisz, aby wkleić tekst w miejscu kursora. **Esc** anuluje.

**Automatyczna interpunkcja** jest włączona domyślnie. Możesz ją przełączyć w menu Speechless razem z dźwiękami i haptyką gładzika.

## Tryb bez użycia rąk

Kliknij dwukrotnie **Prawy Option**. Srebrna kropla odłączy się od notcha i zostanie aktywna w trakcie dyktowania. Kliknij raz, aby zakończyć.

<p align="center">
  <img src="docs/drip.gif" width="672" alt="Animacja trybu hands-free w Speechless">
</p>

## Prywatność — co zostaje na Twoim Macu?

Speechless PL czyta z ruchu warg i dodaje interpunkcję **w 100% lokalnie na Twoim Macu**. Nie przechowuje historii dyktowania ani nie wysyła nagrań do chmury. **Piaskownica (Playground)** pozwala przetestować zdania bez zapisywania i wklejania czegokolwiek.

---

## Budowanie lokalne na macOS (Apple Silicon)

Wymagania: **macOS 14+ (Apple Silicon)**, Xcode Command Line Tools (Swift 5.10+) i natywny arm64 Python 3.12.

```sh
git clone https://github.com/wwydmanski/speechless-pl.git
cd speechless-pl
./script/setup_runtime.sh

# Pobierz gotowy polski model z Hugging Face (~1.04 GB, zawiera FLARE PL + MediaPipe + interpunkcję ONNX)
pip install -U huggingface_hub
hf download wwydmanski/speechless-flare-large-pl --local-dir .build/flare-large-pl

# Weryfikacja, testy i uruchomienie aplikacji
"$HOME/Library/Application Support/Speechless/Runtime/bin/python3" -B script/convert_flare.py --verify --out .build/flare-large-pl
"$HOME/Library/Application Support/Speechless/Runtime/bin/python3" -B -m unittest discover -s Tests/Engine
SPEECHLESS_TEST_FLARE_DIR="$PWD/.build/flare-large-pl" swift test
SPEECHLESS_SIGN_IDENTITY=- ./script/build_and_run.sh
```

Domyślnie `build_and_run.sh` używa certyfikatu Apple Development; z `SPEECHLESS_SIGN_IDENTITY=-` buduje lokalną wersję ad-hoc, która czyta wszystkie modele bezpośrednio ze swojego bundle'a.

## Dalszy trening i personalizacja

Chcesz dotrenować model na większej liczbie godzin polskich nagrań (albo spersonalizować go pod własną twarz)? Pełna instrukcja znajduje się w **[training/README.md](training/README.md)**.

## Licencja

Speechless PL jest udostępniany na licencji **[MIT](LICENSE)** — tak jak oryginalny projekt [andytyler/speechless](https://github.com/andytyler/speechless). Informacje o modelach i zależnościach zewnętrznych znajdują się w [THIRD_PARTY.md](THIRD_PARTY.md).
