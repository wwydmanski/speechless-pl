"""Polish transcript normalisation for FLARE visual speech recognition."""
from __future__ import annotations

import re
import unicodedata

# Polish lowercase alphabet + space. Digits and foreign scripts are filtered
# during dataset preparation so the 1000-token BPE vocabulary stays focused
# on spoken Polish visemes.
POLISH_ALPHABET = set("aąbcćdeęfghijklłmnńoópqrsśtuvwxyzźż ")
_STRIP_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_MULTI_SPACE = re.compile(r"\s+")
_HAS_DIGIT = re.compile(r"\d")


def normalize_polish(text: str) -> str | None:
    """Return clean lowercase Polish text or None if unsuitable for VSR training."""
    if not text:
        return None
    text = unicodedata.normalize("NFC", text).lower().strip()
    # Skip music/laughter/annotation tags like [muzyka], (śmiech)
    if any(ch in text for ch in "[]()<>♪♫"):
        return None
    # Skip utterances with digits (Whisper often emits '2024', '15%', etc.
    # whose spoken Polish declension depends on grammatical case).
    if _HAS_DIGIT.search(text):
        return None
    text = text.replace("-", " ").replace("–", " ").replace("—", " ")
    text = _STRIP_PUNCT.sub("", text)
    text = text.replace("_", " ")
    text = _MULTI_SPACE.sub(" ", text).strip()
    if not text:
        return None
    # Reject utterances containing non-Polish characters (e.g. Cyrillic, CJK).
    if any(ch not in POLISH_ALPHABET for ch in text):
        return None
    words = text.split(" ")
    if len(words) < 2 or len(words) > 35:
        return None
    return text


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Standard Levenshtein distance for WER/CER computation."""
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        r = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer_cer(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    """Return (WER, CER) as fractions in [0, inf)."""
    w_err = w_tot = c_err = c_tot = 0
    for r, h in zip(refs, hyps):
        rw, hw = r.split(), h.split()
        w_err += edit_distance(rw, hw)
        w_tot += max(1, len(rw))
        c_err += edit_distance(list(r), list(h))
        c_tot += max(1, len(r))
    return (w_err / max(1, w_tot), c_err / max(1, c_tot))
