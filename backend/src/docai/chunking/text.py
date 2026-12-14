"""Small text utilities: script/language detection, sentence splitting, junk filtering."""

import re

from docai.chunking.models import Lang

# Arabic script blocks (base, supplement, extended-A, presentation forms A/B).
_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
_LETTER_OR_DIGIT = re.compile(r"\w", re.UNICODE)

# Sentence ends: Latin . ! ?, Arabic question mark ؟ and full stop ۔, plus newlines.
_SENTENCE_END = re.compile(r"(?<=[.!?؟۔])\s+|\n+")


def script_counts(text: str) -> tuple[int, int]:
    return len(_ARABIC.findall(text)), len(_LATIN.findall(text))


def detect_lang(text: str) -> Lang:
    ar, la = script_counts(text)
    if ar + la == 0:
        return "other"  # numbers / symbols only
    share = ar / (ar + la)
    if share >= 0.8:
        return "ar"
    if share <= 0.2:
        return "en"
    return "mixed"


def is_rtl(text: str) -> bool:
    ar, la = script_counts(text)
    return ar > la


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def is_junk_ocr(text: str) -> bool:
    """OCR fragments like '$|' or '0' from logos, icons and chart decorations."""
    t = text.strip()
    if len(t) < 2:
        return True
    useful = len(_LETTER_OR_DIGIT.findall(t))
    return useful < 2 or useful / len(t) < 0.5


def clean_cell(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().replace("|", "\\|")
