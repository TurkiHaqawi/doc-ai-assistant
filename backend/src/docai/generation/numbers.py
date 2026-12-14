"""Gate 2's sharpest check: every number in an answer must appear in a cited source.

LLMs are most dangerous with numbers: "213.45" vs "231.45" reads equally fluent, and
a citation pointing at the right line does not prove the digits were copied right.
So we compare VALUES, after the same normalisation on both sides:

  * Arabic-Indic / Persian digits -> ASCII, Arabic decimal/thousands marks -> . ,
  * thousands separators dropped: "1,234.50" == "1234.5"
  * leading/trailing zeros ignored by value: "05" == "5", "27.840" == "27.84"

Deliberately ignored: list markers the model adds ("1. ", "2) ") and numbers that
already appear in the question (restating "section 5" is not a hallucination).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_THOUSANDS = re.compile(r"^\d{1,3}(,\d{3})+(\.\d+)?$")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")


def _value(token: str) -> Decimal | None:
    if _THOUSANDS.match(token):
        token = token.replace(",", "")
    elif "," in token:
        # "45,39" (decimal comma) or "1,2,3" (enumeration): compare the parts.
        return None
    try:
        return Decimal(token).normalize()
    except InvalidOperation:
        return None


def numbers(text: str, *, skip_list_markers: bool = False) -> dict[Decimal, str]:
    """Numeric values in text -> how they were written (first occurrence)."""
    text = text.translate(_DIGITS)
    if skip_list_markers:
        text = _LIST_MARKER.sub(" ", text)
    out: dict[Decimal, str] = {}
    for m in _NUMBER.finditer(text):
        tok = m.group()
        parts = [tok] if _value(tok) is not None else re.split(r"[.,]", tok)
        for part in parts:
            v = _value(part)
            if v is not None:
                out.setdefault(v, part)
    return out


def unsupported(answer: str, evidence: Iterable[str], question: str = "") -> list[str]:
    """Numbers written in `answer` that occur in none of `evidence` (nor the question)."""
    known: set[Decimal] = set(numbers(question))
    for text in evidence:
        known |= set(numbers(text))
    return [raw for v, raw in numbers(answer, skip_list_markers=True).items() if v not in known]
