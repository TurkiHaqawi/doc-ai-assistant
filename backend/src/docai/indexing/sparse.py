"""BM25 sparse vectors for Arabic + English, split between us and Qdrant.

BM25(q, d) = sum over query terms t of   IDF(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1-b+b*|d|/avgdl))

  * The tf/length part depends only on the chunk -> we compute it here, at index time.
  * IDF depends on the WHOLE collection and changes with every upload -> Qdrant
    computes it at query time (sparse vector `modifier=IDF`). If we baked IDF into
    the stored vectors, every new document would make all old vectors stale.
  * The query vector is just weight 1.0 per unique term; Qdrant multiplies in IDF.

The quality of lexical search is mostly decided by NORMALISATION: the same word
must become the same token in the chunk and in the question. Arabic PDFs need it
badly: presentation-form ligatures, optional diacritics, three spellings of alef,
ة/ه and ى/ي used interchangeably, Arabic-Indic digits, and the attached article ال.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

# Harakat, Quranic marks and superscript alef: optional in normal writing.
_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ]")
_CHAR_MAP = str.maketrans(
    {
        "ـ": None,  # tatweel (kashida), pure stretching: "الـكهرباء"
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",  # alef maqsura vs ya at word end
        "ة": "ه",  # ta marbuta vs ha at word end
        "٫": ".",  # Arabic decimal separator
        "٬": ",",  # Arabic thousands separator
        **{chr(0x0660 + d): str(d) for d in range(10)},  # ٠-٩
        **{chr(0x06F0 + d): str(d) for d in range(10)},  # ۰-۹ (Persian/Urdu forms)
    }
)
# Numbers keep their internal "." or "," ("213.45", "1,250"); words are runs of letters.
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# Light prefix stemming: conjunction/preposition + article glued to the noun.
# Longest first. Suffixes are left alone: stripping them conflates too much.
_AR_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_MIN_STEM = 2


def normalize(text: str) -> str:
    # NFKC folds Arabic presentation forms (U+FB50-FEFF, e.g. the "ﻻ" ligature PDFs
    # love to emit) and full-width Latin back to their base letters.
    text = unicodedata.normalize("NFKC", text).casefold()
    return _DIACRITICS.sub("", text).translate(_CHAR_MAP)


def _stem(token: str) -> str:
    for p in _AR_PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= _MIN_STEM:
            return token[len(p) :]
    return token


def tokenize(text: str) -> list[str]:
    text = _THOUSANDS.sub("", normalize(text))
    return [_stem(t) for t in _TOKEN.findall(text)]


# Question words and function words, removed from QUERIES only. BM25 scores sum over
# query terms, so dropping a term there is enough: documents keep every token and
# need no re-index. IDF alone does not silence them in a small, bilingual collection:
# "the" is rare among Arabic chunks, so it carries real weight and drags in noise.
# Measured on the paraphrase eval: hybrid MRR 0.369 -> 0.406, hit@10 75% -> 85%.
_STOP_EN = """a an the is are was were be been of to in on for at by with from and or what which
who whom when where why how do does did i my me we our you your this that these those it its
there their they them can could should would will much many any some please tell show give"""
_STOP_AR = """ما ماذا من في على الى إلى عن هل هو هي هذا هذه ذلك التي الذي كم متى اين أين كيف لماذا
و او أو مع عند كان كانت يكون لي لدي"""


def term_id(token: str) -> int:
    """Stable 32-bit id (Qdrant sparse indices are u32). Python's hash() is salted
    per process, so it would give different ids in the worker and the API."""
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class BM25:
    k1: float = 1.2  # tf saturation: the 5th repeat of a word adds little
    b: float = 0.75  # length normalisation strength (0 = none, 1 = full)
    avg_len: float = 40.0  # avg tokens per chunk; a fixed constant, see config

    def _vec(self, weights: dict[str, float]) -> SparseVec:
        # Merge hash collisions (vanishingly rare at 2^32, but must not crash).
        merged: dict[int, float] = {}
        for tok, w in weights.items():
            tid = term_id(tok)
            merged[tid] = merged.get(tid, 0.0) + w
        idx = sorted(merged)
        return SparseVec(indices=idx, values=[merged[i] for i in idx])

    def document(self, text: str) -> SparseVec:
        tokens = tokenize(text)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_len)
        return self._vec({t: tf * (self.k1 + 1) / (tf + norm) for t, tf in Counter(tokens).items()})

    def query(self, text: str) -> SparseVec:
        terms = [t for t in tokenize(text) if t not in STOPWORDS]
        return self._vec(dict.fromkeys(terms, 1.0))


# Normalised exactly like queries are ("التي" -> "تي" after article stripping).
STOPWORDS = frozenset(t for w in (_STOP_EN + _STOP_AR).split() for t in tokenize(w))
