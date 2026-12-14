"""Chunk-quality evaluation: is each question ANSWERABLE FROM A SINGLE CHUNK?

Retrieval returns chunks. If the facts needed for an answer (e.g. the key "Invoice
Date" and its value "14-03-2024") are split across two chunks, even perfect retrieval
returns half an answer. This metric needs no embeddings, so chunking can be judged
before indexing exists. Milestones 4-5 reuse the same questions for retrieval recall.

Question file (JSON list):
  {"id": "...", "question": "...", "doc_id": "...",
   "must_contain": [["key", "value"], ["Key EN", "value EN"]]}
`must_contain` is a list of ALTERNATIVES; each alternative is a list of strings that
must all appear in ONE chunk's embed_text. Any satisfied alternative = answerable.
"""

import re

from pydantic import BaseModel

from docai.chunking.models import Chunk, ChunkSet

# Arabic-Indic (٠-٩) and Extended/Persian (۰-۹) digits -> ASCII; Arabic decimal/thousands seps.
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def normalize(text: str) -> str:
    t = text.translate(_DIGITS)
    t = _THOUSANDS.sub("", t)  # 1,234.56 -> 1234.56
    return re.sub(r"\s+", " ", t).casefold().strip()


class EvalQuestion(BaseModel):
    id: str
    question: str
    doc_id: str
    must_contain: list[list[str]]


class EvalResult(BaseModel):
    id: str
    question: str
    answerable: bool
    chunk_seq: int | None = None  # first chunk that satisfies it


def find_answering_chunk(q: EvalQuestion, chunks: list[Chunk]) -> Chunk | None:
    alts = [[normalize(s) for s in alt] for alt in q.must_contain]
    for c in chunks:
        text = normalize(c.embed_text)
        if any(all(s in text for s in alt) for alt in alts):
            return c
    return None


def evaluate(questions: list[EvalQuestion], sets: dict[str, ChunkSet]) -> list[EvalResult]:
    results = []
    for q in questions:
        cs = sets.get(q.doc_id)
        hit = find_answering_chunk(q, cs.chunks) if cs else None
        results.append(
            EvalResult(
                id=q.id,
                question=q.question,
                answerable=hit is not None,
                chunk_seq=hit.seq if hit else None,
            )
        )
    return results
