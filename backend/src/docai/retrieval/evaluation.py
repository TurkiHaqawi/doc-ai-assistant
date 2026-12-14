"""Retrieval evaluation: does search put a chunk that ANSWERS the question near the top?

Gold labels come for free from the chunk-eval questions: every chunk whose embed_text
satisfies `must_contain` is a correct result (often several: the Arabic and the
English rendering of the same fact). No hand-labelled chunk ids, so the labels
survive re-chunking.

Metrics, per retrieval mode:
  hit@k   share of questions with a correct chunk in the top k. hit@5 is what the
          reranker (milestone 5) will see; hit@1 is "the first result is right".
  MRR     mean of 1/rank of the first correct chunk (0 if not in the top `depth`).
          One number that rewards rank 1 >> rank 2 >> rank 5.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from docai.chunking.evaluation import EvalQuestion, normalize
from docai.chunking.models import Chunk

KS = (1, 3, 5, 10, 20)


def gold_chunk_ids(q: EvalQuestion, chunks: Sequence[Chunk]) -> set[str]:
    alts = [[normalize(s) for s in alt] for alt in q.must_contain]
    return {
        c.chunk_id
        for c in chunks
        if any(all(s in normalize(c.embed_text) for s in alt) for alt in alts)
    }


def first_correct_rank(result_ids: Sequence[str], gold: set[str]) -> int | None:
    return next((i + 1 for i, cid in enumerate(result_ids) if cid in gold), None)


class ModeScore(BaseModel):
    mode: str
    n: int
    hit_at: dict[int, float]
    mrr: float


def score(mode: str, ranks: Sequence[int | None]) -> ModeScore:
    n = len(ranks)
    return ModeScore(
        mode=mode,
        n=n,
        hit_at={k: sum(r is not None and r <= k for r in ranks) / n for k in KS},
        mrr=sum(1 / r for r in ranks if r) / n,
    )
