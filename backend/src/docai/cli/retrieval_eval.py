"""Compare dense vs BM25 vs hybrid retrieval, with and without cross-encoder reranking.

docker compose exec api docai-retrieval-eval
docker compose exec api docai-retrieval-eval --questions data/eval/questions.json \\
    data/eval/questions_paraphrase.json --unanswerable data/eval/questions_unanswerable.json
docker compose exec api docai-retrieval-eval -v              # per-question ranks
docker compose exec api docai-retrieval-eval --no-rerank     # stage 1 only (fast)

Searches the WHOLE collection (every indexed document), like a real user would:
the bill's questions compete against the deck's chunks too.

Reports:
  1. hit@k / MRR per mode; "+rr" = stage-1 top N (--candidates) reranked.
  2. Candidate sweep: hybrid+rr for several N, next to the stage-1 ceiling (hit@N
     before reranking - the reranker can never beat it) and the estimated latency.
  3. By question language (Arabic vs English).
  4. Top-1 reranker scores of answerable vs unanswerable questions: can a score
     threshold tell "found it" from "not in the documents"? (Milestone 6 abstention)
"""

import argparse
import json
import re
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from docai.chunking.evaluation import EvalQuestion
from docai.chunking.models import ChunkSet
from docai.config import get_settings
from docai.documents.store import DocumentStore
from docai.indexing.embedder import get_embedder
from docai.indexing.sparse import BM25
from docai.qdrant import make_sync_client
from docai.retrieval.evaluation import KS, first_correct_rank, gold_chunk_ids, score
from docai.retrieval.reranker import Reranker, get_reranker
from docai.retrieval.search import SearchHit, SearchParams, rerank, search_sync

STAGE1 = ("dense", "sparse", "hybrid")
RERANKED = ("dense+rr", "hybrid+rr")
DEPTH = 20  # ranks beyond this count as a miss (MRR@20)
SWEEP = (5, 10, 20, 30, 40)
_ARABIC = re.compile(r"[؀-ۿ]")


class CachedReranker:
    """Scores each (question, passage) pair once per question, however many
    candidate lists contain it - and times only the real model calls."""

    def __init__(self, inner: Reranker):
        self.inner = inner
        self.model = inner.model
        self.cache: dict[str, float] = {}
        self.pairs = 0
        self.seconds = 0.0

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        todo = [p for p in dict.fromkeys(passages) if p not in self.cache]
        if todo:
            t = time.perf_counter()
            self.cache.update(zip(todo, self.inner.score(query, todo), strict=True))
            self.seconds += time.perf_counter() - t
            self.pairs += len(todo)
        return [self.cache[p] for p in passages]


def ids(hits: list[SearchHit]) -> list[str]:
    return [h.chunk_id for h in hits]


def found(ranks: list[int | None]) -> float:
    return sum(r is not None for r in ranks) / len(ranks)


def table(rows: dict[str, list[int | None]]) -> None:
    print(f"{'mode':<11}" + "".join(f"  hit@{k:<2}" for k in KS) + f"  MRR@{DEPTH}")
    for mode, ranks in rows.items():
        s = score(mode, ranks)
        print(f"{mode:<11}" + "".join(f"  {s.hit_at[k]:>5.0%} " for k in KS) + f"  {s.mrr:.3f}")


def spread(xs: list[float]) -> str:
    if not xs:
        return "-"
    return (
        f"n={len(xs):<3} min {min(xs):6.2f}  median {statistics.median(xs):6.2f}"
        f"  max {max(xs):6.2f}"
    )


def load_questions(paths: list[Path]) -> list[EvalQuestion]:
    out = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"✗ No question file at {path}")
        out += [EvalQuestion.model_validate(q) for q in json.loads(path.read_text())]
    return out


def main() -> int:
    settings = get_settings()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", type=Path, nargs="+", default=[Path("data/eval/questions.json")])
    ap.add_argument(
        "--unanswerable", type=Path, help="JSON list of {id, question} answered by NO document"
    )
    ap.add_argument("--candidates", type=int, default=settings.rerank_candidates)
    ap.add_argument("--no-rerank", action="store_true", help="stage 1 only")
    ap.add_argument("-v", "--verbose", action="store_true", help="per-question ranks")
    args = ap.parse_args()

    questions = load_questions(args.questions)
    unanswerable = json.loads(args.unanswerable.read_text()) if args.unanswerable else []
    store = DocumentStore(settings.data_dir)
    chunks = {}
    for doc_id in {q.doc_id for q in questions}:
        path = store.chunks_path(doc_id)
        if path.exists():
            chunks[doc_id] = ChunkSet.model_validate_json(path.read_text("utf-8")).chunks

    client = make_sync_client(settings, timeout=30)
    embedder = get_embedder()
    bm25 = BM25(k1=settings.bm25_k1, b=settings.bm25_b, avg_len=settings.bm25_avg_len)
    depth = max(DEPTH, *SWEEP, args.candidates)
    params = SearchParams(
        limit=depth, prefetch=max(settings.search_prefetch, depth), rrf_k=settings.rrf_k
    )
    base = None if args.no_rerank else get_reranker()

    def stage1(question: str) -> dict[str, list[SearchHit]]:
        dense, sparse = embedder.embed_query(question), bm25.query(question)
        return {
            m: search_sync(client, settings.collection_name, dense, sparse, m, params)
            for m in STAGE1
        }

    modes = STAGE1 + (RERANKED if base else ())
    ranks: dict[str, list[int | None]] = {m: [] for m in modes}
    sweep: dict[int, list[int | None]] = {n: [] for n in SWEEP}
    ceiling: dict[int, list[int | None]] = {n: [] for n in SWEEP}
    top1: dict[str, list[float]] = {"right": [], "wrong": [], "none": []}
    pairs, seconds = 0, 0.0
    no_gold = []
    width = max(len(q.id) for q in questions)
    if args.verbose:
        print(f"{'question':<{width}}  " + " ".join(f"{m:>9}" for m in modes))

    for q in questions:
        gold = gold_chunk_ids(q, chunks.get(q.doc_id, []))
        if not gold:
            no_gold.append(q.id)  # a chunking failure, not a retrieval one
        hits = stage1(q.question)
        for m in STAGE1:
            ranks[m].append(first_correct_rank(ids(hits[m][:DEPTH]), gold))
        if base:
            rr = CachedReranker(base)
            for m in ("dense", "hybrid"):
                out = rerank(q.question, hits[m][: args.candidates], rr, DEPTH)
                ranks[f"{m}+rr"].append(first_correct_rank(ids(out), gold))
                if m == "hybrid" and out:
                    outcome = "right" if out[0].chunk_id in gold else "wrong"
                    top1[outcome].append(out[0].rerank_score or 0.0)
            for n in SWEEP:
                out = rerank(q.question, hits["hybrid"][:n], rr, DEPTH)
                sweep[n].append(first_correct_rank(ids(out), gold))
                ceiling[n].append(first_correct_rank(ids(hits["hybrid"][:n]), gold))
            pairs, seconds = pairs + rr.pairs, seconds + rr.seconds
        if args.verbose:
            row = " ".join(f"{r if r else '-':>9}" for r in (ranks[m][-1] for m in modes))
            print(f"{q.id:<{width}}  {row}   {q.question}")

    if base:
        for u in unanswerable:
            hits = stage1(u["question"])["hybrid"][: args.candidates]
            out = rerank(u["question"], hits, base, 1)
            if out:
                top1["none"].append(out[0].rerank_score or 0.0)
                if args.verbose:
                    print(f"  unanswerable {u['id']:<24} top-1 {out[0].rerank_score:6.2f}")

    print(f"\n{len(questions)} questions, searching collection {settings.collection_name!r}")
    if no_gold:
        print(f"⚠ no single chunk answers: {', '.join(no_gold)}")
    print()
    table(ranks)
    if not base:
        return 0

    ms_pair = 1000 * seconds / max(pairs, 1)
    print(f"\nCandidate sweep: hybrid top N -> reranked ({ms_pair:.0f} ms per pair measured)")
    print(f"{'N':>4}  {'ceiling':>8}  {'hit@1':>6}  {'hit@5':>6}  {'MRR':>6}  {'~ms/query':>9}")
    for n in SWEEP:
        s = score("", sweep[n])
        print(
            f"{n:>4}  {found(ceiling[n]):>8.0%}  {s.hit_at[1]:>6.0%}  {s.hit_at[5]:>6.0%}"
            f"  {s.mrr:>6.3f}  {n * ms_pair:>9.0f}"
        )

    print("\nBy question language")
    for lang, arabic in (("ar", True), ("en", False)):
        idx = [i for i, q in enumerate(questions) if bool(_ARABIC.search(q.question)) == arabic]
        if idx:
            print(f"{lang}: {len(idx)} questions")
            table({m: [ranks[m][i] for i in idx] for m in ("hybrid", "hybrid+rr")})

    print("\nTop-1 reranker logit (hybrid+rr): can a threshold detect 'not in the documents'?")
    print(f"  answerable, top-1 correct  {spread(top1['right'])}")
    print(f"  answerable, top-1 wrong    {spread(top1['wrong'])}")
    print(f"  unanswerable               {spread(top1['none'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
