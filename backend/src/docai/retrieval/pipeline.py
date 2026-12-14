"""Query-time retrieval shared by /api/search and /api/ask: embed -> hybrid -> rerank.

Model work (embedding, reranking) is CPU-bound and blocking, so it runs in the
threadpool; the Qdrant call is natively async. Models load lazily on first use and
the load time is reported, so a slow first query is explained rather than mysterious.
"""

from __future__ import annotations

import time

from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient

from docai.config import Settings
from docai.indexing.embedder import get_embedder
from docai.indexing.embedder import is_loaded as embedder_loaded
from docai.indexing.sparse import BM25
from docai.retrieval.reranker import get_reranker
from docai.retrieval.reranker import is_loaded as reranker_loaded
from docai.retrieval.search import Mode, SearchHit, SearchParams, rerank, search_async


class RetrievalTimings(BaseModel):
    # Load times appear only on the first query after an API (re)start.
    model_load_ms: float | None = None
    reranker_load_ms: float | None = None
    embed_ms: float
    search_ms: float
    rerank_ms: float | None = None


class Retrieved(BaseModel):
    hits: list[SearchHit]
    query_terms: int  # BM25 terms after normalisation (0 = lexical search is blind)
    candidates: int  # stage-1 hits retrieved (= limit when not reranking)
    timings: RetrievalTimings


def _ms(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 1)


async def retrieve(
    client: AsyncQdrantClient,
    settings: Settings,
    query: str,
    *,
    mode: Mode = "hybrid",
    limit: int = 10,
    rerank_hits: bool = True,
    candidates: int | None = None,
    doc_ids: list[str] | None = None,
) -> Retrieved:
    n_candidates = max(candidates or settings.rerank_candidates, limit)
    stage1_limit = n_candidates if rerank_hits else limit

    load_ms = None
    if not embedder_loaded():
        t = time.perf_counter()
        await run_in_threadpool(get_embedder)
        load_ms = _ms(t)
    embedder = get_embedder()

    t = time.perf_counter()
    dense = await run_in_threadpool(embedder.embed_query, query)
    sparse = BM25(k1=settings.bm25_k1, b=settings.bm25_b, avg_len=settings.bm25_avg_len).query(
        query
    )
    embed_ms = _ms(t)

    hits: list[SearchHit] = []
    t = time.perf_counter()
    if await client.collection_exists(settings.collection_name):
        params = SearchParams(
            limit=stage1_limit,
            prefetch=max(settings.search_prefetch, stage1_limit),
            rrf_k=settings.rrf_k,
            doc_ids=doc_ids,
        )
        hits = await search_async(client, settings.collection_name, dense, sparse, mode, params)
    search_ms = _ms(t)

    rr_load_ms = rerank_ms = None
    if rerank_hits and hits:
        if not reranker_loaded():
            t = time.perf_counter()
            await run_in_threadpool(get_reranker)
            rr_load_ms = _ms(t)
        t = time.perf_counter()
        # ~30 ms per candidate of pure CPU work: never on the event loop.
        hits = await run_in_threadpool(rerank, query, hits, get_reranker(), limit)
        rerank_ms = _ms(t)

    return Retrieved(
        hits=hits,
        query_terms=len(sparse.indices),
        candidates=stage1_limit,
        timings=RetrievalTimings(
            model_load_ms=load_ms,
            reranker_load_ms=rr_load_ms,
            embed_ms=embed_ms,
            search_ms=search_ms,
            rerank_ms=rerank_ms,
        ),
    )
