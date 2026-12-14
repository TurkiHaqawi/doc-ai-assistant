"""Hybrid search: dense + BM25 candidate lists, fused by Reciprocal Rank Fusion.

Why fuse RANKS and not scores: a cosine similarity (~0.75-0.90 for e5, squeezed
into a narrow band) and a BM25 score (0..30+, unbounded, query-length dependent)
live on unrelated scales. Any weighted sum needs per-corpus tuning and breaks when
the corpus changes. RRF ignores the scores entirely:

    rrf(d) = sum over lists L containing d of  1 / (k + rank_L(d))     (rank from 0)

A chunk ranked high by EITHER retriever surfaces; one ranked high by BOTH wins.
k (60 by convention) damps the head: with k=60, rank 0 vs rank 5 is 1/60 vs 1/65,
a gentle preference, so one retriever's top hit cannot single-handedly dominate.

The fusion runs inside Qdrant (prefetch + RrfQuery). For teaching and debugging we
also fetch the two candidate lists themselves in the same batch request, so every
hit can show "dense rank 7, bm25 rank 1" - which is exactly how you learn what each
retriever contributes. In a latency-critical service you would drop the extras.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, QdrantClient, models

from docai.chunking.chunker import BREADCRUMB_SEP
from docai.chunking.models import ChunkType, Lang, SourceRegion
from docai.indexing.collection import DENSE, SPARSE
from docai.indexing.sparse import SparseVec
from docai.retrieval.reranker import Reranker

Mode = Literal["hybrid", "dense", "sparse"]


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    seq: int
    type: ChunkType
    section_path: list[str]
    text: str
    pages: list[int]
    regions: list[SourceRegion]
    lang: Lang
    rank: int  # 1-based position in the returned list
    score: float  # RRF score (hybrid), cosine (dense) or BM25 (sparse)
    dense_rank: int | None  # 1-based rank in the dense candidates; None = not in them
    sparse_rank: int | None  # None = shares no term with the query (or beyond prefetch)
    # Set only when the hits were reranked (stage 2):
    stage1_rank: int | None = None  # 1-based rank BEFORE reranking
    rerank_score: float | None = None  # cross-encoder logit; comparable across queries


class SearchParams(BaseModel):
    limit: int = 10
    prefetch: int = 40  # candidates per retriever before fusion
    rrf_k: int = 60
    doc_ids: list[str] | None = None


def _filter(doc_ids: Sequence[str] | None) -> models.Filter | None:
    if not doc_ids:
        return None
    return models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids)))]
    )


def build_requests(
    dense: list[float], sparse: SparseVec, p: SearchParams
) -> list[models.QueryRequest]:
    """[dense candidates, sparse candidates, fused] - one round trip for all three."""
    flt = _filter(p.doc_ids)
    sv = models.SparseVector(indices=sparse.indices, values=sparse.values)
    # Payloads are small (a chunk's text + metadata); fetching them for the candidate
    # lists too keeps the code simple and lets mode=dense/sparse reuse this batch.
    candidates = dict(with_payload=True, filter=flt, limit=p.prefetch)
    return [
        models.QueryRequest(query=dense, using=DENSE, **candidates),
        models.QueryRequest(query=sv, using=SPARSE, **candidates),
        models.QueryRequest(
            prefetch=[
                models.Prefetch(query=dense, using=DENSE, filter=flt, limit=p.prefetch),
                models.Prefetch(query=sv, using=SPARSE, filter=flt, limit=p.prefetch),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=p.rrf_k)),
            filter=flt,
            limit=p.limit,
            with_payload=True,
        ),
    ]


def assemble(responses: list[models.QueryResponse], mode: Mode, limit: int) -> list[SearchHit]:
    dense_pts, sparse_pts, fused_pts = (r.points for r in responses)
    dense_rank = {str(pt.id): i + 1 for i, pt in enumerate(dense_pts)}
    sparse_rank = {str(pt.id): i + 1 for i, pt in enumerate(sparse_pts)}
    chosen = {"hybrid": fused_pts, "dense": dense_pts, "sparse": sparse_pts}[mode][:limit]
    hits = []
    for i, pt in enumerate(chosen):
        pid = str(pt.id)
        hits.append(
            SearchHit(
                **(pt.payload or {}),
                rank=i + 1,
                score=pt.score,
                dense_rank=dense_rank.get(pid),
                sparse_rank=sparse_rank.get(pid),
            )
        )
    return hits


def search_sync(
    client: QdrantClient,
    collection: str,
    dense: list[float],
    sparse: SparseVec,
    mode: Mode = "hybrid",
    params: SearchParams | None = None,
) -> list[SearchHit]:
    p = params or SearchParams()
    responses = client.query_batch_points(collection, build_requests(dense, sparse, p))
    return assemble(responses, mode, p.limit)


def rerank_passage(hit: SearchHit) -> str:
    """What the cross-encoder reads: the section breadcrumb + the chunk body,
    the same shape as the embed_text the chunk was indexed with."""
    if not hit.section_path:
        return hit.text
    return f"{BREADCRUMB_SEP.join(hit.section_path)}\n\n{hit.text}"


def rerank(query: str, hits: list[SearchHit], reranker: Reranker, limit: int) -> list[SearchHit]:
    """Stage 2: rescore stage-1 hits with the cross-encoder, keep the best `limit`.

    Reorders only - a chunk stage 1 did not return can never appear here.
    """
    if not hits:
        return []
    scores = reranker.score(query, [rerank_passage(h) for h in hits])
    # sorted() is stable: on a tie the stage-1 order decides.
    order = sorted(range(len(hits)), key=lambda i: -scores[i])[:limit]
    return [
        hits[i].model_copy(
            update={"rank": new + 1, "stage1_rank": hits[i].rank, "rerank_score": scores[i]}
        )
        for new, i in enumerate(order)
    ]


async def search_async(
    client: AsyncQdrantClient,
    collection: str,
    dense: list[float],
    sparse: SparseVec,
    mode: Mode = "hybrid",
    params: SearchParams | None = None,
) -> list[SearchHit]:
    p = params or SearchParams()
    responses = await client.query_batch_points(collection, build_requests(dense, sparse, p))
    return assemble(responses, mode, p.limit)
