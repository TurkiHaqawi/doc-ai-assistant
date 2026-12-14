"""Search endpoint: stage 1 (hybrid retrieval, milestone 4) + stage 2 (reranking, milestone 5)."""

from typing import Annotated

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, StringConstraints

from docai.config import get_settings
from docai.documents.store import DOC_ID_PATTERN
from docai.retrieval.pipeline import RetrievalTimings, retrieve
from docai.retrieval.search import Mode, SearchHit

router = APIRouter(prefix="/api", tags=["search"])

DocIdStr = Annotated[str, StringConstraints(pattern=DOC_ID_PATTERN)]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: Mode = "hybrid"
    limit: int = Field(10, ge=1, le=50)
    doc_ids: list[DocIdStr] | None = None
    rerank: bool = True
    # Stage-1 hits the reranker sees (default: DOCAI_RERANK_CANDIDATES); >= limit.
    candidates: int | None = Field(None, ge=1, le=50)


class SearchResponse(BaseModel):
    query: str
    mode: Mode
    collection: str
    hits: list[SearchHit]
    query_terms: int  # BM25 terms after normalisation (0 = lexical search is blind)
    reranked: bool
    candidates: int  # stage-1 hits retrieved (= limit when not reranking)
    reranker_model: str | None
    timings: RetrievalTimings


@router.post("/search", response_model=SearchResponse)
async def search(body: SearchRequest, request: Request) -> SearchResponse:
    settings = get_settings()
    r = await retrieve(
        request.app.state.qdrant,
        settings,
        body.query,
        mode=body.mode,
        limit=body.limit,
        rerank_hits=body.rerank,
        candidates=body.candidates,
        doc_ids=body.doc_ids,
    )
    return SearchResponse(
        query=body.query,
        mode=body.mode,
        collection=settings.collection_name,
        hits=r.hits,
        query_terms=r.query_terms,
        reranked=body.rerank,
        candidates=r.candidates,
        reranker_model=settings.reranker_model if body.rerank else None,
        timings=r.timings,
    )
