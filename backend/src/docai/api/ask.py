"""Question answering: retrieval (milestones 4-5) + grounded, cited generation (milestone 6)."""

import json
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, StringConstraints

from docai.config import get_settings
from docai.documents.store import DOC_ID_PATTERN, DocumentStore
from docai.generation.answer import answer_question
from docai.generation.audit import AuditLog, exposure
from docai.generation.models import Answer
from docai.generation.providers import get_generator, get_local_generator
from docai.retrieval.pipeline import RetrievalTimings, retrieve
from docai.retrieval.search import SearchHit

router = APIRouter(prefix="/api", tags=["ask"])

DocIdStr = Annotated[str, StringConstraints(pattern=DOC_ID_PATTERN)]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    doc_ids: list[DocIdStr] | None = None
    # auto  = cloud model for cloud-allowed evidence, local model for the rest;
    # cloud = cloud model only (private evidence -> "local_only" abstention);
    # local = local model only: nothing leaves the machine, whatever the consent.
    provider: Literal["auto", "cloud", "local"] = "auto"


class AskResponse(BaseModel):
    answer: Answer
    # The reranked passages the answer was built from (sent or not), for display.
    # Shown locally only; what was SENT is answer.sources.
    passages: list[SearchHit]
    llm_configured: bool  # cloud model (API key set)
    local_llm_available: bool  # local model server up, model pulled
    retrieval: RetrievalTimings


def audit_log() -> AuditLog:
    return AuditLog(get_settings().data_dir / "audit" / "llm_requests.jsonl")


@router.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest, request: Request) -> AskResponse:
    settings = get_settings()
    r = await retrieve(
        request.app.state.qdrant,
        settings,
        body.question,
        limit=settings.answer_context_chunks,
        doc_ids=body.doc_ids,
    )
    store = DocumentStore(settings.data_dir)
    # Consent is read on every request: revoking it takes effect immediately.
    allowed = await run_in_threadpool(store.cloud_allowed_ids)
    cloud = get_generator()
    local = await run_in_threadpool(get_local_generator)  # cached HTTP probe
    primary, fallback = {
        "auto": (cloud, local),
        "cloud": (cloud, None),
        "local": (local, None),
    }[body.provider]
    answer = await run_in_threadpool(
        answer_question,
        body.question,
        r.hits,
        allowed=allowed,
        generator=primary,
        local=fallback,
        settings=settings,
        audit=audit_log(),
    )
    return AskResponse(
        answer=answer,
        passages=r.hits,
        llm_configured=cloud is not None,
        local_llm_available=local is not None,
        retrieval=r.timings,
    )


class ModelInfo(BaseModel):
    available: bool
    model: str | None
    cloud: bool  # True = passages leave the machine when this model answers


class ModelsStatus(BaseModel):
    cloud: ModelInfo
    local: ModelInfo


@router.get("/models", response_model=ModelsStatus)
async def models_status() -> ModelsStatus:
    """Which answer models can be used right now (for the UI, before a question is asked)."""
    settings = get_settings()
    cloud = get_generator()
    local = await run_in_threadpool(get_local_generator)  # cached HTTP probe
    return ModelsStatus(
        cloud=ModelInfo(available=cloud is not None, model=settings.llm_model, cloud=True),
        local=ModelInfo(
            available=local is not None, model=settings.local_llm_model or None, cloud=False
        ),
    )


class Exposure(BaseModel):
    doc_id: str
    requests: int  # cloud requests that included this document
    sent_chunks: int  # distinct current passages ever sent
    total_chunks: int
    last_sent: str | None


@router.get("/audit/exposure", response_model=list[Exposure])
def llm_exposure() -> list[Exposure]:
    """How much of each document has left the machine, from the audit log."""
    store = DocumentStore(get_settings().data_dir)
    ids: dict[str, set[str]] = {}
    for meta in store.list():
        path = store.chunks_path(meta.doc_id)
        if path.exists():
            chunks = json.loads(path.read_text("utf-8"))["chunks"]
            ids[meta.doc_id] = {c["chunk_id"] for c in chunks}
    stats = exposure(audit_log().entries(), ids)
    return [Exposure(doc_id=d, **x) for d, x in stats.items()]


@router.get("/audit/llm")
def llm_audit(n: Annotated[int, Query(ge=1, le=500)] = 50) -> list[dict]:
    """The most recent requests that sent document text to a cloud LLM (newest first)."""
    return audit_log().tail(n)
