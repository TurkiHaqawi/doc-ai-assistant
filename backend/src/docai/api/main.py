"""FastAPI application: the online (query-time) side of the system."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from docai.api.ask import router as ask_router
from docai.api.documents import router as documents_router
from docai.api.search import router as search_router
from docai.config import get_settings
from docai.qdrant import make_async_client

logger = logging.getLogger("docai.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    # Created ONCE per process: it holds a connection pool. Creating a client
    # per request would leak sockets and add a TCP handshake to every call.
    app.state.qdrant = make_async_client(settings)
    logger.info("Qdrant client configured for %s", settings.qdrant_url)
    try:
        yield
    finally:
        await app.state.qdrant.close()


app = FastAPI(title=get_settings().app_name, version="0.1.0", lifespan=lifespan)
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(ask_router)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    qdrant: Literal["up", "down"]
    collections: list[str] = []
    detail: str | None = None


@app.get("/api/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse | JSONResponse:
    try:
        result = await request.app.state.qdrant.get_collections()
    except Exception as exc:  # connection refused, timeout, DNS failure, ...
        logger.warning("Qdrant health check failed: %r", exc)
        body = HealthResponse(status="degraded", qdrant="down", detail=type(exc).__name__)
        # 503 (not 200 + error text): load balancers, Docker healthchecks and the
        # frontend can all react to the status code without parsing the body.
        return JSONResponse(status_code=503, content=body.model_dump())

    return HealthResponse(
        status="ok",
        qdrant="up",
        collections=[c.name for c in result.collections],
    )
