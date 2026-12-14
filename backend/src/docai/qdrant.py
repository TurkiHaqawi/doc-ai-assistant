"""Qdrant client factories. One place decides how we connect."""

from functools import lru_cache

from qdrant_client import AsyncQdrantClient, QdrantClient

from docai.config import Settings, get_settings


def _api_key(settings: Settings) -> str | None:
    return settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None


def make_async_client(settings: Settings) -> AsyncQdrantClient:
    """Used by the API (async request handlers)."""
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=_api_key(settings),
        timeout=settings.qdrant_timeout_s,
        # We report connectivity/version via /api/health instead of a blocking
        # check at construction time, so the API can boot even if Qdrant is still starting.
        check_compatibility=False,
    )


def make_sync_client(settings: Settings, timeout: int | None = None) -> QdrantClient:
    """Used by CLI tools and the ingestion worker (which needs a longer timeout)."""
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=_api_key(settings),
        timeout=timeout or settings.qdrant_timeout_s,
        check_compatibility=False,
    )


@lru_cache(maxsize=1)
def get_shared_sync_client() -> QdrantClient:
    """One pooled sync client per process, for sync API handlers (threadpool)."""
    return make_sync_client(get_settings())
