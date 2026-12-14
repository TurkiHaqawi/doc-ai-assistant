"""Write one document's chunks into Qdrant - idempotently, with no empty window.

Re-indexing a document (after a re-chunk, a re-parse, a crash) must leave EXACTLY
the new chunks behind. Upserting by chunk id alone is not enough: if the old run
had 18 chunks and the new one has 15, points 16-18 survive as orphans that search
still returns and the LLM would cite - text that no longer exists anywhere.

    1. tag every new point with a fresh `index_run` id and upsert it
    2. then delete this doc's points whose index_run is NOT the new one

Upsert-then-delete instead of delete-then-upsert: in between, search sees the old
and new versions side by side for a moment (harmless), never zero results for the
document. A crash between 1 and 2 leaves orphans only until the retry finishes.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from docai.chunking.models import Chunk, ChunkSet
from docai.config import Settings
from docai.indexing.collection import DENSE, SPARSE, doc_filter, ensure_collection
from docai.indexing.embedder import Embedder
from docai.indexing.sparse import BM25

logger = logging.getLogger(__name__)

UPSERT_BATCH = 64


@dataclass(frozen=True)
class IndexResult:
    run_id: str
    points: int
    removed_stale: int
    seconds: float


def chunk_payload(chunk: Chunk, chunk_set: ChunkSet, filename: str, run_id: str) -> dict:
    """Everything search results and citations need, without a trip back to disk."""
    return {
        "doc_id": chunk_set.doc_id,
        "chunk_id": chunk.chunk_id,
        "seq": chunk.seq,
        "type": chunk.type,
        "section_path": chunk.section_path,
        "text": chunk.text,
        "pages": chunk.pages,
        "regions": [r.model_dump() for r in chunk.regions],
        "lang": chunk.lang,
        "token_count": chunk.token_count,
        "filename": filename,
        "chunker": chunk_set.chunker,
        "index_run": run_id,
    }


def index_chunk_set(
    client: QdrantClient,
    settings: Settings,
    chunk_set: ChunkSet,
    filename: str,
    embedder: Embedder,
    bm25: BM25,
) -> IndexResult:
    started = time.perf_counter()
    name = settings.collection_name
    ensure_collection(client, settings, embedder.dim)
    run_id = uuid.uuid4().hex
    doc_id = chunk_set.doc_id

    chunks = chunk_set.chunks
    # The same text the token budget was computed on: breadcrumb + body.
    dense = embedder.embed_passages([c.embed_text for c in chunks])
    points = []
    for chunk, vec in zip(chunks, dense, strict=True):
        sparse = bm25.document(chunk.embed_text)
        points.append(
            models.PointStruct(
                id=chunk.chunk_id,  # deterministic uuid5 -> re-runs overwrite in place
                vector={
                    DENSE: vec,
                    SPARSE: models.SparseVector(indices=sparse.indices, values=sparse.values),
                },
                payload=chunk_payload(chunk, chunk_set, filename, run_id),
            )
        )
    for i in range(0, len(points), UPSERT_BATCH):
        client.upsert(name, points[i : i + UPSERT_BATCH], wait=True)

    stale = models.Filter(
        must=doc_filter(doc_id).must,
        must_not=[models.FieldCondition(key="index_run", match=models.MatchValue(value=run_id))],
    )
    removed = client.count(name, count_filter=stale, exact=True).count
    if removed:
        client.delete(name, models.FilterSelector(filter=stale), wait=True)

    return IndexResult(run_id, len(points), removed, time.perf_counter() - started)
