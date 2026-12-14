"""The Qdrant collection: schema, and the guard that keeps it consistent.

One point per chunk, with two NAMED vectors:
    dense  768-d e5 embedding, cosine distance (HNSW index)
    bm25   sparse BM25 term weights, IDF applied by Qdrant at query time

A collection is only meaningful for the exact models that filled it: a query
embedded by model B searched against vectors from model A returns confident
nonsense, with no error anywhere. So the collection records how it was built
(collection metadata) and indexing refuses to write into a mismatching one.
Changing the model means a NEW collection name and a full re-index.
"""

from __future__ import annotations

from qdrant_client import QdrantClient, models

from docai.config import Settings

DENSE = "dense"
SPARSE = "bm25"
SCHEMA_VERSION = 1

# Payload fields we filter on get an index; without one Qdrant scans every point.
_KEYWORD_INDEXES = ("doc_id", "index_run", "type", "lang")


class IncompatibleCollection(RuntimeError):
    pass


def expected_metadata(settings: Settings, dim: int) -> dict:
    return {
        "schema": SCHEMA_VERSION,
        "embedding_model": settings.embedding_model,
        "dim": dim,
        "bm25": {"k1": settings.bm25_k1, "b": settings.bm25_b, "avg_len": settings.bm25_avg_len},
    }


def ensure_collection(client: QdrantClient, settings: Settings, dim: int) -> None:
    """Create the collection if missing; verify it was built the same way if not."""
    name = settings.collection_name
    want = expected_metadata(settings, dim)
    if client.collection_exists(name):
        have = client.get_collection(name).config.metadata or {}
        if have != want:
            raise IncompatibleCollection(
                f"Collection {name!r} was built with {have}, but the current settings "
                f"need {want}. Point DOCAI_COLLECTION_NAME at a new collection and "
                "re-index, instead of mixing incompatible vectors."
            )
        return
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        metadata=want,
    )
    for field in _KEYWORD_INDEXES:
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def doc_filter(doc_id: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
    )


def delete_document_points(client: QdrantClient, settings: Settings, doc_id: str) -> None:
    if client.collection_exists(settings.collection_name):
        client.delete(settings.collection_name, models.FilterSelector(filter=doc_filter(doc_id)))
