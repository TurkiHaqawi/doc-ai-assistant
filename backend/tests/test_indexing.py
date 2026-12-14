"""Indexing + hybrid search against Qdrant's in-process (":memory:") mode, no Docker."""

import math

import pytest
from qdrant_client import QdrantClient

from docai.chunking.models import Chunk, ChunkingConfig, ChunkSet, compute_stats
from docai.config import Settings
from docai.indexing.collection import IncompatibleCollection, ensure_collection
from docai.indexing.indexer import index_chunk_set
from docai.indexing.sparse import BM25, term_id, tokenize
from docai.retrieval.search import SearchParams, search_sync

DIM = 16
# Local mode ignores payload indexes (it scans); harmless for tests.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


class FakeEmbedder:
    """Bag-of-words hashed into 16 dims: texts sharing words point the same way."""

    model = "fake"
    dim = DIM

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for tok in tokenize(text):
            v[term_id(tok) % DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_set(doc_id: str, texts: list[str]) -> ChunkSet:
    chunks = [
        Chunk(
            chunk_id=f"00000000-0000-0000-{int(doc_id, 16) % 10_000:04d}-{i:012d}",
            seq=i,
            type="text",
            section_path=["S"],
            text=t,
            embed_text=t,
            token_count=10,
            pages=[1],
            regions=[],
            lang="en",
        )
        for i, t in enumerate(texts)
    ]
    return ChunkSet(
        doc_id=doc_id,
        chunker="test",
        config=ChunkingConfig(),
        model="fake",
        model_max_tokens=512,
        stats=compute_stats(chunks, 512),
        chunks=chunks,
    )


@pytest.fixture
def env():
    settings = Settings(collection_name="test_docs")
    return QdrantClient(":memory:"), settings, FakeEmbedder(), BM25()


def count(client, settings, doc_id=None):
    from docai.indexing.collection import doc_filter

    flt = doc_filter(doc_id) if doc_id else None
    return client.count(settings.collection_name, count_filter=flt, exact=True).count


def test_reindex_with_fewer_chunks_leaves_no_orphans(env):
    client, settings, emb, bm25 = env
    doc = "aaaaaaaaaaaaaaaa"
    index_chunk_set(client, settings, make_set(doc, ["a", "b", "c"]), "f.pdf", emb, bm25)
    assert count(client, settings, doc) == 3

    res = index_chunk_set(client, settings, make_set(doc, ["a2", "b2"]), "f.pdf", emb, bm25)
    assert res.points == 2 and res.removed_stale == 1
    assert count(client, settings, doc) == 2


def test_reindex_does_not_touch_other_documents(env):
    client, settings, emb, bm25 = env
    index_chunk_set(client, settings, make_set("aaaaaaaaaaaaaaaa", ["x", "y"]), "a", emb, bm25)
    index_chunk_set(client, settings, make_set("bbbbbbbbbbbbbbbb", ["z"]), "b", emb, bm25)
    index_chunk_set(client, settings, make_set("aaaaaaaaaaaaaaaa", ["x"]), "a", emb, bm25)
    assert count(client, settings, "bbbbbbbbbbbbbbbb") == 1
    assert count(client, settings) == 2


def test_collection_built_by_another_model_is_refused(env):
    client, settings, _, _ = env
    ensure_collection(client, settings, DIM)
    ensure_collection(client, settings, DIM)  # same settings: fine, idempotent
    other = settings.model_copy(update={"embedding_model": "some/other-model"})
    with pytest.raises(IncompatibleCollection):
        ensure_collection(client, other, DIM)


def test_hybrid_search_ranks_and_filters(env):
    client, settings, emb, bm25 = env
    texts = [
        "invoice date 14-03-2024",
        "meter reading at start of period 12345",
        "account number 12345678901",
        "customer care phone",
    ]
    index_chunk_set(client, settings, make_set("aaaaaaaaaaaaaaaa", texts), "bill", emb, bm25)
    index_chunk_set(client, settings, make_set("bbbbbbbbbbbbbbbb", ["unrelated"]), "x", emb, bm25)

    q = "what is the account number"
    p = SearchParams(limit=3)
    hits = search_sync(
        client, settings.collection_name, emb.embed_query(q), bm25.query(q), "hybrid", p
    )
    assert hits[0].text == "account number 12345678901"
    assert hits[0].rank == 1 and hits[0].dense_rank and hits[0].sparse_rank == 1
    # Shares no term with the query: absent from the BM25 candidates.
    assert all(h.sparse_rank is None for h in hits if h.text == "customer care phone")

    for mode in ("dense", "sparse"):
        assert (
            search_sync(
                client, settings.collection_name, emb.embed_query(q), bm25.query(q), mode, p
            )[0].text
            == "account number 12345678901"
        )

    only_b = SearchParams(limit=5, doc_ids=["bbbbbbbbbbbbbbbb"])
    hits = search_sync(
        client, settings.collection_name, emb.embed_query(q), bm25.query(q), "hybrid", only_b
    )
    assert {h.doc_id for h in hits} == {"bbbbbbbbbbbbbbbb"}


def test_retrieval_metrics():
    from docai.retrieval.evaluation import first_correct_rank, score

    assert first_correct_rank(["x", "g", "g2"], {"g", "g2"}) == 2
    assert first_correct_rank(["x"], {"g"}) is None
    s = score("hybrid", [1, 2, None, 4])
    assert s.hit_at[1] == 0.25 and s.hit_at[3] == 0.5 and s.hit_at[5] == 0.75
    assert math.isclose(s.mrr, (1 + 0.5 + 0.25) / 4)
