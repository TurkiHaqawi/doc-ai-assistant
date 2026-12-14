"""Stage 2: reranking logic and the search endpoint's two-stage flow, with fake models."""

import pytest
from fastapi.testclient import TestClient

import docai.retrieval.pipeline as pipeline
from docai.api.main import app
from docai.indexing.sparse import tokenize
from docai.retrieval.reranker import prepare
from docai.retrieval.search import SearchHit, rerank, rerank_passage


class FakeReranker:
    """Score = how many query words the passage contains. Records every call."""

    model = "fake-reranker"

    def __init__(self):
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query, passages):
        self.calls.append((query, list(passages)))
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(p)))) for p in passages]


def hit(rank: int, text: str, section: list[str] | None = None) -> SearchHit:
    return SearchHit(
        chunk_id=f"c{rank}",
        doc_id="d" * 16,
        filename="f.pdf",
        seq=rank,
        type="text",
        section_path=section if section is not None else [],
        text=text,
        pages=[1],
        regions=[],
        lang="en",
        rank=rank,
        score=1 / (60 + rank),
        dense_rank=rank,
        sparse_rank=None,
    )


STAGE1 = [
    hit(1, "customer care phone number"),
    hit(2, "the invoice date is 14-03-2024"),
    hit(3, "chart axis september december"),
    hit(4, "invoice date and due date of this invoice"),
]


def test_rerank_reorders_and_remembers_stage1_rank():
    out = rerank("invoice date", STAGE1, FakeReranker(), limit=10)
    assert [h.chunk_id for h in out] == ["c2", "c4", "c1", "c3"]  # ties keep stage-1 order
    assert [h.rank for h in out] == [1, 2, 3, 4]
    assert [h.stage1_rank for h in out] == [2, 4, 1, 3]
    assert out[0].rerank_score == 2.0
    assert out[0].score == STAGE1[1].score  # stage-1 score kept for comparison
    assert STAGE1[1].rank == 2  # inputs untouched


def test_rerank_cuts_to_limit():
    out = rerank("invoice date", STAGE1, FakeReranker(), limit=2)
    assert [h.chunk_id for h in out] == ["c2", "c4"]


def test_rerank_never_invents_hits():
    out = rerank("invoice date", STAGE1[:1], FakeReranker(), limit=10)
    assert [h.chunk_id for h in out] == ["c1"]  # the right chunk was not in stage 1


def test_rerank_empty_does_not_call_model():
    model = FakeReranker()
    assert rerank("anything", [], model, limit=5) == []
    assert model.calls == []


def test_reranker_reads_breadcrumb_and_body():
    assert rerank_passage(hit(1, "body", ["Invoice Summary", "Dates"])) == (
        "Invoice Summary › Dates\n\nbody"
    )
    assert rerank_passage(hit(1, "body")) == "body"


def test_prepare_converts_arabic_digits_only():
    assert prepare("الضريبة: ٢٧٫٨٤ و ۱۲٬۰۰۰") == "الضريبة: 27.84 و 12,000"
    assert prepare("VAT 27.84") == "VAT 27.84"


# --- endpoint -------------------------------------------------------------------


class FakeEmbedder:
    def embed_query(self, text):
        return [0.0] * 4


class FakeQdrant:
    async def collection_exists(self, name):
        return True


@pytest.fixture
def api(monkeypatch):
    calls = {"stage1_limit": [], "reranker_loaded": 0}
    reranker = FakeReranker()

    async def fake_search(client, collection, dense, sparse, mode, params):
        calls["stage1_limit"].append(params.limit)
        return [
            hit(i + 1, f"chunk {i} invoice" if i == 7 else f"chunk {i}")
            for i in range(params.limit)
        ]

    def load_reranker():
        calls["reranker_loaded"] += 1
        return reranker

    monkeypatch.setattr(pipeline, "embedder_loaded", lambda: True)
    monkeypatch.setattr(pipeline, "get_embedder", FakeEmbedder)
    monkeypatch.setattr(pipeline, "reranker_loaded", lambda: True)
    monkeypatch.setattr(pipeline, "get_reranker", load_reranker)
    monkeypatch.setattr(pipeline, "search_async", fake_search)
    app.state.qdrant = FakeQdrant()
    yield TestClient(app), calls  # no `with`: no lifespan, no real Qdrant
    del app.state.qdrant


def test_search_reranks_candidates_down_to_limit(api):
    client, calls = api
    body = client.post(
        "/api/search", json={"query": "invoice", "limit": 3, "candidates": 10}
    ).json()
    assert calls["stage1_limit"] == [10]  # stage 1 fetched the candidates...
    assert len(body["hits"]) == 3  # ...stage 2 returned `limit`
    assert body["hits"][0]["chunk_id"] == "c8" and body["hits"][0]["stage1_rank"] == 8
    assert body["reranked"] is True and body["candidates"] == 10
    assert body["timings"]["rerank_ms"] is not None


def test_search_without_rerank_skips_stage2(api):
    client, calls = api
    body = client.post("/api/search", json={"query": "invoice", "limit": 3, "rerank": False}).json()
    assert calls == {"stage1_limit": [3], "reranker_loaded": 0}
    assert [h["stage1_rank"] for h in body["hits"]] == [None, None, None]
    assert body["reranked"] is False and body["timings"]["rerank_ms"] is None


def test_candidates_never_below_limit(api):
    client, calls = api
    client.post("/api/search", json={"query": "invoice", "limit": 8, "candidates": 2})
    assert calls["stage1_limit"] == [8]
