"""Health endpoint contract: 200 when Qdrant answers, 503 when it doesn't.

Qdrant is replaced with a fake so these tests need no running services.
"""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from docai.api.main import app


class FakeQdrant:
    def __init__(self, names: list[str] | None = None, fail: bool = False):
        self.names = names or []
        self.fail = fail

    async def get_collections(self):
        if self.fail:
            raise ConnectionError("connection refused")
        return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in self.names])


def _client_with(fake: FakeQdrant) -> TestClient:
    # No `with TestClient(...)`: that would run lifespan and build a real client.
    app.state.qdrant = fake
    return TestClient(app)


def test_health_ok():
    resp = _client_with(FakeQdrant(names=["docs_v1"])).get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "qdrant": "up",
        "collections": ["docs_v1"],
        "detail": None,
    }


def test_health_qdrant_down_returns_503():
    resp = _client_with(FakeQdrant(fail=True)).get("/api/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["qdrant"] == "down"
    assert body["detail"] == "ConnectionError"
