"""Upload/inspection API contract, against a temporary data dir (no worker, no Docling)."""

import pytest
from fastapi.testclient import TestClient

from docai.api.main import app
from docai.config import Settings, get_settings
from docai.documents.models import DocStatus
from docai.documents.store import DocumentStore

PDF = b"%PDF-1.7\nfake but non-empty"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, max_upload_mb=1)


@pytest.fixture
def client(settings):
    app.dependency_overrides[get_settings] = lambda: settings
    yield TestClient(app)  # no `with`: skip lifespan (no Qdrant needed)
    app.dependency_overrides.clear()


def _upload(client, content=PDF, name="فاتورة (1).pdf", ocr="auto"):
    return client.post(
        "/api/documents", files={"file": (name, content, "application/pdf")}, data={"ocr": ocr}
    )


def test_upload_accepts_and_queues(client):
    r = _upload(client)
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "queued"
    assert body["filename"] == "فاتورة (1).pdf"  # non-ASCII names preserved for display
    assert body["ext"] == ".pdf"
    assert client.get("/api/documents").json()[0]["doc_id"] == body["doc_id"]


def test_duplicate_upload_returns_existing(client):
    first = _upload(client).json()
    r = _upload(client, name="other-name.pdf")
    assert r.status_code == 200
    assert r.json()["doc_id"] == first["doc_id"]
    assert len(client.get("/api/documents").json()) == 1


def test_failed_document_is_retried_on_reupload(client, settings):
    meta = _upload(client).json()
    store = DocumentStore(settings.data_dir)
    m = store.get(meta["doc_id"])
    m.status, m.error = DocStatus.FAILED, "boom"
    store.save(m)
    r = _upload(client, ocr="force")
    assert r.status_code == 202
    assert r.json()["status"] == "queued" and r.json()["ocr_mode"] == "force"
    assert r.json()["error"] is None


def test_rejects_unsupported_type(client):
    r = _upload(client, name="notes.txt")
    assert r.status_code == 415


def test_rejects_oversized_file(client):
    r = _upload(client, content=b"x" * (1024 * 1024 + 1))
    assert r.status_code == 413


def test_rejects_path_traversal_filename(client):
    r = _upload(client, name="../../evil.pdf")
    assert r.status_code == 202
    assert r.json()["filename"] == "evil.pdf"


def test_invalid_doc_id_is_422(client):
    assert client.get("/api/documents/..%2F..%2Fetc").status_code in (404, 422)
    assert client.get("/api/documents/NOT-A-VALID-ID").status_code == 422


def test_elements_conflict_until_parsed(client):
    doc_id = _upload(client).json()["doc_id"]
    assert client.get(f"/api/documents/{doc_id}/elements").status_code == 409


def test_reparse_conflicts_while_queued(client):
    doc_id = _upload(client).json()["doc_id"]
    r = client.post(f"/api/documents/{doc_id}/reparse", json={"ocr": "force"})
    assert r.status_code == 409


def test_delete(client):
    doc_id = _upload(client).json()["doc_id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_original_file_download(client):
    doc_id = _upload(client).json()["doc_id"]
    r = client.get(f"/api/documents/{doc_id}/file")
    assert r.status_code == 200
    assert r.content == PDF
    assert "inline" in r.headers["content-disposition"]


def test_chunks_conflict_until_chunked(client):
    doc_id = _upload(client).json()["doc_id"]
    assert client.get(f"/api/documents/{doc_id}/chunks").status_code == 409
    assert client.post(f"/api/documents/{doc_id}/rechunk").status_code == 409
