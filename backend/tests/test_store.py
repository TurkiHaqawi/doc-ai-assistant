import time

import pytest

from docai.documents.models import DocStatus
from docai.documents.store import DocumentStore, compute_doc_id


@pytest.fixture
def store(tmp_path) -> DocumentStore:
    return DocumentStore(tmp_path)


def test_doc_id_is_content_hash():
    a, sha = compute_doc_id(b"hello")
    assert a == sha[:16] and len(a) == 16
    assert compute_doc_id(b"hello")[0] == a
    assert compute_doc_id(b"hello!")[0] != a


def test_create_is_idempotent(store):
    m1, created1 = store.create_or_get(b"%PDF-1.7 data", "a.pdf", ".pdf", "auto")
    m2, created2 = store.create_or_get(b"%PDF-1.7 data", "renamed.pdf", ".pdf", "off")
    assert created1 and not created2
    assert m1.doc_id == m2.doc_id
    assert m2.filename == "a.pdf"  # the first upload wins; no duplicate record
    assert store.source_path(m1).read_bytes() == b"%PDF-1.7 data"
    assert len(store.list()) == 1


def test_queue_is_fifo_and_requeue_goes_to_back(store):
    a, _ = store.create_or_get(b"a", "a.pdf", ".pdf", "auto")
    time.sleep(0.01)
    b, _ = store.create_or_get(b"b", "b.pdf", ".pdf", "auto")
    assert store.next_queued().doc_id == a.doc_id

    a.status = DocStatus.PARSED
    store.save(a)
    assert store.next_queued().doc_id == b.doc_id

    time.sleep(0.01)
    store.requeue(a, "force")
    assert store.next_queued().doc_id == b.doc_id  # b waited longer
    assert store.get(a.doc_id).ocr_mode == "force"


@pytest.mark.parametrize("bad", ["../../etc/passwd", "ABCDEF0123456789", "123", ""])
def test_rejects_unsafe_doc_ids(store, bad):
    with pytest.raises(ValueError):
        store.processed_dir(bad)


def test_save_leaves_no_temp_files(store):
    m, _ = store.create_or_get(b"x", "x.pdf", ".pdf", "auto")
    for _ in range(3):
        store.save(m)
    leftovers = [p.name for p in store.processed_dir(m.doc_id).iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
