"""Worker crash isolation: a child that dies hard must not take the worker down.

The fake child functions live at module level so the "spawn" start method can
import them by name in the child process.
"""

import os
import signal

import pytest

from docai.config import get_settings
from docai.documents.models import DocStatus
from docai.documents.store import DocumentStore
from docai.worker import main as worker


def _child_killed_by_oom(doc_id: str) -> None:
    os.kill(os.getpid(), signal.SIGKILL)  # what the kernel OOM killer does


def _child_succeeds(doc_id: str) -> None:
    store = DocumentStore(get_settings().data_dir)  # env is inherited by the child
    meta = store.get(doc_id)
    meta.status = DocStatus.PARSED
    store.save(meta)


@pytest.fixture
def store(tmp_path, monkeypatch) -> DocumentStore:
    monkeypatch.setenv("DOCAI_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield DocumentStore(tmp_path)
    get_settings.cache_clear()


def _queued(store: DocumentStore):
    meta, _ = store.create_or_get(b"%PDF fake", "a.pdf", ".pdf", "auto")
    return meta


def test_oom_killed_child_marks_failed_and_worker_survives(store, monkeypatch):
    monkeypatch.setattr(worker, "run_parse_job", _child_killed_by_oom)
    meta = _queued(store)

    worker.process(store, meta)  # must return normally, not crash

    after = store.get(meta.doc_id)
    assert after.status == DocStatus.FAILED
    assert "out of memory" in after.error
    assert after.attempts == 1


def test_successful_child(store, monkeypatch):
    monkeypatch.setattr(worker, "run_parse_job", _child_succeeds)
    meta = _queued(store)
    worker.process(store, meta)
    assert store.get(meta.doc_id).status == DocStatus.PARSED


def test_recover_requeues_then_gives_up_on_poison_pill(store):
    meta = _queued(store)
    meta.status, meta.attempts = DocStatus.PARSING, 1
    store.save(meta)
    worker.recover_interrupted(store)
    assert store.get(meta.doc_id).status == DocStatus.QUEUED

    meta = store.get(meta.doc_id)
    meta.status, meta.attempts = DocStatus.PARSING, worker.MAX_ATTEMPTS
    store.save(meta)
    worker.recover_interrupted(store)
    after = store.get(meta.doc_id)
    assert after.status == DocStatus.FAILED
    assert "giving up" in after.error


def test_describe_exit():
    assert "out of memory" in worker.describe_exit(-signal.SIGKILL)
    assert "SIGSEGV" in worker.describe_exit(-signal.SIGSEGV)
    assert "code 1" in worker.describe_exit(1)


def _child_chunks(doc_id: str) -> None:
    store = DocumentStore(get_settings().data_dir)
    meta = store.get(doc_id)
    meta.status = DocStatus.CHUNKED
    store.save(meta)


def test_parsed_document_is_dispatched_to_chunking(store, monkeypatch):
    monkeypatch.setattr(worker, "run_chunk_job", _child_chunks)
    meta = _queued(store)
    meta.status = DocStatus.PARSED
    store.save(meta)
    assert store.next_queued().doc_id == meta.doc_id  # PARSED is a job too
    worker.process(store, store.get(meta.doc_id))
    assert store.get(meta.doc_id).status == DocStatus.CHUNKED


def test_interrupted_chunking_goes_back_to_parsed_not_queued(store):
    meta = _queued(store)
    meta.status, meta.attempts = DocStatus.CHUNKING, 1
    store.save(meta)
    worker.recover_interrupted(store)
    assert store.get(meta.doc_id).status == DocStatus.PARSED  # no re-parse needed


def _child_indexes(doc_id: str) -> None:
    store = DocumentStore(get_settings().data_dir)
    meta = store.get(doc_id)
    meta.status = DocStatus.INDEXED
    store.save(meta)


def test_chunked_document_is_dispatched_to_indexing(store, monkeypatch):
    monkeypatch.setattr(worker, "run_index_job", _child_indexes)
    meta = _queued(store)
    meta.status = DocStatus.CHUNKED
    store.save(meta)
    assert store.next_queued().doc_id == meta.doc_id  # CHUNKED now waits for indexing
    worker.process(store, store.get(meta.doc_id))
    assert store.get(meta.doc_id).status == DocStatus.INDEXED
    assert store.next_queued() is None  # INDEXED is the end of the line


def test_oom_during_indexing_names_the_stage(store, monkeypatch):
    monkeypatch.setattr(worker, "run_index_job", _child_killed_by_oom)
    meta = _queued(store)
    meta.status = DocStatus.CHUNKED
    store.save(meta)
    worker.process(store, store.get(meta.doc_id))
    failed = store.get(meta.doc_id)
    assert failed.status == DocStatus.FAILED
    assert failed.error.startswith("Indexing process was killed")
    assert "EMBEDDING_BATCH_SIZE" in failed.error


def test_interrupted_indexing_goes_back_to_chunked(store):
    meta = _queued(store)
    meta.status, meta.attempts = DocStatus.INDEXING, 1
    store.save(meta)
    worker.recover_interrupted(store)
    assert store.get(meta.doc_id).status == DocStatus.CHUNKED  # no re-chunk needed
