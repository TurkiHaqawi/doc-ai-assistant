"""Ingestion worker: moves documents through parse -> chunk -> index, one job at a time.

Run:  docai-worker   (Compose runs it under `watchfiles` for auto-restart on code edits)

Process model
-------------
    worker loop (parent, light)  --spawns-->  stage job (child: Docling, tokenizer, or e5)

Every stage of every document runs in a FRESH CHILD PROCESS. Native ML code (torch, OCR) can die
in ways no try/except can catch - most commonly the kernel's OOM killer (SIGKILL).
Isolation means such a crash only kills the child: the parent records *why* the
document failed and moves on to the next one, instead of the whole queue silently
stopping. Bonus: all memory is returned to the OS after each document.
Cost: models are re-loaded per document (~5-10 s) - acceptable next to minute-long parses.
"""

import logging
import multiprocessing as mp
import signal
import time
from datetime import timedelta

from docai.config import get_settings
from docai.documents.models import WAITING, DocStatus, DocumentMeta, ParseProgress, utcnow
from docai.documents.store import DocumentStore

logger = logging.getLogger("docai.worker")

# Don't rewrite meta.json more often than this while reporting page progress.
_PROGRESS_MIN_INTERVAL = timedelta(seconds=1)

# A document that crashed the parser this many times is a "poison pill": stop retrying.
MAX_ATTEMPTS = 3


def _setup_logging() -> None:
    logging.basicConfig(
        level=get_settings().log_level,
        format="%(asctime)s %(levelname)s %(processName)s %(name)s: %(message)s",
    )


_OOM_HINT = {
    DocStatus.PARSING: "Try OCR 'off', lower DOCAI_PARSE_BATCH_SIZE / DOCAI_OCR_SCALE, ",
    DocStatus.INDEXING: "Try a lower DOCAI_EMBEDDING_BATCH_SIZE, ",
}


def describe_exit(exitcode: int | None, stage: DocStatus = DocStatus.PARSING) -> str:
    name = stage.value.capitalize()
    if exitcode == -signal.SIGKILL:
        return (
            f"{name} process was killed by the OS (SIGKILL) - almost always out of memory. "
            f"{_OOM_HINT.get(stage, '')}or give Docker more RAM."
        )
    if exitcode is not None and exitcode < 0:
        return f"{name} process died from signal {signal.Signals(-exitcode).name}"
    return f"{name} process exited unexpectedly with code {exitcode}"


# Running status -> the status to fall back to if that stage is interrupted.
_RETRY_STATUS = {running: waiting for waiting, running in WAITING.items()}


def recover_interrupted(store: DocumentStore) -> None:
    """A document left in PARSING/CHUNKING means the worker itself died mid-job (e.g. the
    container was killed). Re-queue that stage - unless it keeps happening (poison pill)."""
    for meta in store.list():
        if meta.status not in _RETRY_STATUS:
            continue
        meta.progress = None
        if meta.attempts >= MAX_ATTEMPTS:
            logger.error("Giving up on %s after %d attempts", meta.doc_id, meta.attempts)
            stage = meta.status.value.capitalize()
            meta.error = f"{stage} was interrupted {meta.attempts} times; giving up."
            meta.status = DocStatus.FAILED
        else:
            logger.warning("Re-queueing interrupted document %s (%s)", meta.doc_id, meta.filename)
            meta.status = _RETRY_STATUS[meta.status]
        store.save(meta)


# ----------------------------------------------------------------------------- child
def run_parse_job(doc_id: str) -> None:
    """Entry point of the CHILD process: parse one document and record the outcome.

    Ordinary failures (bad file, Docling error) are handled here and the child exits
    normally. Only a hard death (OOM kill, segfault) is left for the parent to report.
    """
    _setup_logging()
    # Imported in the child only: Docling + torch are heavy, the parent never needs them.
    from docai.parsing.pipeline import parse_file, write_outputs

    store = DocumentStore(get_settings().data_dir)
    meta = store.get(doc_id)
    if meta is None:
        logger.warning("Document %s disappeared before parsing", doc_id)
        return

    last_write = utcnow()

    def on_progress(done: int, total: int) -> None:
        nonlocal last_write
        meta.progress = ParseProgress(completed_pages=done, total_pages=total)
        if utcnow() - last_write >= _PROGRESS_MIN_INTERVAL or done == total:
            store.save(meta)
            last_write = utcnow()
        logger.info("  %s: page %d/%d", doc_id, done, total)

    try:
        store.clear_outputs(doc_id)  # a re-parse must not leave stale page images behind
        out = parse_file(store.source_path(meta), doc_id, meta.ocr_mode, on_progress)
        write_outputs(
            out,
            docling_path=store.docling_path(doc_id),
            elements_path=store.elements_path(doc_id),
            markdown_path=store.markdown_path(doc_id),
            pages_dir=store.pages_dir(doc_id),
        )
    except Exception as exc:
        logger.exception("Failed to parse %s", doc_id)
        meta.status = DocStatus.FAILED
        meta.error = f"{type(exc).__name__}: {exc}"[:1000]
        store.save(meta)
        return

    elements = out.parsed.elements
    meta.status = DocStatus.PARSED  # next: the chunking stage picks it up
    meta.attempts = 0  # attempts are counted per stage
    meta.parse_seconds = round(out.seconds, 2)
    meta.num_pages = len(out.parsed.pages) or None
    meta.num_elements = len(elements)
    meta.num_tables = sum(1 for e in elements if e.table is not None)
    meta.num_text_repairs = len(out.repairs)
    meta.error = "; ".join(out.warnings)[:1000] or None  # partial-success warnings
    store.save(meta)
    logger.info(
        "Parsed %s in %.1fs: %s pages, %s elements, %s tables",
        doc_id,
        out.seconds,
        meta.num_pages,
        meta.num_elements,
        meta.num_tables,
    )


def run_chunk_job(doc_id: str) -> None:
    """CHILD process: chunk an already-parsed document (ours + the Docling baseline)."""
    _setup_logging()
    from docai.chunking.baseline import baseline_chunks
    from docai.chunking.chunker import chunk_document
    from docai.chunking.models import ChunkingConfig
    from docai.chunking.tokens import HFTokenCounter
    from docai.documents.models import ParsedDocument
    from docai.documents.store import atomic_write_text

    settings = get_settings()
    store = DocumentStore(settings.data_dir)
    meta = store.get(doc_id)
    if meta is None:
        return
    try:
        parsed = ParsedDocument.model_validate_json(store.elements_path(doc_id).read_text("utf-8"))
        counter = HFTokenCounter(settings.embedding_model, settings.embedding_passage_prefix)
        cfg = ChunkingConfig(
            max_tokens=settings.chunk_max_tokens, include_figures=settings.chunk_include_figures
        )
        model_info = dict(
            model=settings.embedding_model, model_max_tokens=settings.embedding_max_tokens
        )
        started = time.perf_counter()
        chunks = chunk_document(parsed, meta.filename, cfg, counter, **model_info)
        atomic_write_text(store.chunks_path(doc_id), chunks.model_dump_json())
        logger.info("Chunked %s in %.2fs: %s", doc_id, time.perf_counter() - started, chunks.stats)
    except Exception as exc:
        logger.exception("Failed to chunk %s", doc_id)
        meta.status = DocStatus.FAILED
        meta.error = f"Chunking: {type(exc).__name__}: {exc}"[:1000]
        store.save(meta)
        return

    # The baseline is only for comparison: its failure must not fail the document.
    try:
        base = baseline_chunks(
            store.docling_path(doc_id), doc_id, meta.filename, cfg, counter, **model_info
        )
        atomic_write_text(store.chunks_baseline_path(doc_id), base.model_dump_json())
    except Exception:
        logger.exception("Baseline chunker failed for %s (ignored)", doc_id)

    meta.status = DocStatus.CHUNKED
    meta.attempts = 0
    meta.num_chunks = chunks.stats.count
    meta.chunker = chunks.chunker
    meta.error = None
    store.save(meta)


def run_index_job(doc_id: str) -> None:
    """CHILD process: embed + BM25-encode the chunks and write them into Qdrant."""
    _setup_logging()
    from docai.chunking.models import ChunkSet
    from docai.indexing.embedder import get_embedder
    from docai.indexing.indexer import index_chunk_set
    from docai.indexing.sparse import BM25
    from docai.qdrant import make_sync_client

    settings = get_settings()
    store = DocumentStore(settings.data_dir)
    meta = store.get(doc_id)
    if meta is None:
        return
    try:
        chunk_set = ChunkSet.model_validate_json(store.chunks_path(doc_id).read_text("utf-8"))
        bm25 = BM25(k1=settings.bm25_k1, b=settings.bm25_b, avg_len=settings.bm25_avg_len)
        # Upserting a few hundred 768-d points can exceed the 5 s API-side timeout.
        client = make_sync_client(settings, timeout=60)
        result = index_chunk_set(client, settings, chunk_set, meta.filename, get_embedder(), bm25)
    except Exception as exc:
        logger.exception("Failed to index %s", doc_id)
        meta.status = DocStatus.FAILED
        meta.error = f"Indexing: {type(exc).__name__}: {exc}"[:1000]
        store.save(meta)
        return

    meta.status = DocStatus.INDEXED
    meta.attempts = 0
    meta.num_points = result.points
    meta.index_run = result.run_id
    meta.index_seconds = round(result.seconds, 2)
    # Not a failure (the pipeline did its job), but a document nobody can ever find
    # deserves a visible warning rather than a green "indexed".
    meta.error = (
        None
        if result.points
        else "Nothing to index: no text was extracted. If this is a scan or an image-only "
        "PDF, re-parse with OCR 'force'."
    )
    store.save(meta)
    logger.info(
        "Indexed %s in %.1fs: %d points, %d stale removed",
        doc_id, result.seconds, result.points, result.removed_stale,
    )  # fmt: skip


# ----------------------------------------------------------------------------- parent
# Running status -> child entry point (looked up by name, see process()).
_JOBS = {
    DocStatus.PARSING: "run_parse_job",
    DocStatus.CHUNKING: "run_chunk_job",
    DocStatus.INDEXING: "run_index_job",
}


def process(store: DocumentStore, meta: DocumentMeta) -> None:
    doc_id = meta.doc_id
    waiting = meta.status
    running = WAITING[waiting]
    target_name = _JOBS[running]
    logger.info(
        "%s %s (%s, ocr=%s, attempt %d)",
        running.value.capitalize(), doc_id, meta.filename, meta.ocr_mode, meta.attempts + 1,
    )  # fmt: skip
    # The parent marks the running status (and counts the attempt) BEFORE spawning, so
    # even a child that dies instantly leaves an accurate record behind.
    meta.status = running
    meta.attempts += 1
    meta.error = None
    if running == DocStatus.PARSING:
        meta.parse_started_at = utcnow()
        meta.progress = ParseProgress()
    store.save(meta)
    # Looked up at call time (not import time) so tests can swap in fake children.
    target = globals()[target_name]

    # "spawn" = a clean interpreter, not a fork of this one (fork + torch threads is unsafe).
    child = mp.get_context("spawn").Process(
        target=target, args=(doc_id,), name=f"{running.value}-{doc_id[:8]}"
    )
    child.start()
    try:
        child.join()
    except KeyboardInterrupt:
        # Deliberate stop (code reload / docker stop), not a crash: abort the child and
        # put the document back in the queue without counting it as a failed attempt.
        child.terminate()
        child.join(timeout=10)
        if (latest := store.get(doc_id)) and latest.status == running:
            latest.status = waiting
            latest.attempts = max(0, latest.attempts - 1)
            latest.progress = None
            store.save(latest)
        raise

    if child.exitcode != 0:
        latest = store.get(doc_id)
        if latest is not None and latest.status == running:
            logger.error("%s of %s crashed: exit code %s", running.value, doc_id, child.exitcode)
            latest.status = DocStatus.FAILED
            latest.error = describe_exit(child.exitcode, running)
            latest.progress = None
            store.save(latest)


def main() -> None:
    _setup_logging()
    settings = get_settings()
    store = DocumentStore(settings.data_dir)
    recover_interrupted(store)
    logger.info(
        "Worker ready; polling %s every %.1fs", store.processed_root, settings.worker_poll_s
    )

    try:
        while True:
            meta = store.next_queued()
            if meta is None:
                time.sleep(settings.worker_poll_s)
                continue
            process(store, meta)
    except KeyboardInterrupt:  # watchfiles reload / docker stop
        logger.info("Worker stopping")


if __name__ == "__main__":
    main()
