"""File-based document store and job queue.

Layout (under settings.data_dir):
    raw/{doc_id}/source{ext}          original upload, byte-for-byte
    processed/{doc_id}/meta.json      lifecycle record (status = the job queue)
    processed/{doc_id}/docling.json   full lossless DoclingDocument
    processed/{doc_id}/elements.json  simplified elements + provenance for the UI
    processed/{doc_id}/document.md    markdown export
    processed/{doc_id}/pages/{n}.png  rendered pages for the inspector
    processed/{doc_id}/chunks.json    structure-aware chunks (what gets indexed)
    processed/{doc_id}/chunks_baseline.json  Docling HybridChunker output, for comparison

Concurrency model: exactly ONE worker. The API creates documents and re-queues
finished ones; the worker owns the queued -> parsing -> parsed/failed transitions.
Every write is atomic (temp file + rename) so a reader never sees half a JSON file.
For multiple workers you'd need real locking: that's when Redis/Postgres earn their place.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from docai.documents.models import WAITING, DocStatus, DocumentMeta, OcrMode, utcnow

DOC_ID_PATTERN = r"^[0-9a-f]{16}$"
_DOC_ID_RE = re.compile(DOC_ID_PATTERN)


def compute_doc_id(content: bytes) -> tuple[str, str]:
    sha = hashlib.sha256(content).hexdigest()
    return sha[:16], sha


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)  # atomic on POSIX: readers see old or new, never partial
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


class DocumentStore:
    def __init__(self, data_dir: Path):
        self.raw_root = data_dir / "raw"
        self.processed_root = data_dir / "processed"

    # ---- paths ---------------------------------------------------------------
    def _check(self, doc_id: str) -> str:
        # Defense in depth against path traversal ("../../etc"): the API validates
        # too, but the store never builds a path from an unchecked id.
        if not _DOC_ID_RE.match(doc_id):
            raise ValueError(f"invalid doc_id: {doc_id!r}")
        return doc_id

    def raw_dir(self, doc_id: str) -> Path:
        return self.raw_root / self._check(doc_id)

    def processed_dir(self, doc_id: str) -> Path:
        return self.processed_root / self._check(doc_id)

    def source_path(self, meta: DocumentMeta) -> Path:
        return self.raw_dir(meta.doc_id) / f"source{meta.ext}"

    def consent_path(self, doc_id: str) -> Path:
        # Under raw/ (next to the original file): deleted with the document.
        return self.raw_dir(doc_id) / "consent.json"

    def meta_path(self, doc_id: str) -> Path:
        return self.processed_dir(doc_id) / "meta.json"

    def elements_path(self, doc_id: str) -> Path:
        return self.processed_dir(doc_id) / "elements.json"

    def markdown_path(self, doc_id: str) -> Path:
        return self.processed_dir(doc_id) / "document.md"

    def docling_path(self, doc_id: str) -> Path:
        return self.processed_dir(doc_id) / "docling.json"

    def pages_dir(self, doc_id: str) -> Path:
        return self.processed_dir(doc_id) / "pages"

    def chunks_path(self, doc_id: str) -> Path:
        return self.processed_dir(doc_id) / "chunks.json"

    def chunks_baseline_path(self, doc_id: str) -> Path:
        return self.processed_dir(doc_id) / "chunks_baseline.json"

    def page_image_path(self, doc_id: str, page: int) -> Path:
        return self.pages_dir(doc_id) / f"{page}.png"

    # ---- records -------------------------------------------------------------
    def get(self, doc_id: str) -> DocumentMeta | None:
        path = self.meta_path(doc_id)
        if not path.exists():
            return None
        meta = DocumentMeta.model_validate_json(path.read_text("utf-8"))
        meta.allow_cloud = self.cloud_allowed(doc_id)
        return meta

    def save(self, meta: DocumentMeta) -> DocumentMeta:
        meta.updated_at = utcnow()
        # allow_cloud is never written here: two writers (API + worker) sharing one
        # field in meta.json would let a worker save silently undo a consent change.
        atomic_write_text(
            self.meta_path(meta.doc_id), meta.model_dump_json(indent=2, exclude={"allow_cloud"})
        )
        return meta

    # ---- cloud consent (single writer: the API) --------------------------------
    def cloud_allowed(self, doc_id: str) -> bool:
        path = self.consent_path(doc_id)
        if not path.exists():
            return False  # fail closed: no file, no consent
        try:
            return json.loads(path.read_text("utf-8")).get("allow_cloud") is True
        except (OSError, ValueError):
            return False

    def set_cloud_allowed(self, doc_id: str, allowed: bool) -> None:
        atomic_write_text(
            self.consent_path(doc_id),
            json.dumps({"allow_cloud": allowed, "changed_at": utcnow().isoformat()}),
        )

    def cloud_allowed_ids(self) -> set[str]:
        return {m.doc_id for m in self.list() if m.allow_cloud}

    def list(self) -> list[DocumentMeta]:
        if not self.processed_root.exists():
            return []
        metas = []
        for d in self.processed_root.iterdir():
            if _DOC_ID_RE.match(d.name) and (meta := self.get(d.name)) is not None:
                metas.append(meta)
        return sorted(metas, key=lambda m: m.created_at, reverse=True)

    def create_or_get(
        self, content: bytes, filename: str, ext: str, ocr_mode: OcrMode
    ) -> tuple[DocumentMeta, bool]:
        """Idempotent ingest: identical bytes => same doc_id => no duplicate work."""
        doc_id, sha = compute_doc_id(content)
        if (existing := self.get(doc_id)) is not None:
            return existing, False
        meta = DocumentMeta(
            doc_id=doc_id,
            sha256=sha,
            filename=filename,
            ext=ext,
            size_bytes=len(content),
            ocr_mode=ocr_mode,
        )
        atomic_write_bytes(self.source_path(meta), content)
        # meta.json written LAST: the worker only sees a job once its source exists.
        return self.save(meta), True

    def requeue(self, meta: DocumentMeta, ocr_mode: OcrMode) -> DocumentMeta:
        meta.status = DocStatus.QUEUED
        meta.ocr_mode = ocr_mode
        meta.error = None
        meta.progress = None
        meta.attempts = 0  # a user-initiated retry starts fresh (poison-pill counter reset)
        return self.save(meta)

    def requeue_chunking(self, meta: DocumentMeta) -> DocumentMeta:
        """Re-run only the chunking stage on the existing parse output."""
        meta.status = DocStatus.PARSED
        meta.error = None
        meta.attempts = 0
        return self.save(meta)

    def requeue_indexing(self, meta: DocumentMeta) -> DocumentMeta:
        """Re-run only the indexing stage on the existing chunks."""
        meta.status = DocStatus.CHUNKED
        meta.error = None
        meta.attempts = 0
        return self.save(meta)

    def next_queued(self) -> DocumentMeta | None:
        """Next job for the worker: any document in a WAITING status.
        FIFO by last update, so a re-queued document goes to the back of the line."""
        ready = [m for m in self.list() if m.status in WAITING]
        return min(ready, key=lambda m: m.updated_at) if ready else None

    def clear_outputs(self, doc_id: str) -> None:
        """Remove derived artifacts (keeps meta.json and the raw source)."""
        for p in (
            self.elements_path(doc_id),
            self.markdown_path(doc_id),
            self.docling_path(doc_id),
            self.chunks_path(doc_id),
            self.chunks_baseline_path(doc_id),
        ):
            p.unlink(missing_ok=True)
        shutil.rmtree(self.pages_dir(doc_id), ignore_errors=True)

    def delete(self, doc_id: str) -> None:
        shutil.rmtree(self.processed_dir(doc_id), ignore_errors=True)
        shutil.rmtree(self.raw_dir(doc_id), ignore_errors=True)
