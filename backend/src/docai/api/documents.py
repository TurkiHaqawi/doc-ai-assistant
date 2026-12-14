"""Document upload + inspection endpoints.

Note: handlers are plain `def`, not `async def`. They do blocking file I/O, and
FastAPI runs sync handlers in a threadpool - so a large upload or file read never
blocks the event loop that serves every other request.
"""

from pathlib import Path as FsPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from docai.chunking.models import ChunkingConfig, ChunkSet
from docai.config import Settings, get_settings
from docai.documents.models import (
    HAS_CHUNKS,
    HAS_ELEMENTS,
    IN_PROGRESS,
    RUNNING,
    DocStatus,
    DocumentMeta,
    OcrMode,
    ParsedDocument,
)
from docai.documents.store import DOC_ID_PATTERN, DocumentStore
from docai.qdrant import get_shared_sync_client

# Kept in sync with docai.parsing.converter.SUPPORTED_EXTENSIONS. Duplicated on
# purpose: importing the parsing module would pull Docling + torch into the API.
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

router = APIRouter(prefix="/api/documents", tags=["documents"])

DocId = Annotated[str, Path(pattern=DOC_ID_PATTERN, description="16-hex-char content hash")]


def get_store(settings: Annotated[Settings, Depends(get_settings)]) -> DocumentStore:
    return DocumentStore(settings.data_dir)


Store = Annotated[DocumentStore, Depends(get_store)]


def _get_or_404(store: DocumentStore, doc_id: str) -> DocumentMeta:
    meta = store.get(doc_id)
    if meta is None:
        raise HTTPException(404, f"Document {doc_id} not found")
    return meta


def _require_parsed(meta: DocumentMeta) -> None:
    if meta.status not in HAS_ELEMENTS:
        raise HTTPException(409, f"Document is {meta.status.value}, not parsed yet")


def _require_chunked(meta: DocumentMeta) -> None:
    if meta.status not in HAS_CHUNKS:
        raise HTTPException(409, f"Document is {meta.status.value}, not chunked yet")


def _require_idle(meta: DocumentMeta) -> None:
    if meta.status in IN_PROGRESS:
        raise HTTPException(409, f"Document is {meta.status.value}; wait until it finishes")


@router.post("", response_model=DocumentMeta, status_code=202)
def upload_document(
    response: Response,
    store: Store,
    settings: Annotated[Settings, Depends(get_settings)],
    file: Annotated[UploadFile, File(description="PDF, DOCX, PPTX or image")],
    ocr: Annotated[OcrMode, Form()] = "auto",
) -> DocumentMeta:
    filename = FsPath(file.filename or "").name  # strip any client-supplied directories
    ext = FsPath(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            415,
            f"Unsupported file type {ext or '(none)'}; "
            f"allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    limit = settings.max_upload_mb * 1024 * 1024
    content = file.file.read(limit + 1)  # read at most limit+1 bytes: never buffer a huge file
    if len(content) > limit:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
    if not content:
        raise HTTPException(400, "Empty file")

    meta, created = store.create_or_get(content, filename, ext, ocr)
    if created:
        return meta  # 202 Accepted: parsing happens asynchronously in the worker
    if meta.status == DocStatus.FAILED:
        return store.requeue(meta, ocr)  # re-uploading a failed doc = retry
    response.status_code = 200  # duplicate: same bytes already known, nothing to do
    return meta


@router.get("", response_model=list[DocumentMeta])
def list_documents(store: Store) -> list[DocumentMeta]:
    return store.list()


@router.get("/{doc_id}", response_model=DocumentMeta)
def get_document(doc_id: DocId, store: Store) -> DocumentMeta:
    return _get_or_404(store, doc_id)


class ReparseRequest(BaseModel):
    ocr: OcrMode = "auto"


@router.post("/{doc_id}/reparse", response_model=DocumentMeta, status_code=202)
def reparse_document(doc_id: DocId, body: ReparseRequest, store: Store) -> DocumentMeta:
    meta = _get_or_404(store, doc_id)
    _require_idle(meta)
    return store.requeue(meta, body.ocr)


@router.delete("/{doc_id}", status_code=204)
def delete_document(
    doc_id: DocId, store: Store, settings: Annotated[Settings, Depends(get_settings)]
) -> Response:
    from docai.indexing.collection import delete_document_points

    meta = _get_or_404(store, doc_id)
    if meta.status in RUNNING:
        raise HTTPException(409, f"Document is {meta.status.value}; try again when it finishes")
    # Vectors FIRST, files second. If Qdrant is unreachable we fail with nothing
    # deleted; the reverse order could leave searchable points whose source is gone.
    try:
        delete_document_points(get_shared_sync_client(), settings, doc_id)
    except Exception as exc:
        raise HTTPException(503, f"Could not remove the document from the index: {exc}") from exc
    store.delete(doc_id)
    return Response(status_code=204)


@router.get("/{doc_id}/elements")
def get_elements(doc_id: DocId, store: Store) -> FileResponse:
    _require_parsed(_get_or_404(store, doc_id))
    # Served straight from disk: it's already the JSON we want, no need to re-validate.
    return FileResponse(store.elements_path(doc_id), media_type="application/json")


@router.get("/{doc_id}/markdown", response_class=PlainTextResponse)
def get_markdown(doc_id: DocId, store: Store) -> str:
    _require_parsed(_get_or_404(store, doc_id))
    return store.markdown_path(doc_id).read_text("utf-8")


@router.get("/{doc_id}/pages/{page}.png")
def get_page_image(doc_id: DocId, page: Annotated[int, Path(ge=1)], store: Store) -> FileResponse:
    _get_or_404(store, doc_id)
    path = store.page_image_path(doc_id, page)
    if not path.exists():
        raise HTTPException(404, f"No image for page {page}")
    return FileResponse(path, media_type="image/png")


@router.get("/{doc_id}/file")
def get_original_file(doc_id: DocId, store: Store) -> FileResponse:
    meta = _get_or_404(store, doc_id)
    # "inline" so PDFs open in the browser; Starlette encodes non-ASCII (e.g. Arabic)
    # filenames per RFC 5987.
    return FileResponse(
        store.source_path(meta), filename=meta.filename, content_disposition_type="inline"
    )


# ---------------------------------------------------------------------------- chunks
@router.get("/{doc_id}/chunks")
def get_chunks(doc_id: DocId, store: Store) -> FileResponse:
    """The persisted chunks: exactly what will be indexed."""
    _require_chunked(_get_or_404(store, doc_id))
    return FileResponse(store.chunks_path(doc_id), media_type="application/json")


@router.get("/{doc_id}/chunks/baseline")
def get_baseline_chunks(doc_id: DocId, store: Store) -> FileResponse:
    """Docling HybridChunker output for the same document, for comparison."""
    _require_chunked(_get_or_404(store, doc_id))
    path = store.chunks_baseline_path(doc_id)
    if not path.exists():
        raise HTTPException(404, "No baseline chunks for this document")
    return FileResponse(path, media_type="application/json")


@router.post("/{doc_id}/chunks/preview", response_model=ChunkSet)
def preview_chunks(
    doc_id: DocId,
    cfg: ChunkingConfig,
    store: Store,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChunkSet:
    """Re-chunk on the fly with custom settings - NOT saved, nothing re-indexed.

    For experimenting only. The persisted chunks always use the global settings: one
    index must be built with one chunking config, or results become incomparable.
    """
    from docai.chunking.chunker import chunk_document  # pure Python, fast
    from docai.chunking.tokens import HFTokenCounter

    meta = _get_or_404(store, doc_id)
    _require_parsed(meta)
    parsed = ParsedDocument.model_validate_json(store.elements_path(doc_id).read_text("utf-8"))
    counter = HFTokenCounter(settings.embedding_model, settings.embedding_passage_prefix)
    return chunk_document(
        parsed,
        meta.filename,
        cfg,
        counter,
        model=settings.embedding_model,
        model_max_tokens=settings.embedding_max_tokens,
    )


@router.post("/{doc_id}/rechunk", response_model=DocumentMeta, status_code=202)
def rechunk_document(doc_id: DocId, store: Store) -> DocumentMeta:
    """Re-run only the chunking stage (e.g. after changing chunk settings or code)."""
    meta = _get_or_404(store, doc_id)
    _require_idle(meta)
    if not store.elements_path(doc_id).exists():
        raise HTTPException(409, "Document has no parse output; re-parse it instead")
    return store.requeue_chunking(meta)


@router.post("/{doc_id}/reindex", response_model=DocumentMeta, status_code=202)
def reindex_document(doc_id: DocId, store: Store) -> DocumentMeta:
    """Re-run only the indexing stage (e.g. after Qdrant was down, or a new collection)."""
    meta = _get_or_404(store, doc_id)
    _require_idle(meta)
    if not store.chunks_path(doc_id).exists():
        raise HTTPException(409, "Document has no chunks; re-chunk it instead")
    return store.requeue_indexing(meta)


class CloudConsent(BaseModel):
    allowed: bool


@router.put("/{doc_id}/cloud", response_model=DocumentMeta)
def set_cloud_consent(doc_id: DocId, body: CloudConsent, store: Store) -> DocumentMeta:
    """Allow (or forbid) sending this document's chunks to the cloud LLM.

    Takes effect on the next question: consent is read per request, never cached.
    """
    _get_or_404(store, doc_id)
    store.set_cloud_allowed(doc_id, body.allowed)
    return _get_or_404(store, doc_id)
