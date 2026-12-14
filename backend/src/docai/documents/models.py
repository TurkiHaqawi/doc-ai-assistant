"""Data contracts shared by the API, the worker and the frontend."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

# auto  = use the PDF text layer; OCR only bitmaps, scanned pages, and pages whose
#         text layer is detected as broken. Best for digital PDFs (exact numbers).
# force = full-page OCR everywhere, ignoring the text layer. For broken/scanned files.
# off   = no OCR at all. Fastest; text inside images is lost.
OcrMode = Literal["auto", "force", "off"]


def utcnow() -> datetime:
    return datetime.now(UTC)


class DocStatus(StrEnum):
    """Pipeline stages. Each stage persists its output, so a later stage can be re-run
    without repeating earlier ones (re-chunking never requires re-parsing).

        queued -> parsing -> parsed -> chunking -> chunked -> indexing -> indexed
                     \________________\___________________\___________-> failed

    queued / parsed / chunked are WAITING states (the worker's queue); the -ing states
    are RUNNING; indexed is done.
    """

    QUEUED = "queued"  # waiting to be parsed
    PARSING = "parsing"
    PARSED = "parsed"  # elements available; waiting to be chunked
    CHUNKING = "chunking"
    CHUNKED = "chunked"  # chunks available; waiting to be indexed
    INDEXING = "indexing"
    INDEXED = "indexed"  # searchable
    FAILED = "failed"


# Statuses in which parse output (elements, page images, markdown) exists on disk.
HAS_ELEMENTS = frozenset(
    {DocStatus.PARSED, DocStatus.CHUNKING, DocStatus.CHUNKED, DocStatus.INDEXING, DocStatus.INDEXED}
)
# Statuses in which chunks.json exists on disk.
HAS_CHUNKS = frozenset({DocStatus.CHUNKED, DocStatus.INDEXING, DocStatus.INDEXED})
# Waiting status -> running status. The keys are the worker's queue.
WAITING = {
    DocStatus.QUEUED: DocStatus.PARSING,
    DocStatus.PARSED: DocStatus.CHUNKING,
    DocStatus.CHUNKED: DocStatus.INDEXING,
}
RUNNING = frozenset(WAITING.values())
# Statuses in which the worker still has work to do.
IN_PROGRESS = frozenset(WAITING) | RUNNING


class ParseProgress(BaseModel):
    completed_pages: int = 0
    total_pages: int | None = None


class DocumentMeta(BaseModel):
    """Lifecycle record of one uploaded document (persisted as meta.json)."""

    doc_id: str  # first 16 hex chars of sha256: stable, content-derived identity
    sha256: str
    filename: str  # original name, display only - never used as a filesystem path
    ext: str  # normalized, e.g. ".pdf"
    size_bytes: int
    ocr_mode: OcrMode = "auto"

    status: DocStatus = DocStatus.QUEUED
    error: str | None = None
    attempts: int = 0
    progress: ParseProgress | None = None

    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    parse_started_at: datetime | None = None
    parse_seconds: float | None = None

    num_pages: int | None = None
    num_elements: int | None = None
    num_tables: int | None = None
    num_text_repairs: int | None = None
    num_chunks: int | None = None
    chunker: str | None = None  # e.g. "structure-v1": chunk format version
    num_points: int | None = None  # Qdrant points currently holding this document
    index_run: str | None = None  # id of the indexing run those points belong to
    index_seconds: float | None = None

    # May this document's chunks be sent to a cloud LLM? Off by default. NOT stored
    # in meta.json (the worker rewrites that file): the store overlays it from a
    # separate consent file that only the API writes. See DocumentStore.
    allow_cloud: bool = False


class BBox(BaseModel):
    """Bounding box as FRACTIONS of the page (0..1), origin at the TOP-LEFT.

    PDFs measure from the bottom-left in points; browsers draw from the top-left
    in pixels. Normalizing once here means the UI can overlay boxes on a page
    image of any resolution with plain CSS percentages.
    """

    l: float  # noqa: E741 - conventional bbox naming
    t: float
    r: float
    b: float


class Element(BaseModel):
    """One layout element (heading, paragraph, table, picture, ...) with provenance."""

    ref: str  # Docling's stable pointer, e.g. "#/texts/12"
    label: str  # Docling label: section_header, text, table, picture, page_header, ...
    layer: str  # "body" or "furniture" (page headers/footers - excluded from RAG later)
    depth: int  # nesting depth in the document tree
    heading_level: int | None = None
    text: str = ""
    page: int | None = None  # 1-based; None for formats without pages (e.g. DOCX)
    bbox: BBox | None = None
    inside_picture: bool = False  # e.g. OCR'd text found inside an image
    table: list[list[str]] | None = None  # row-major cell grid for tables
    caption: str | None = None
    # Raw extraction before a text repair (e.g. split Arabic words re-joined); None if
    # the text is untouched. Kept so every repair can be audited in the inspector.
    repaired_from: str | None = None


class PageInfo(BaseModel):
    page: int
    width: float  # PDF points
    height: float
    has_image: bool


class ParsedDocument(BaseModel):
    """Simplified, UI-friendly view of a DoclingDocument (persisted as elements.json)."""

    doc_id: str
    pages: list[PageInfo]
    elements: list[Element]
