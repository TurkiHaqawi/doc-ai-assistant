"""Parse one file and write all artifacts. Used by the worker and the CLI."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus
from docling.datamodel.progress import PageCompletedProgress
from docling_core.types.doc import DoclingDocument, ImageRefMode

from docai.documents.models import OcrMode, ParsedDocument
from docai.documents.store import atomic_write_text
from docai.parsing.converter import converter_for
from docai.parsing.elements import to_parsed_document
from docai.parsing.text_repair import Repair, repair_text_layer

logger = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]  # (completed_pages, total_pages)


@dataclass
class ParseOutput:
    document: DoclingDocument
    parsed: ParsedDocument
    seconds: float
    warnings: list[str]
    repairs: list[Repair]


class ParseError(RuntimeError):
    pass


def parse_file(
    source: Path, doc_id: str, ocr_mode: OcrMode, on_progress: ProgressFn | None = None
) -> ParseOutput:
    def _progress(event) -> None:
        if on_progress and isinstance(event, PageCompletedProgress):
            on_progress(event.completed_pages, event.total_pages)

    started = time.perf_counter()
    result = converter_for(source, ocr_mode).convert(
        source, raises_on_error=False, progress_callback=_progress
    )
    seconds = time.perf_counter() - started

    warnings = [f"{e.component_type}: {e.error_message}" for e in result.errors]
    # PARTIAL_SUCCESS (some pages failed) still yields a usable document: keep it,
    # but surface the warnings rather than silently dropping pages.
    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        raise ParseError(f"Docling status {result.status.value}: {'; '.join(warnings) or 'n/a'}")

    doc = result.document
    # Second-opinion pass over the PDF text layer (see text_repair). Applied to the
    # DoclingDocument itself, so every consumer - elements, markdown, BOTH chunkers -
    # sees the repaired text, and the baseline comparison stays fair.
    repairs = repair_text_layer(doc, source)
    return ParseOutput(
        document=doc,
        parsed=to_parsed_document(doc_id, doc, {r.ref: r.before for r in repairs}),
        seconds=seconds,
        warnings=warnings,
        repairs=repairs,
    )


def write_outputs(
    out: ParseOutput,
    *,
    docling_path: Path,
    elements_path: Path,
    markdown_path: Path,
    pages_dir: Path,
) -> None:
    doc = out.document
    pages_dir.mkdir(parents=True, exist_ok=True)
    for no, page in doc.pages.items():
        if page.image is not None and page.image.pil_image is not None:
            page.image.pil_image.save(pages_dir / f"{no}.png", optimize=True)

    # Lossless source of truth for later milestones (chunking reads THIS, not the
    # simplified elements). Page images are stored as PNG files above, not base64 here.
    tmp = docling_path.with_suffix(".json.tmp")
    doc.save_as_json(tmp, image_mode=ImageRefMode.PLACEHOLDER, ensure_ascii=False)
    tmp.replace(docling_path)

    atomic_write_text(markdown_path, doc.export_to_markdown(image_placeholder=""))
    atomic_write_text(
        elements_path,
        json.dumps(out.parsed.model_dump(mode="json"), ensure_ascii=False),
    )
