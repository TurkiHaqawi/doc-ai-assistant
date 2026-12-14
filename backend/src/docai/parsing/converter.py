"""Docling converter configuration.

Building a DocumentConverter loads several neural models (layout, TableFormer,
EasyOCR). That costs seconds and hundreds of MB, so converters are cached and
reused for every document with the same settings.
"""

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    HeadingHierarchyOptions,
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.datamodel.pipeline_options import (
    OcrMode as DoclingOcrMode,
)
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

from docai.config import Settings, get_settings
from docai.documents.models import OcrMode

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass(frozen=True)
class Scales:
    ocr: float
    page_image: float


def largest_page_side_pt(source: Path) -> float | None:
    """Longest page side in PDF points (1 pt = 1/72 inch), or None if not a PDF."""
    if source.suffix.lower() != ".pdf":
        return None
    import pypdfium2 as pdfium  # ships with Docling

    pdf = pdfium.PdfDocument(source)
    try:
        return max(max(page.get_size()) for page in pdf)
    finally:
        pdf.close()


def choose_scales(longest_side_pt: float | None, settings: Settings) -> Scales:
    """Use the configured scale factors, but never exceed the pixel budgets."""
    if not longest_side_pt:
        return Scales(ocr=settings.ocr_scale, page_image=settings.page_image_scale)
    return Scales(
        ocr=round(min(settings.ocr_scale, settings.ocr_max_side_px / longest_side_pt), 2),
        page_image=round(
            min(settings.page_image_scale, settings.page_image_max_side_px / longest_side_pt), 2
        ),
    )


def build_pipeline_options(
    ocr_mode: OcrMode, scales: Scales, settings: Settings
) -> PdfPipelineOptions:
    batch = settings.parse_batch_size
    opts = PdfPipelineOptions(
        do_ocr=ocr_mode != "off",
        do_table_structure=True,
        # Rendered page PNGs: the inspector overlays bounding boxes on them, and
        # milestone 6 uses them to show citations in context.
        generate_page_images=True,
        images_scale=scales.page_image,
        # Memory control: fewer pages in flight => lower peak RAM in the container.
        layout_batch_size=batch,
        ocr_batch_size=batch,
        table_batch_size=batch,
        document_timeout=settings.parse_timeout_s,
    )
    opts.table_structure_options.mode = TableFormerMode(settings.table_mode)
    opts.heading_hierarchy_options = HeadingHierarchyOptions(enabled=settings.heading_hierarchy)
    opts.ocr_options = EasyOcrOptions(
        lang=settings.ocr_langs,
        scale=scales.ocr,
        model_storage_directory=str(settings.models_dir / "easyocr"),
        mode=DoclingOcrMode.FULL_PAGE if ocr_mode == "force" else DoclingOcrMode.DEFAULT,
        # Per page: if the PDF text layer is garbage (unmapped font glyphs - common in
        # Arabic PDFs), read that page with OCR instead. Other pages keep exact text.
        replace_broken_text_layer=True,
    )
    return opts


@lru_cache(maxsize=4)
def get_converter(ocr_mode: OcrMode, scales: Scales) -> DocumentConverter:
    opts = build_pipeline_options(ocr_mode, scales, get_settings())
    logger.info("Building converter: ocr=%s ocr_scale=%s page_image_scale=%s",
                ocr_mode, scales.ocr, scales.page_image)  # fmt: skip
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.IMAGE, InputFormat.DOCX, InputFormat.PPTX],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=opts),
            # Images go through the same layout + OCR pipeline as scanned PDFs.
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts),
        },
    )


def converter_for(source: Path, ocr_mode: OcrMode) -> DocumentConverter:
    scales = choose_scales(largest_page_side_pt(source), get_settings())
    return get_converter(ocr_mode, scales)
