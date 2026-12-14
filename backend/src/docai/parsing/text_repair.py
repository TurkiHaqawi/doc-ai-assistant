"""Repair Arabic words that Docling's PDF text extraction splits apart.

Symptom: 'ق را ءة بداية الفترة' instead of 'قراءة بداية الفترة'. docling-parse places
spaces from glyph GEOMETRY, and Arabic glyphs (contextual shaping, ligatures) have
gaps that look like word breaks. The characters are right; only spaces are wrong.

Fix: a SECOND-OPINION extractor. pdfium reads the PDF's text layer differently and
keeps these words whole. For each Arabic text element we read pdfium's text inside the
element's bounding box and use its words as a local vocabulary: adjacent Docling
fragments are joined when the joined string is a word pdfium saw in the same region.

Safety by construction:
  * only spaces are ever removed - no character is changed, added or reordered;
  * a join must involve at least one fragment-sized piece (<= MAX_FRAGMENT letters),
    so two real words (e.g. 'المركز الرئيسي') are never glued even if pdfium lacks
    the space between them;
  * OCR'd text has no matching text layer, so it finds no vocabulary and is untouched.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from docling_core.types.doc import ContentLayer, DoclingDocument, TextItem

logger = logging.getLogger(__name__)

_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LETTER = re.compile(r"\w", re.UNICODE)
_WS = re.compile(r"\s+")
MAX_FRAGMENT = 3  # letters
MAX_SPAN = 5  # fragments joined at most


@dataclass
class Repair:
    ref: str
    before: str
    after: str


def _letters(token: str) -> int:
    return len(_LETTER.findall(token))


def merge_split_words(text: str, reference: str) -> str:
    """Join adjacent fragments of `text` into words that occur in `reference`."""
    vocab = {w for w in reference.split() if _ARABIC.search(w)}
    if not vocab:
        return text
    tokens = text.split()
    out: list[str] = []
    merged = False
    i = 0
    while i < len(tokens):
        for j in range(min(len(tokens), i + MAX_SPAN), i + 1, -1):  # longest join first
            span = tokens[i:j]
            joined = "".join(span)
            if joined in vocab and min(_letters(t) for t in span) <= MAX_FRAGMENT:
                out.append(joined)
                merged = True
                i = j
                break
        else:
            out.append(tokens[i])
            i += 1
    # Untouched text is returned byte-identical (no incidental whitespace changes).
    return " ".join(out) if merged else text


def repair_text_layer(doc: DoclingDocument, source: Path) -> list[Repair]:
    """Repair split Arabic words in-place on `doc`; returns what was changed."""
    if source.suffix.lower() != ".pdf":
        return []
    import pypdfium2 as pdfium  # ships with Docling

    repairs: list[Repair] = []
    pdf = pdfium.PdfDocument(source)
    textpages: dict[int, object] = {}
    try:
        for item, _ in doc.iterate_items(
            included_content_layers=set(ContentLayer), traverse_pictures=True
        ):
            if not isinstance(item, TextItem) or not item.prov or not _ARABIC.search(item.text):
                continue
            fixed = item.text
            for prov in item.prov:
                page_no = prov.page_no
                if not 1 <= page_no <= len(pdf):
                    continue
                page = pdf[page_no - 1]
                if page_no not in textpages:
                    textpages[page_no] = page.get_textpage()
                bb = prov.bbox.to_bottom_left_origin(page_height=page.get_size()[1])
                reference = textpages[page_no].get_text_bounded(
                    left=bb.l - 1, bottom=bb.b - 1, right=bb.r + 1, top=bb.t + 1
                )
                fixed = merge_split_words(fixed, reference)
            if fixed != item.text:
                # Invariant: identical characters, fewer spaces. Never violated by
                # construction - asserted anyway because silent text corruption is
                # the worst possible bug in a RAG system.
                assert _WS.sub("", fixed) == _WS.sub("", item.text)
                repairs.append(Repair(ref=item.self_ref, before=item.text, after=fixed))
                item.text = fixed  # item.orig keeps the raw extraction
    finally:
        for tp in textpages.values():
            tp.close()
        pdf.close()
    if repairs:
        logger.info("Repaired %d split-word text elements", len(repairs))
    return repairs
