"""Layout analysis on parsed elements: turn a flat element list into semantic UNITS.

A unit is the smallest thing we refuse to split: a heading, a paragraph, a list item,
a key-value pair, a table, or a figure with its OCR'd text.
"""

from dataclasses import dataclass, field
from typing import Literal

from docai.chunking.models import SourceRegion
from docai.chunking.text import clean_cell, is_junk_ocr, is_rtl
from docai.documents.models import Element, PageInfo

UnitKind = Literal["heading", "text", "list", "table", "figure"]

HEADING_LABELS = {"title", "section_header"}
TEXT_LABELS = {"text", "paragraph", "caption", "footnote", "code", "formula", "reference"}


@dataclass
class Unit:
    kind: UnitKind
    text: str = ""
    regions: list[SourceRegion] = field(default_factory=list)
    level: int | None = None  # headings only
    table: list[list[str]] | None = None  # tables only (logical column order)
    table_titles: list[str] = field(default_factory=list)


def _region(el: Element) -> SourceRegion:
    return SourceRegion(ref=el.ref, page=el.page, bbox=el.bbox)


# ---------------------------------------------------------------- heading levels
def heading_levels(
    elements: list[Element], pages: list[PageInfo], tolerance: float = 0.15, max_levels: int = 3
) -> dict[str, int]:
    """ref -> level (0 = document title, 1 = top section, 2 = subsection...).

    Trust Docling's levels when they carry information (more than one distinct level).
    If they are all the same - Docling's default - fall back to FONT SIZE, estimated
    from the heading's bounding-box height: on slides and forms, bigger = higher level.
    """
    heads = [e for e in elements if e.label in HEADING_LABELS]
    levels = {e.ref: 0 if e.label == "title" else (e.heading_level or 1) for e in heads}
    section_levels = {levels[e.ref] for e in heads if e.label == "section_header"}
    if len(section_levels) > 1:
        return levels  # Docling (bookmarks / numbering / styles) already did the work

    page_h = {p.page: p.height for p in pages}
    sizes = {
        e.ref: (e.bbox.b - e.bbox.t) * page_h[e.page]
        for e in heads
        if e.label == "section_header" and e.bbox and e.page in page_h
    }
    if len(set(round(s) for s in sizes.values())) < 2:
        return levels  # no size signal either (e.g. DOCX): keep as is

    # Bucket sizes from largest to smallest; a new bucket starts when a size is more
    # than `tolerance` smaller than the bucket's largest member.
    buckets: list[float] = []
    for s in sorted(set(sizes.values()), reverse=True):
        if not buckets or s < buckets[-1] * (1 - tolerance):
            buckets.append(s)

    def bucket_of(s: float) -> int:
        idx = 0
        for i, top in enumerate(buckets):
            if s <= top * (1 + 1e-9):
                idx = i
        return idx

    for ref, s in sizes.items():
        levels[ref] = min(bucket_of(s) + 1, max_levels)
    return levels


# ---------------------------------------------------------------- key-value pairing
def _is_key(el: Element) -> bool:
    t = el.text.strip()
    return (
        el.label in TEXT_LABELS
        and not el.inside_picture
        and 1 < len(t) <= 60
        and t.endswith((":", "："))
        and el.bbox is not None
    )


def _vertical_overlap(a: Element, b: Element) -> float:
    top, bottom = max(a.bbox.t, b.bbox.t), min(a.bbox.b, b.bbox.b)
    smaller = min(a.bbox.b - a.bbox.t, b.bbox.b - b.bbox.t) or 1e-9
    return max(0.0, bottom - top) / smaller


def pair_key_values(elements: list[Element], max_gap: float = 0.45) -> dict[str, str]:
    """key ref -> value ref, for labels like 'Invoice Date:' whose value is a SEPARATE
    element on the same line. The value sits on the reading side of the key: to the
    right for LTR text, to the LEFT for RTL (Arabic) text. Matching is geometric
    because reading order often puts the value BEFORE its key in RTL layouts.
    """
    candidates = [
        e
        for e in elements
        if e.label in TEXT_LABELS
        and not e.inside_picture
        and e.bbox is not None
        and e.text.strip()
        and len(e.text) <= 80
        and not _is_key(e)
    ]
    pairs: dict[str, str] = {}
    used: set[str] = set()
    for key in (e for e in elements if _is_key(e)):
        rtl = is_rtl(key.text)
        best, best_gap = None, max_gap
        for c in candidates:
            if c.page != key.page or c.ref in used or _vertical_overlap(key, c) < 0.5:
                continue
            gap = key.bbox.l - c.bbox.r if rtl else c.bbox.l - key.bbox.r
            if -0.01 <= gap < best_gap:  # small negative tolerance for touching boxes
                best, best_gap = c, gap
        if best is not None:
            pairs[key.ref] = best.ref
            used.add(best.ref)
    return pairs


# ---------------------------------------------------------------- tables
def table_unit(el: Element) -> Unit:
    rows = [[clean_cell(c) for c in row] for row in (el.table or []) if any(c.strip() for c in row)]
    titles: list[str] = []
    # Rows where every cell is identical are titles spanning the full width
    # (Docling repeats a merged cell's text into every column it covers).
    while len(rows) > 1 and len(set(rows[0])) == 1:
        titles.append(rows[0][0])
        rows = rows[1:]
    # Docling's grid is in VISUAL left-to-right order. For an RTL (Arabic) table the
    # first logical column is the rightmost one, so reverse to get reading order.
    if is_rtl(" ".join(" ".join(r) for r in rows)):
        rows = [list(reversed(r)) for r in rows]
    if el.caption:
        titles.insert(0, el.caption)
    return Unit(kind="table", table=rows, table_titles=titles, regions=[_region(el)])


def render_table(titles: list[str], header: list[str], body: list[list[str]]) -> str:
    lines = [*titles] if titles else []
    if header:
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


# ---------------------------------------------------------------- units
def build_units(
    elements: list[Element], pages: list[PageInfo], include_figures: bool = True
) -> list[Unit]:
    body = [e for e in elements if e.layer == "body"]  # furniture never reaches the index
    levels = heading_levels(body, pages)
    kv = pair_key_values(body)
    value_refs = set(kv.values())
    by_ref = {e.ref: e for e in body}

    units: list[Unit] = []
    i = 0
    while i < len(body):
        el = body[i]
        i += 1
        if el.ref in value_refs:
            continue  # emitted together with its key
        if el.label == "picture":
            # Collect the OCR'd text nested inside this picture (it follows the picture
            # in reading order, one level deeper).
            texts = [el.caption] if el.caption else []
            while i < len(body) and body[i].inside_picture and body[i].depth > el.depth:
                t = body[i].text.strip()
                if t and not is_junk_ocr(t):
                    texts.append(t)
                i += 1
            if include_figures and texts:
                units.append(Unit(kind="figure", text=" · ".join(texts), regions=[_region(el)]))
            continue
        if el.inside_picture:
            continue  # orphan picture text: handled by the picture policy above
        if el.label in HEADING_LABELS and el.text.strip():
            units.append(
                Unit(
                    kind="heading",
                    text=el.text.strip(),
                    level=levels[el.ref],
                    regions=[_region(el)],
                )
            )
        elif el.label == "table" and el.table:
            units.append(table_unit(el))
        elif el.label == "list_item" and el.text.strip():
            units.append(Unit(kind="list", text=f"- {el.text.strip()}", regions=[_region(el)]))
        elif el.text.strip():
            if el.ref in kv:
                value = by_ref[kv[el.ref]]
                units.append(
                    Unit(
                        kind="text",
                        text=f"{el.text.strip()} {value.text.strip()}",
                        regions=[_region(el), _region(value)],
                    )
                )
            else:
                units.append(Unit(kind="text", text=el.text.strip(), regions=[_region(el)]))
    return units
