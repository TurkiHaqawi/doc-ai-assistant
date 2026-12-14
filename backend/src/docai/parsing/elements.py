"""DoclingDocument -> flat list of elements with normalized provenance.

Pure function of the document (no I/O, no models), so it is cheap to unit-test
and the API/UI never need to understand Docling's internal tree format.
"""

from docling_core.types.doc import (
    ContentLayer,
    DocItem,
    DoclingDocument,
    PictureItem,
    ProvenanceItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
)

from docai.documents.models import BBox, Element, PageInfo, ParsedDocument

# Body = real content. Furniture = page headers/footers/page numbers: shown in the
# inspector (so you can SEE what was filtered) but excluded from indexing later.
_LAYERS = {ContentLayer.BODY, ContentLayer.FURNITURE}


def _clamp(v: float) -> float:
    return min(1.0, max(0.0, v))


def normalize_bbox(prov: ProvenanceItem, doc: DoclingDocument) -> BBox | None:
    page = doc.pages.get(prov.page_no)
    if page is None or page.size.width <= 0 or page.size.height <= 0:
        return None
    w, h = page.size.width, page.size.height
    bb = prov.bbox.to_top_left_origin(page_height=h)  # no-op if already top-left
    return BBox(l=_clamp(bb.l / w), t=_clamp(bb.t / h), r=_clamp(bb.r / w), b=_clamp(bb.b / h))


def _inside_picture(item: DocItem, doc: DoclingDocument) -> bool:
    parent = item.parent.resolve(doc) if item.parent else None
    while parent is not None:
        if isinstance(parent, PictureItem):
            return True
        parent = parent.parent.resolve(doc) if parent.parent else None
    return False


def _table_grid(item: TableItem) -> list[list[str]]:
    return [[cell.text for cell in row] for row in item.data.grid]


def to_parsed_document(
    doc_id: str, doc: DoclingDocument, repaired: dict[str, str] | None = None
) -> ParsedDocument:
    """`repaired` maps element ref -> original text, for elements fixed by text_repair."""
    repaired = repaired or {}
    elements: list[Element] = []
    for item, depth in doc.iterate_items(
        included_content_layers=_LAYERS,
        traverse_pictures=True,  # include text found inside images (flagged below)
    ):
        if not isinstance(item, DocItem):
            continue
        # An element can span pages (e.g. a table continued on the next page);
        # we anchor it at its first fragment.
        prov = item.prov[0] if item.prov else None
        el = Element(
            ref=item.self_ref,
            label=item.label.value,
            layer=item.content_layer.value,
            depth=depth,
            page=prov.page_no if prov else None,
            bbox=normalize_bbox(prov, doc) if prov else None,
            inside_picture=_inside_picture(item, doc),
            repaired_from=repaired.get(item.self_ref),
        )
        if isinstance(item, SectionHeaderItem):
            el.heading_level = item.level
        if isinstance(item, TextItem):
            el.text = item.text
        elif isinstance(item, TableItem):
            el.table = _table_grid(item)
            el.caption = item.caption_text(doc) or None
        elif isinstance(item, PictureItem):
            el.caption = item.caption_text(doc) or None
        elements.append(el)

    pages = [
        PageInfo(
            page=no,
            width=p.size.width,
            height=p.size.height,
            has_image=p.image is not None,
        )
        for no, p in sorted(doc.pages.items())
    ]
    return ParsedDocument(doc_id=doc_id, pages=pages, elements=elements)
