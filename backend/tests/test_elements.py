"""DoclingDocument -> elements, on a synthetic document (no models, no real files)."""

import pytest
from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

from docai.parsing.elements import to_parsed_document

W, H = 600.0, 800.0  # page size in PDF points


def _prov(l, t, r, b, page=1):  # noqa: E741
    # PDF-style coordinates: origin at the BOTTOM-left, so t > b.
    return ProvenanceItem(
        page_no=page,
        bbox=BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, 1),
    )


@pytest.fixture
def doc() -> DoclingDocument:
    d = DoclingDocument(name="synthetic")
    d.add_page(page_no=1, size=Size(width=W, height=H))
    d.add_heading("ملخص الفاتورة", level=1, prov=_prov(60, 760, 300, 740))
    d.add_text(DocItemLabel.TEXT, "المبلغ المطلوب سداده: ٢١٣.٤٥", prov=_prov(60, 700, 540, 680))
    d.add_text(
        DocItemLabel.PAGE_FOOTER,
        "Page 1 of 4",
        prov=_prov(250, 30, 350, 15),
        content_layer=ContentLayer.FURNITURE,
    )
    cells = [
        TableCell(
            text=t,
            start_row_offset_idx=r,
            end_row_offset_idx=r + 1,
            start_col_offset_idx=c,
            end_col_offset_idx=c + 1,
        )
        for r, row in enumerate([["Description", "Amount"], ["Service Fee", "10.00"]])
        for c, t in enumerate(row)
    ]
    d.add_table(
        data=TableData(num_rows=2, num_cols=2, table_cells=cells), prov=_prov(60, 600, 540, 500)
    )
    return d


def test_elements_keep_order_labels_and_text(doc):
    parsed = to_parsed_document("abc", doc)
    assert [e.label for e in parsed.elements] == ["section_header", "text", "page_footer", "table"]
    assert parsed.elements[0].heading_level == 1
    assert parsed.elements[1].text == "المبلغ المطلوب سداده: ٢١٣.٤٥"  # Arabic preserved as-is


def test_bbox_is_normalized_to_top_left_fractions(doc):
    heading = to_parsed_document("abc", doc).elements[0]
    # bottom-left t=760 -> top-left t = 800-760 = 40 -> 40/800 = 0.05
    assert heading.page == 1
    assert heading.bbox.t == pytest.approx(0.05)
    assert heading.bbox.b == pytest.approx(0.075)  # 800-740 = 60 -> 60/800
    assert heading.bbox.l == pytest.approx(0.1)  # 60/600
    assert heading.bbox.r == pytest.approx(0.5)  # 300/600
    assert heading.bbox.t < heading.bbox.b  # top above bottom in screen space


def test_furniture_is_kept_but_flagged(doc):
    footer = to_parsed_document("abc", doc).elements[2]
    assert footer.layer == "furniture"


def test_table_grid(doc):
    table = to_parsed_document("abc", doc).elements[3]
    assert table.table == [["Description", "Amount"], ["Service Fee", "10.00"]]


def test_pages(doc):
    pages = to_parsed_document("abc", doc).pages
    assert [(p.page, p.width, p.height, p.has_image) for p in pages] == [(1, W, H, False)]
