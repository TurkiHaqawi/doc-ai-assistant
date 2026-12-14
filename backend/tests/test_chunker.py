"""Structure-aware chunking on synthetic documents shaped like the real ones:
a slide deck with repeated sub-headings, and a bilingual RTL invoice."""

import pytest

from docai.chunking.chunker import chunk_document
from docai.chunking.models import ChunkingConfig
from docai.chunking.structure import build_units, heading_levels, pair_key_values, table_unit
from docai.chunking.text import detect_lang, is_junk_ocr
from docai.documents.models import BBox, Element, PageInfo, ParsedDocument


class WordCounter:
    """1 token per whitespace-separated word; no model download needed."""

    def count(self, text: str) -> int:
        return len(text.split())

    def model_input_tokens(self, embed_text: str) -> int:
        return self.count("passage: " + embed_text) + 2


PAGE = PageInfo(page=1, width=600, height=800, has_image=True)
_n = 0


def el(label, text="", *, page=1, bbox=(0.1, 0.1, 0.9, 0.12), layer="body", level=None,
       table=None, inside_picture=False, depth=1):  # fmt: skip
    global _n
    _n += 1
    l, t, r, b = bbox  # noqa: E741
    return Element(
        ref=f"#/e/{_n}", label=label, layer=layer, depth=depth, heading_level=level,
        text=text, page=page, bbox=BBox(l=l, t=t, r=r, b=b), table=table,
        inside_picture=inside_picture,
    )  # fmt: skip


def chunk(elements, pages=(PAGE,), max_tokens=60, figures=True):
    parsed = ParsedDocument(doc_id="d1", pages=list(pages), elements=elements)
    cfg = ChunkingConfig(max_tokens=max_tokens, include_figures=figures)
    return chunk_document(parsed, "deck.pdf", cfg, WordCounter(), model="m", model_max_tokens=512)


# --------------------------------------------------------------- heading levels
def test_flat_docling_levels_fall_back_to_font_size():
    big = el("section_header", "Option 1", level=1, bbox=(0.1, 0.1, 0.5, 0.16))  # tall
    small = el("section_header", "Summary", level=1, bbox=(0.1, 0.3, 0.3, 0.33))  # short
    levels = heading_levels([big, small], [PAGE])
    assert levels[big.ref] == 1 and levels[small.ref] == 2


def test_informative_docling_levels_are_trusted():
    a = el("section_header", "A", level=1, bbox=(0.1, 0.1, 0.5, 0.12))
    b = el("section_header", "B", level=2, bbox=(0.1, 0.3, 0.5, 0.40))  # taller, but H2
    assert heading_levels([a, b], [PAGE]) == {a.ref: 1, b.ref: 2}


def test_same_subheading_under_two_sections_gets_distinct_paths():
    elements = [
        el("section_header", "Option 1", level=1, bbox=(0.1, 0.05, 0.6, 0.11)),
        el("section_header", "Keywords", level=1, bbox=(0.1, 0.2, 0.3, 0.23)),
        el("text", "Clarity • Precision", bbox=(0.1, 0.25, 0.5, 0.27)),
        el("section_header", "Option 2", level=1, page=2, bbox=(0.1, 0.05, 0.6, 0.11)),
        el("section_header", "Keywords", level=1, page=2, bbox=(0.1, 0.2, 0.3, 0.23)),
        el("text", "Connection • Warmth", page=2, bbox=(0.1, 0.25, 0.5, 0.27)),
    ]
    pages = (PAGE, PageInfo(page=2, width=600, height=800, has_image=True))
    cs = chunk(elements, pages)
    assert [c.section_path for c in cs.chunks] == [
        ["Option 1", "Keywords"],
        ["Option 2", "Keywords"],
    ]
    assert cs.chunks[1].embed_text.startswith("deck › Option 2 › Keywords")
    assert cs.chunks[1].text == "Connection • Warmth"  # display text stays clean


# --------------------------------------------------------------- key-value pairing
def test_rtl_key_pairs_with_value_on_its_left():
    value = el("text", "١٤-٠٣-٢٠٢٤", bbox=(0.05, 0.20, 0.20, 0.22))  # comes FIRST in reading order
    key = el("text", "تاريخ الفاتورة:", bbox=(0.30, 0.20, 0.45, 0.22))
    other_line = el("text", "٢١٣.٤٥", bbox=(0.05, 0.40, 0.20, 0.42))
    assert pair_key_values([value, key, other_line]) == {key.ref: value.ref}
    units = build_units([value, key, other_line], [PAGE])
    assert [u.text for u in units] == ["تاريخ الفاتورة: ١٤-٠٣-٢٠٢٤", "٢١٣.٤٥"]


def test_ltr_key_pairs_with_value_on_its_right():
    key = el("text", "Invoice Date:", bbox=(0.50, 0.20, 0.65, 0.22))
    left = el("text", "12345678901", bbox=(0.20, 0.20, 0.35, 0.22))  # wrong side
    right = el("text", "14-03-2024", bbox=(0.70, 0.20, 0.85, 0.22))
    assert pair_key_values([key, left, right]) == {key.ref: right.ref}


# --------------------------------------------------------------- tables
def test_rtl_table_title_row_collapsed_and_columns_reversed():
    grid = [
        ["تفاصيل", "تفاصيل", "تفاصيل"],  # merged title row
        ["المبلغ", "الكمية", "الوصف"],  # visual order: rightmost column is first logically
        ["٢٠.٠٠", "١.٠٠", "خدمة العداد"],
    ]
    u = table_unit(el("table", table=grid))
    assert u.table_titles == ["تفاصيل"]
    assert u.table[0] == ["الوصف", "الكمية", "المبلغ"]
    assert u.table[1] == ["خدمة العداد", "١.٠٠", "٢٠.٠٠"]


def test_big_table_is_split_with_header_repeated():
    grid = [["Item", "Amount"]] + [[f"row{i} detail words here", f"{i}.00"] for i in range(12)]
    cs = chunk([el("section_header", "Bill", level=1), el("table", table=grid)], max_tokens=48)
    tables = [c for c in cs.chunks if c.type == "table"]
    assert len(tables) > 1
    assert all(c.text.startswith("| Item | Amount |") for c in tables)
    assert all(c.token_count <= 48 for c in tables)


# --------------------------------------------------------------- filtering & packing
def test_furniture_excluded_and_figures_keep_useful_ocr_only():
    pic = el("picture", depth=1)
    elements = [
        el("page_footer", "Example Studio | Creative Direction Options", layer="furniture"),
        el("text", "Body paragraph."),
        pic,
        el("text", "SAGE GREEN", inside_picture=True, depth=2),
        el("text", "$|", inside_picture=True, depth=2),  # OCR junk
    ]
    cs = chunk(elements)
    assert [c.type for c in cs.chunks] == ["text", "figure"]
    assert cs.chunks[1].text == "SAGE GREEN"
    assert all("Creative Direction" not in c.text for c in cs.chunks)
    assert chunk(elements, figures=False).stats.by_type == {"text": 1}


def test_small_units_are_merged_and_oversized_text_is_split():
    small = [el("text", f"Line {i}.") for i in range(3)]
    assert chunk(small).stats.count == 1  # merged into one chunk
    long_text = " ".join(f"Sentence number {i} is here." for i in range(40))
    cs = chunk([el("text", long_text)], max_tokens=50)
    assert cs.stats.count > 1
    assert cs.stats.over_model_limit == 0
    assert all(c.token_count <= 50 for c in cs.chunks)


def test_chunk_ids_are_deterministic_and_unique():
    elements = [el("text", "a b c."), el("section_header", "S", level=1), el("text", "d e f.")]
    ids1 = [c.chunk_id for c in chunk(elements).chunks]
    ids2 = [c.chunk_id for c in chunk(elements).chunks]
    assert ids1 == ids2 and len(set(ids1)) == len(ids1)


# --------------------------------------------------------------- helpers
@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("المبلغ المطلوب", "ar"),
        ("Amount Due", "en"),
        ("Total الإجمالي", "mixed"),
        ("213.45", "other"),
    ],
)
def test_detect_lang(text, lang):
    assert detect_lang(text) == lang


@pytest.mark.parametrize(("text", "junk"), [("$|", True), ("0", True), ("SOFT BLACK", False)])
def test_is_junk_ocr(text, junk):
    assert is_junk_ocr(text) is junk
