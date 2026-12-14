"""Split-word repair: fixes real failures from the bill, and provably can't corrupt text."""

import re

import pytest

from docai.parsing.text_repair import merge_split_words

WS = re.compile(r"\s+")


@pytest.mark.parametrize(
    ("docling", "pdfium", "expected"),
    [
        # real failures from the electricity bill (Docling text vs pdfium in the same bbox)
        ("ق را ءة بداية الفترة:", "قراءة بداية الفترة:", "قراءة بداية الفترة:"),
        ("تاريخ بداية الا ست حقاق:", "تاريخ بداية الاستحقاق:", "تاريخ بداية الاستحقاق:"),
        ("رقم الا شت را ك:", "رقم الاشتراك:", "رقم الاشتراك:"),
        # pdfium's LINE ORDER differs from Docling's: word-level vocabulary still works
        (
            "السجل الت جا ري للمورد : ١١٢٢٣٣٤٤٥٥ عن وا ن الشركة",
            "عنوان الشركة\r\nالسجل التجاري للمورد : ١١٢٢٣٣٤٤٥٥",
            "السجل التجاري للمورد : ١١٢٢٣٣٤٤٥٥ عنوان الشركة",
        ),
    ],
)
def test_repairs_real_split_words(docling, pdfium, expected):
    assert merge_split_words(docling, pdfium) == expected


def test_never_glues_two_real_words():
    # pdfium has no space in 'المركزالرئيسي' (the PDF positions it instead) - but both
    # parts are full words, so they must stay separate.
    assert merge_split_words("المركز الرئيسي ٥٦٧٨", "المركزالرئيسي ٥٦٧٨") == "المركز الرئيسي ٥٦٧٨"


def test_untouched_when_no_reference_or_no_match():
    assert merge_split_words("Invoice Date: 14-03-2024", "Invoice Date: 14-03-2024") == (
        "Invoice Date: 14-03-2024"
    )
    assert merge_split_words("ق را ءة", "") == "ق را ءة"  # OCR text: no text layer
    text = "وحدة كمية\nالاستهلاك"  # no merge => returned byte-identical (newline kept)
    assert merge_split_words(text, "شيء آخر") == text


@pytest.mark.parametrize(
    ("docling", "pdfium"),
    [
        ("ق را ءة", "قراءة"),
        ("الا ست هلاك ١٢٣٤.٥٦", "الاستهلاك ١٢٣٤.٥٦ أخرى"),
        ("a b c", "abc"),  # Latin: vocabulary only holds Arabic words
    ],
)
def test_only_spaces_ever_change(docling, pdfium):
    out = merge_split_words(docling, pdfium)
    assert WS.sub("", out) == WS.sub("", docling)
