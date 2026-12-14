import math

from docai.indexing.sparse import BM25, term_id, tokenize


def test_arabic_spelling_variants_meet():
    # Alef forms, ta marbuta/ha, alef maqsura/ya, diacritics, tatweel, article.
    assert tokenize("الإستحقاق") == tokenize("استحقاق")
    assert tokenize("فاتورة") == tokenize("فاتوره")
    assert tokenize("على") == tokenize("علي")
    assert tokenize("الكَهْرَباء") == tokenize("الكهرباء")
    assert tokenize("الـكهرباء") == tokenize("كهرباء")
    assert tokenize("والضريبة") == tokenize("الضريبه")


def test_presentation_form_ligature_folds():
    assert tokenize("ﻻ") == tokenize("لا")  # "ﻻ" emitted by PDF text layers


def test_short_words_keep_their_article():
    # Stripping "ال" from "الا" would leave one letter: keep it whole.
    assert tokenize("الا") == ["الا"]


def test_numbers_normalise_across_scripts_and_separators():
    assert tokenize("٢١٣٫٤٥") == ["213.45"]
    assert tokenize("1,250.75") == ["1250.75"]
    assert tokenize("١٢٣٤٥٦٧٨٩٠١") == ["12345678901"]
    assert tokenize("14-03-2024") == ["14", "03", "2024"]


def test_english_is_casefolded():
    assert tokenize("Invoice DATE") == ["invoice", "date"]


def test_term_ids_are_stable_u32():
    tid = term_id("فاتوره")
    assert tid == term_id("فاتوره")
    assert 0 <= tid < 2**32


def test_document_weights_saturate_and_length_normalise():
    bm = BM25(k1=1.2, b=0.75, avg_len=4)
    once = bm.document("meter a b c")
    many = bm.document("meter meter meter meter")
    w1 = dict(zip(once.indices, once.values, strict=True))[term_id("meter")]
    w4 = dict(zip(many.indices, many.values, strict=True))[term_id("meter")]
    assert w4 > w1  # more occurrences score higher...
    assert w4 < 4 * w1  # ...but far less than linearly
    assert w4 < bm.k1 + 1  # and never beyond the saturation ceiling
    # At average length, one occurrence weighs exactly 1.0: (k1+1)/(1+k1).
    assert math.isclose(w1, 1.0)


def test_query_is_unweighted_unique_terms():
    q = BM25().query("meter meter reading")
    assert len(q.indices) == 2 and q.values == [1.0, 1.0]
    assert q.indices == sorted(q.indices)


def test_query_drops_stopwords_but_documents_keep_them():
    bm = BM25()
    q = bm.query("What is the account number?")
    assert set(q.indices) == {term_id("account"), term_id("number")}
    assert set(bm.query("كم قيمة الضريبة؟").indices) == {term_id("قيمه"), term_id("ضريبه")}
    assert term_id("the") in bm.document("the account").indices
