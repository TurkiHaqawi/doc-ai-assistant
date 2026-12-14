from docai.chunking.evaluation import EvalQuestion, find_answering_chunk, normalize
from docai.chunking.models import Chunk


def _chunk(seq: int, embed: str) -> Chunk:
    return Chunk(
        chunk_id=str(seq), seq=seq, type="text", section_path=[], text=embed, embed_text=embed,
        token_count=1, pages=[1], regions=[], lang="ar",
    )  # fmt: skip


def test_normalize_digits_and_separators():
    assert normalize("٢١٣.٤٥") == "213.45"
    assert normalize("1,234.5600 kWh") == "1234.5600 kwh"
    assert normalize("١٤-٠٣-٢٠٢٤") == "14-03-2024"


def test_answerable_only_when_all_parts_are_in_one_chunk():
    q = EvalQuestion(
        id="q", question="?", doc_id="d", must_contain=[["تاريخ الفاتورة", "14-03-2024"]]
    )
    split = [_chunk(0, "تاريخ الفاتورة:"), _chunk(1, "١٤-٠٣-٢٠٢٤")]
    assert find_answering_chunk(q, split) is None  # key and value in different chunks
    together = [_chunk(0, "تاريخ الفاتورة: ١٤-٠٣-٢٠٢٤")]
    assert find_answering_chunk(q, together).seq == 0
