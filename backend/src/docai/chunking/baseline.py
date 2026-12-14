"""Baseline: Docling's built-in HybridChunker, mapped into our ChunkSet format.

Kept for COMPARISON only - it is what you'd get "for free". Our structure-aware
chunker has to beat it on the eval questions to justify its existence.
Runs in the worker (needs docling-core + transformers), never in the API.
"""

from pathlib import Path, PurePath

from docai.chunking.models import (
    Chunk,
    ChunkingConfig,
    ChunkSet,
    SourceRegion,
    compute_stats,
)
from docai.chunking.text import detect_lang
from docai.chunking.tokens import TokenCounter

BASELINE_NAME = "docling-hybrid"


def baseline_chunks(
    docling_json: Path,
    doc_id: str,
    filename: str,
    cfg: ChunkingConfig,
    counter: TokenCounter,
    *,
    model: str,
    model_max_tokens: int,
) -> ChunkSet:
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from docling_core.types.doc import DoclingDocument

    from docai.chunking.chunker import chunk_id
    from docai.parsing.elements import normalize_bbox

    doc = DoclingDocument.load_from_json(docling_json)
    # HybridChunker budgets the contextualized text only; leave room for E5's
    # "passage: " prefix and the special tokens so both chunkers get the same budget.
    overhead = counter.model_input_tokens("")
    tokenizer = HuggingFaceTokenizer.from_pretrained(model, max_tokens=cfg.max_tokens - overhead)
    chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)

    title = PurePath(filename).stem
    chunks: list[Chunk] = []
    for seq, ch in enumerate(chunker.chunk(doc)):
        regions = [
            SourceRegion(ref=item.self_ref, page=p.page_no, bbox=normalize_bbox(p, doc))
            for item in ch.meta.doc_items
            for p in item.prov
        ]
        has_table = any(item.label.value == "table" for item in ch.meta.doc_items)
        embed = f"{title}\n{chunker.contextualize(ch)}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id(doc_id, BASELINE_NAME, seq),
                seq=seq,
                type="table" if has_table else "text",
                section_path=list(ch.meta.headings or []),
                text=ch.text,
                embed_text=embed,
                token_count=counter.model_input_tokens(embed),
                pages=sorted({r.page for r in regions if r.page is not None}),
                regions=regions,
                lang=detect_lang(ch.text),
            )
        )
    return ChunkSet(
        doc_id=doc_id,
        chunker=BASELINE_NAME,
        config=cfg,
        model=model,
        model_max_tokens=model_max_tokens,
        stats=compute_stats(chunks, model_max_tokens),
        chunks=chunks,
    )
