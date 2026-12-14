"""Structure-aware chunker.

Rules:
  * never cross a section boundary (a heading closes the current chunk)
  * tables and figures are chunks of their own; big tables split by row groups,
    repeating the header row in every part
  * text units are packed greedily up to the token budget; a unit that alone is too
    big is split at sentence boundaries (then words, as a last resort)
  * every chunk carries its section breadcrumb in `embed_text`, so "Summary" under
    Option 1 and "Summary" under Option 2 embed differently
"""

import uuid
from pathlib import PurePath

from docai.chunking.models import (
    Chunk,
    ChunkingConfig,
    ChunkSet,
    ChunkType,
    SourceRegion,
    compute_stats,
)
from docai.chunking.structure import Unit, build_units, render_table
from docai.chunking.text import detect_lang, split_sentences
from docai.chunking.tokens import TokenCounter
from docai.documents.models import ParsedDocument

CHUNKER_VERSION = "structure-v1"  # bump when output changes => re-index needed
_ID_NAMESPACE = uuid.UUID("6f1c1d2e-8a7b-4c3d-9e0f-a1b2c3d4e5f6")
BREADCRUMB_SEP = " › "


def chunk_id(doc_id: str, chunker: str, seq: int) -> str:
    # Deterministic: re-chunking the same document with the same chunker yields the
    # same ids, so indexing (milestone 4) can upsert instead of piling up duplicates.
    return str(uuid.uuid5(_ID_NAMESPACE, f"{doc_id}:{chunker}:{seq}"))


class _Builder:
    def __init__(self, doc_id: str, doc_title: str, cfg: ChunkingConfig, counter: TokenCounter):
        self.doc_id, self.doc_title, self.cfg, self.counter = doc_id, doc_title, cfg, counter
        self.chunks: list[Chunk] = []

    # -- breadcrumb ----------------------------------------------------------
    def header(self, path: list[str]) -> str:
        crumbs = [self.doc_title, *path]
        header = BREADCRUMB_SEP.join(crumbs)
        # Keep the breadcrumb from eating the budget: drop middle levels if needed.
        while len(crumbs) > 2 and self.counter.count(header) > self.cfg.max_tokens // 3:
            crumbs = [crumbs[0], *crumbs[2:]]
            header = BREADCRUMB_SEP.join(crumbs)
        return header

    def embed_text(self, path: list[str], body: str) -> str:
        return f"{self.header(path)}\n\n{body}"

    def fits(self, path: list[str], body: str) -> bool:
        return self.counter.model_input_tokens(self.embed_text(path, body)) <= self.cfg.max_tokens

    # -- emit ----------------------------------------------------------------
    def emit(self, kind: ChunkType, path: list[str], body: str, regions: list[SourceRegion]):
        embed = self.embed_text(path, body)
        seq = len(self.chunks)
        self.chunks.append(
            Chunk(
                chunk_id=chunk_id(self.doc_id, CHUNKER_VERSION, seq),
                seq=seq,
                type=kind,
                section_path=list(path),
                text=body,
                embed_text=embed,
                token_count=self.counter.model_input_tokens(embed),
                pages=sorted({r.page for r in regions if r.page is not None}),
                regions=regions,
                lang=detect_lang(body),
            )
        )

    # -- splitting oversized text -------------------------------------------
    def split_text(self, path: list[str], text: str) -> list[str]:
        """Split text that doesn't fit into pieces that do: sentences, then words."""
        pieces: list[str] = []
        current = ""
        for sentence in split_sentences(text) or [text]:
            candidate = f"{current} {sentence}".strip()
            if self.fits(path, candidate):
                current = candidate
                continue
            if current:
                pieces.append(current)
            if self.fits(path, sentence):
                current = sentence
            else:  # a single huge "sentence" (e.g. no punctuation): window by words
                current = ""
                for word in sentence.split():
                    cand = f"{current} {word}".strip()
                    if current and not self.fits(path, cand):
                        pieces.append(current)
                        current = word
                    else:
                        current = cand
        if current:
            pieces.append(current)
        return pieces

    # -- tables ---------------------------------------------------------------
    def emit_table(self, path: list[str], unit: Unit):
        rows = unit.table or []
        header, body = (rows[0], rows[1:]) if rows else ([], [])
        whole = render_table(unit.table_titles, header, body)
        if self.fits(path, whole) or not body:
            self.emit("table", path, whole, unit.regions)
            return
        # Too big: split by row groups, repeating titles + header in every part so each
        # piece is self-explanatory ("which column is the amount?").
        group: list[list[str]] = []
        for row in body:
            if group and not self.fits(
                path, render_table(unit.table_titles, header, group + [row])
            ):
                self.emit(
                    "table", path, render_table(unit.table_titles, header, group), unit.regions
                )
                group = []
            group.append(row)
        if group:
            self.emit("table", path, render_table(unit.table_titles, header, group), unit.regions)


def chunk_document(
    parsed: ParsedDocument,
    filename: str,
    cfg: ChunkingConfig,
    counter: TokenCounter,
    *,
    model: str,
    model_max_tokens: int,
) -> ChunkSet:
    b = _Builder(parsed.doc_id, PurePath(filename).stem, cfg, counter)
    units = build_units(parsed.elements, parsed.pages, include_figures=cfg.include_figures)

    stack: list[tuple[int, str]] = []  # (level, heading text): the current section path
    buf_texts: list[str] = []
    buf_regions: list[SourceRegion] = []

    def path() -> list[str]:
        return [text for _, text in stack]

    def flush():
        if buf_texts:
            b.emit("text", path(), "\n".join(buf_texts), list(buf_regions))
        buf_texts.clear()
        buf_regions.clear()

    for unit in units:
        if unit.kind == "heading":
            flush()  # a heading closes the current chunk: never mix sections
            level = unit.level if unit.level is not None else 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, unit.text))
        elif unit.kind == "table":
            flush()
            b.emit_table(path(), unit)
        elif unit.kind == "figure":
            flush()
            for piece in b.split_text(path(), unit.text):
                b.emit("figure", path(), piece, unit.regions)
        else:  # text / list / key-value
            candidate = "\n".join([*buf_texts, unit.text])
            if b.fits(path(), candidate):
                buf_texts.append(unit.text)
                buf_regions.extend(unit.regions)
                continue
            flush()
            if b.fits(path(), unit.text):
                buf_texts.append(unit.text)
                buf_regions.extend(unit.regions)
            else:
                for piece in b.split_text(path(), unit.text):
                    b.emit("text", path(), piece, unit.regions)
    flush()

    return ChunkSet(
        doc_id=parsed.doc_id,
        chunker=CHUNKER_VERSION,
        config=cfg,
        model=model,
        model_max_tokens=model_max_tokens,
        stats=compute_stats(b.chunks, model_max_tokens),
        chunks=b.chunks,
    )
