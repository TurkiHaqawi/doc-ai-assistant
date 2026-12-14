"""Chunk contracts: what gets embedded, indexed, retrieved and cited."""

from typing import Literal

from pydantic import BaseModel, Field

from docai.documents.models import BBox

ChunkType = Literal["text", "table", "figure"]
Lang = Literal["ar", "en", "mixed", "other"]


class SourceRegion(BaseModel):
    """Where (part of) a chunk came from: used to highlight citations on the page."""

    ref: str  # Docling element ref, e.g. "#/texts/12"
    page: int | None = None
    bbox: BBox | None = None


class Chunk(BaseModel):
    chunk_id: str  # deterministic UUID: same doc + chunker + position => same id
    seq: int  # position in the document
    type: ChunkType
    section_path: list[str]  # e.g. ["Option 2 - The Human System", "Keywords"]
    # Two texts, two jobs:
    text: str  # original wording: shown to users, quoted in citations
    embed_text: str  # breadcrumb + text: what the embedding model actually reads
    token_count: int  # model input length (prefix + embed_text + special tokens)
    pages: list[int]
    regions: list[SourceRegion]
    lang: Lang


class ChunkingConfig(BaseModel):
    # Upper bound on token_count (what the model sees). e5-base reads at most 512.
    max_tokens: int = Field(350, ge=48, le=512)
    include_figures: bool = True


class ChunkStats(BaseModel):
    count: int
    by_type: dict[str, int]
    by_lang: dict[str, int]
    tokens_min: int
    tokens_avg: float
    tokens_max: int
    over_model_limit: int  # chunks the model would silently truncate: must be 0


class ChunkSet(BaseModel):
    doc_id: str
    chunker: str  # "structure-v1" or "docling-hybrid"
    config: ChunkingConfig
    model: str
    model_max_tokens: int
    stats: ChunkStats
    chunks: list[Chunk]


def compute_stats(chunks: list[Chunk], model_max_tokens: int) -> ChunkStats:
    tokens = [c.token_count for c in chunks] or [0]

    def tally(values: list[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in values:
            out[v] = out.get(v, 0) + 1
        return out

    return ChunkStats(
        count=len(chunks),
        by_type=tally([c.type for c in chunks]),
        by_lang=tally([c.lang for c in chunks]),
        tokens_min=min(tokens),
        tokens_avg=round(sum(tokens) / len(tokens), 1),
        tokens_max=max(tokens),
        over_model_limit=sum(t > model_max_tokens for t in tokens),
    )
