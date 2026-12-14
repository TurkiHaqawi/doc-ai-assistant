"""The shapes of a grounded answer.

An answer is a list of SEGMENTS, not one string: the LLM returns text split at every
point where the supporting source changes, and each segment carries the citations
that support it. Keeping that structure (instead of flattening to "text [1][2]") is
what lets the UI link every sentence to a highlighted region of a page.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from docai.chunking.models import ChunkType, Lang, SourceRegion

AnswerStatus = Literal["answered", "partial", "abstained"]
AbstainReason = Literal[
    "no_results",  # retrieval returned nothing
    "low_relevance",  # gate 1: best reranker score below the floor
    "local_only",  # the evidence is in documents that may not leave the machine
    "no_provider",  # no LLM configured (missing API key)
    "not_in_sources",  # the LLM read the sources and found no answer
    "uncited",  # the LLM answered without citing anything
    "unsupported_numbers",  # gate 2: a number in the answer is in no cited source
    "refusal",  # the model declined
    "llm_error",  # API/network failure or truncated output
]


class Source(BaseModel):
    """One chunk handed to the LLM. `n` is its 1-based number in the request."""

    n: int
    chunk_id: str
    doc_id: str
    filename: str
    seq: int
    type: ChunkType
    section_path: list[str]
    text: str
    pages: list[int]
    regions: list[SourceRegion]
    lang: Lang
    rerank_score: float | None


class Citation(BaseModel):
    source: int  # Source.n
    chunk_id: str
    cited_text: str  # the exact lines of the source that support the segment


class Segment(BaseModel):
    text: str
    citations: list[Citation] = []


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class Draft(BaseModel):
    """What a generator returns, before verification."""

    segments: list[Segment]
    stop_reason: str | None
    model: str
    usage: Usage = Usage()
    request_id: str | None = None


class Withheld(BaseModel):
    """Relevant chunks that were NOT sent because their document is local-only."""

    doc_id: str
    filename: str
    chunks: int
    best_rank: int  # best position among the reranked hits (1 = top result)
    best_score: float | None  # its reranker logit
    # Scored about as high as the best passage that WAS sent: the answer may be
    # missing something. Low-scoring withheld passages are only listed, not counted.
    relevant: bool = False


class Answer(BaseModel):
    question: str
    status: AnswerStatus
    reason: AbstainReason | None = None
    message: str | None = None  # human explanation of an abstention or a caveat
    segments: list[Segment] = []
    sources: list[Source] = []  # exactly what was sent to the LLM
    withheld: list[Withheld] = []
    rejected_draft: list[Segment] | None = None  # a draft gate 2 refused, for inspection
    unsupported_numbers: list[str] = []
    model: str | None = None
    usage: Usage | None = None
    provider: str | None = None  # who generated: "anthropic", "ollama"
    sent_to_cloud: bool = False
    timings: dict[str, float] = {}

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments)
