"""Single source of truth for runtime configuration.

Every setting is read from environment variables prefixed with DOCAI_
(e.g. DOCAI_QDRANT_URL). In Docker, Compose injects them from .env plus
the `environment:` block, which takes precedence.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCAI_",
        env_file=".env",  # only used when running outside Docker
        extra="ignore",
    )

    app_name: str = "Document AI Assistant"
    log_level: str = "INFO"

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    # SecretStr: never printed in logs/reprs by accident. Unwrap with .get_secret_value().
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout_s: int = 5

    # Versioned on purpose: vectors are only meaningful for the embedding model
    # that produced them. New embedding model => new collection => full re-index.
    collection_name: str = "docs_v1"

    # --- Storage ---
    data_dir: Path = Path("data")
    models_dir: Path = Path("/models")  # ML weights cache (named Docker volume)
    max_upload_mb: int = 50

    # --- Parsing (Docling) ---
    # EasyOCR language codes. Arabic can only be combined with English in EasyOCR.
    # Env format is JSON: DOCAI_OCR_LANGS='["ar","en"]'
    ocr_langs: list[str] = ["ar", "en"]
    # EasyOCR upscales regions before reading them. 3.0 (Docling's default) gets
    # OOM-killed on full-page OCR with ~4 GB of Docker memory; 2.0 fits for A4.
    ocr_scale: float = 2.0
    # ...but a multiplier is the wrong unit: a 16:9 slide (1920 pt wide) at 2x is a
    # 3840 px bitmap, 4x the pixels of an A4 page. So we also cap the pixel size and
    # lower the scale per document when its pages are large. Budget pixels, not factors.
    ocr_max_side_px: int = 2400
    table_mode: Literal["fast", "accurate"] = "accurate"
    # Pages processed together per pipeline stage. Lower = less peak memory.
    parse_batch_size: int = 1  # raise to 2-4 if Docker has >= 8 GB RAM
    # Resolution of the page PNGs rendered for the inspector UI (1.0 = 72 dpi),
    # likewise capped in pixels.
    page_image_scale: float = 1.5
    page_image_max_side_px: int = 2000
    # Abort a single document after this long (protects the queue from one bad file).
    parse_timeout_s: int = 1800
    # Infer heading levels (H1/H2/...) from PDF bookmarks, numbering and font style.
    # Docling leaves it OFF by default, which makes every heading H1.
    heading_hierarchy: bool = True

    # --- Embeddings (tokenizer drives chunk sizes) ---
    # Multilingual (Arabic + English), 768-dim, XLM-RoBERTa tokenizer, ~1.1 GB on CPU.
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_max_tokens: int = 512  # model limit INCLUDING the 2 special tokens
    # E5 models are trained with these prefixes; omitting them degrades retrieval.
    embedding_passage_prefix: str = "passage: "
    embedding_query_prefix: str = "query: "
    # Texts per forward pass. Peak activation memory grows with batch x seq_len^2.
    embedding_batch_size: int = 16

    # --- Sparse (BM25) ---
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    # Average chunk length in BM25 tokens. A constant, not recomputed per corpus:
    # changing it changes every stored vector, so it would mean a full re-index.
    bm25_avg_len: float = 40.0  # measured: mean 38 over the sample documents

    # --- Search ---
    search_prefetch: int = 40  # candidates per retriever (dense, bm25) before fusion
    rrf_k: int = 60  # RRF damping constant; the literature's default

    # --- Reranking (stage 2) ---
    # Multilingual cross-encoder (mMARCO, 14 languages incl. Arabic), 118M params,
    # ~0.6 GB resident in the API. Bigger rerankers (bge-reranker-v2-m3, 2.3 GB) do
    # not fit next to e5 in a 4 GB Docker VM.
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    reranker_max_tokens: int = 512  # question + chunk together
    reranker_batch_size: int = 8
    # Stage-1 hits handed to the reranker. More = higher ceiling, linearly slower
    # (~35 ms per candidate on 4 CPU cores).
    rerank_candidates: int = 20

    # --- Answer generation (milestone 6) ---
    # The Anthropic SDK reads ANTHROPIC_API_KEY from the environment itself; without
    # it the assistant still retrieves, but every question abstains ("no provider").
    llm_model: str = "claude-opus-5-5"
    # Opus 5.5 always thinks adaptively; effort sets how much (its default: medium).
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_tokens: int = 16000  # thinking counts toward it; answers themselves are short
    llm_timeout_s: float = 90.0
    # Local LLM (Ollama container). Never leaves the machine, so it may read every
    # document, including local-only ones. Set local_llm_model="" to disable.
    local_llm_url: str = "http://ollama:11434"
    local_llm_model: str = "qwen2.5:1.5b"
    local_llm_max_tokens: int = 400  # no thinking; a cited 1-3 sentence answer
    # Must match OLLAMA_CONTEXT_LENGTH in docker-compose.yml. If the prompt is longer,
    # llama.cpp silently drops its BEGINNING (= the rules): hence the char budget below.
    local_llm_num_ctx: int = 4096
    # ~2.5-3 chars/token for mixed Arabic/English: 6000 chars ≈ 2.2k tokens of sources,
    # leaving room for the instructions, the question and the answer.
    local_llm_max_source_chars: int = 6000
    local_llm_timeout_s: float = 180.0  # CPU-only: a cold load + 2k-token prompt ≈ 30 s
    # Reranked chunks given to the LLM as sources (= the most that can ever leave
    # the machine for one question).
    answer_context_chunks: int = 8
    # Data minimisation: of those, send only passages within this many logits of the
    # best one. "What time does the cafe close?" scored +5.2 for the answer and -5.7
    # for the next passage: sending 7 filler passages leaks text and buys nothing.
    answer_context_margin: float = 6.0
    # Gate 1: below this top reranker logit, abstain WITHOUT calling the LLM.
    # Milestone 5 measured: correct top-1 answers >= -4.86; 3 of 12 unanswerable
    # questions fall below -6. A floor for the obvious cases, not a classifier.
    answer_min_rerank_score: float = -6.0
    # A withheld (local-only) passage makes an answer "partial" only if it scores
    # within this many logits of the best passage that was sent...
    answer_withheld_margin: float = 1.0
    # ...AND the reranker itself calls it relevant (logit > 0). Without this, junk
    # private chunks (chart axes at -3.5) made answers from a weak (-2.8) source "partial".
    answer_withheld_min_score: float = 0.0

    # --- Chunking ---
    # Target size of a chunk's embed_text (section breadcrumb + body), in model tokens.
    chunk_max_tokens: int = 350
    # Emit text found inside pictures (OCR'd image text) as separate "figure" chunks.
    chunk_include_figures: bool = True

    # --- Worker ---
    worker_poll_s: float = 1.0


@lru_cache
def get_settings() -> Settings:
    """Parse env once per process; cached so every caller shares one instance."""
    return Settings()
