"""Dense embeddings with intfloat/multilingual-e5-base, written out by hand.

What a sentence-embedding library would hide, and what E5 needs exactly:
  1. Prefixes. E5 was trained on "query: ..." vs "passage: ..." pairs. Without
     them the two sides land in slightly different regions of the space and
     retrieval quality drops, silently.
  2. MEAN pooling over real tokens (attention mask), not the [CLS] vector.
     Padding tokens must not be averaged in, or short texts in a batch with a
     long one get diluted embeddings.
  3. L2 normalisation. With unit vectors, cosine similarity == dot product,
     which is what Qdrant's Cosine distance assumes.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

Vector = list[float]


class Embedder(Protocol):
    model: str
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class E5Embedder:
    def __init__(
        self,
        model: str,
        *,
        passage_prefix: str = "passage: ",
        query_prefix: str = "query: ",
        max_tokens: int = 512,
        batch_size: int = 16,
    ):
        # Heavy imports stay local: importing this module must not pull torch
        # into processes that never embed (CLI tools, tests with fakes).
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.model = model
        self.passage_prefix = passage_prefix
        self.query_prefix = query_prefix
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self._tok = AutoTokenizer.from_pretrained(model)
        self._net = AutoModel.from_pretrained(model).eval()
        self.dim: int = self._net.config.hidden_size
        # A torch module is not safe to call from several threads at once; the API
        # runs sync handlers in a threadpool, so serialize forward passes.
        self._lock = threading.Lock()

    def _encode(self, texts: Sequence[str]) -> list[Vector]:
        torch = self._torch
        # Sort by length so each batch holds similar-length texts: padding is
        # wasted compute, and one 500-token text padded a batch of 20-token ones.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[Vector | None] = [None] * len(texts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self._tok(
                [texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="pt",
            )
            with self._lock, torch.inference_mode():
                hidden = self._net(**batch).last_hidden_state  # (B, T, D)
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)  # (B, T, 1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            unit = torch.nn.functional.normalize(mean, p=2, dim=1)
            for row, i in zip(unit.tolist(), idx, strict=True):
                out[i] = row
        return out  # type: ignore[return-value]

    def embed_passages(self, texts: Sequence[str]) -> list[Vector]:
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._encode([self.query_prefix + text])[0]


_load_lock = threading.Lock()


def get_embedder() -> E5Embedder:
    """One model per process, loaded on first use (~0.8 GB resident, ~1.3 GB peak).

    The lock matters in the API: two searches arriving before the model is loaded
    would otherwise BOTH load it (2x memory) in two threadpool threads.
    """
    with _load_lock:
        return _build_embedder()


@lru_cache(maxsize=1)
def _build_embedder() -> E5Embedder:
    from docai.config import get_settings

    s = get_settings()
    return E5Embedder(
        s.embedding_model,
        passage_prefix=s.embedding_passage_prefix,
        query_prefix=s.embedding_query_prefix,
        max_tokens=s.embedding_max_tokens,
        batch_size=s.embedding_batch_size,
    )


def is_loaded() -> bool:
    return _build_embedder.cache_info().currsize > 0
