"""Stage 2 of retrieval: a cross-encoder that reads the question and a chunk TOGETHER.

Bi-encoder (e5, stage 1):   vec(question) . vec(chunk)   - each side encoded alone,
                            so chunk vectors can be precomputed and searched in ms.
Cross-encoder (stage 2):    model("[CLS] question [SEP] chunk [SEP]") -> one logit.
                            Every question token attends to every chunk token, so it
                            can check "does THIS chunk answer THIS question" - but it
                            must run once per (question, chunk) pair, at query time.

Hence two stages: stage 1 is cheap and must have high RECALL (get the answer into
the top N); stage 2 is expensive and must have high PRECISION (put it first). The
reranker can only reorder what stage 1 found: stage 1's hit@N is its ceiling.

Measured on the API container (Apple M1, 4 CPUs, mmarco-mMiniLMv2-L12-H384):
~35 ms per pair, ~0.6 GB resident, scores are raw logits (relevant ~ +7, unrelated ~ -3).
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

# Arabic-Indic and Persian digits -> ASCII, Arabic decimal/thousands separators -> . ,
# The model was fine-tuned on (machine-translated) MS MARCO, where numbers are ASCII:
# "الضريبة: ٢٧٫٨٤" scored as noise until its digits read "27.84". Measured on 45
# questions: MRR 0.624 -> 0.654 overall, 0.478 -> 0.567 on the Arabic ones.
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")


def prepare(text: str) -> str:
    """Model-input normalisation only; what the user sees keeps its original digits."""
    return text.translate(_DIGITS)


class Reranker(Protocol):
    model: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str, *, max_tokens: int = 512, batch_size: int = 8):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.model = model
        self.max_tokens = max_tokens
        # Measured: 8 beat 1, 16 and 32 for 30 candidates. Bigger batches pad every
        # pair to the longest one in the batch; batch 1 loses the matmul efficiency.
        self.batch_size = batch_size
        self._tok = AutoTokenizer.from_pretrained(model)
        self._net = AutoModelForSequenceClassification.from_pretrained(model).eval()
        if self._net.config.num_labels != 1:
            raise ValueError(f"{model} is not a single-logit relevance model")
        self._lock = threading.Lock()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance logit per passage, in input order. Higher = more relevant.

        Logits are comparable across passages AND across queries (unlike RRF scores,
        which only encode rank), which is what makes them usable for abstention later.
        """
        torch = self._torch
        query = prepare(query)
        passages = [prepare(p) for p in passages]
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        out: list[float] = [0.0] * len(passages)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self._tok(
                [query] * len(idx),
                [passages[i] for i in idx],
                padding=True,
                # Never cut the question: if the pair is too long, trim the chunk.
                truncation="only_second",
                max_length=self.max_tokens,
                return_tensors="pt",
            )
            with self._lock, torch.inference_mode():
                logits = self._net(**batch).logits[:, 0]
            for i, s in zip(idx, logits.tolist(), strict=True):
                out[i] = s
        return out


_load_lock = threading.Lock()


def get_reranker() -> CrossEncoderReranker:
    with _load_lock:
        return _build_reranker()


@lru_cache(maxsize=1)
def _build_reranker() -> CrossEncoderReranker:
    from docai.config import get_settings

    s = get_settings()
    return CrossEncoderReranker(
        s.reranker_model, max_tokens=s.reranker_max_tokens, batch_size=s.reranker_batch_size
    )


def is_loaded() -> bool:
    return _build_reranker.cache_info().currsize > 0
