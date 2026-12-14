"""Token counting with the EMBEDDING MODEL's own tokenizer.

Character counts are the wrong unit: the model's limit is in tokens, and the
characters-per-token ratio differs by language and content (numbers, Arabic,
code). A chunk that is "1000 characters" can be 200 tokens or 600.
"""

from functools import lru_cache
from typing import Protocol


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...  # tokens of `text`, no special tokens

    def model_input_tokens(self, embed_text: str) -> int: ...  # what the model will see


@lru_cache(maxsize=2)
def _load_tokenizer(model: str):
    # `tokenizers` (Rust) only: no torch/transformers needed, so this is cheap enough
    # for the API process. The ~17 MB tokenizer.json is cached under HF_HOME.
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained(model)


class HFTokenCounter:
    def __init__(self, model: str, passage_prefix: str):
        self.model = model
        self.passage_prefix = passage_prefix
        self._tok = _load_tokenizer(model)
        with_specials = len(self._tok.encode("x").ids)
        self.special_tokens = with_specials - len(
            self._tok.encode("x", add_special_tokens=False).ids
        )

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)

    def model_input_tokens(self, embed_text: str) -> int:
        return self.count(self.passage_prefix + embed_text) + self.special_tokens
