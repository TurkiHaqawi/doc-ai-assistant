"""Generators: turn (question, sources) into a cited draft. Provider-agnostic interface.

ClaudeGenerator uses the API's native search-result citations: the model does not
write "[1]" markers that we would have to trust and parse; the API returns each
text block with structured `search_result_location` citations (which source, which
lines, the exact cited text).

OllamaGenerator (local, CPU) has no such feature: the model writes "[1]" markers that
parse_marked turns into the same Citation objects. Gate 2 then checks both alike, but
a marker cites a whole passage, not specific lines, so the number check is looser.
"""

from __future__ import annotations

import os
import re
import threading
import time
from functools import lru_cache
from typing import Protocol

import httpx  # runtime dependency via qdrant-client

from docai.generation.injection import strip_instructions
from docai.generation.models import Citation, Draft, Segment, Source, Usage
from docai.generation.prompt import (
    LOCAL_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    local_prompt,
    user_content,
)


class GenerationError(Exception):
    """The provider failed; `user_message` is safe to show (no secrets, no payload)."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


class Generator(Protocol):
    provider: str  # "anthropic", "ollama", ...
    model: str
    cloud: bool  # True = document text leaves the machine (consent + audit apply)
    # Most source characters the model can take; the router drops the weakest
    # passages beyond it. None = no limit.
    max_source_chars: int | None

    def generate(self, question: str, sources: list[Source]) -> Draft: ...


class ClaudeGenerator:
    provider = "anthropic"
    cloud = True
    max_source_chars = None

    def __init__(self, model: str, *, effort: str, max_tokens: int, timeout_s: float):
        import anthropic  # local import: tests and the worker never need it

        self._anthropic = anthropic
        # No key argument: the SDK reads ANTHROPIC_API_KEY (or a profile) itself,
        # so the key never passes through our settings, logs or reprs.
        self._client = anthropic.Anthropic(timeout=timeout_s, max_retries=2)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    def generate(self, question: str, sources: list[Source]) -> Draft:
        a = self._anthropic
        try:
            # Beta endpoint only for server-side refusal fallbacks: if a safety
            # classifier declines, the API retries on a fallback model in the same
            # call instead of returning nothing.
            resp = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                output_config={"effort": self.effort},
                messages=[{"role": "user", "content": user_content(question, sources)}],
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except a.AuthenticationError as e:
            raise GenerationError("The Anthropic API key was rejected (check .env).") from e
        except a.PermissionDeniedError as e:
            raise GenerationError("The API key lacks permission for this model.") from e
        except a.RateLimitError as e:
            raise GenerationError("Rate limited by the Anthropic API; try again shortly.") from e
        except a.BadRequestError as e:
            raise GenerationError(f"The Anthropic API rejected the request: {e.message}") from e
        except a.APIStatusError as e:
            raise GenerationError(f"Anthropic API error ({e.status_code}).") from e
        except a.APIConnectionError as e:
            raise GenerationError("Could not reach the Anthropic API (network).") from e

        return Draft(
            segments=parse_segments(resp.content, sources),
            stop_reason=resp.stop_reason,
            model=resp.model,
            usage=Usage(
                input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens
            ),
            request_id=getattr(resp, "_request_id", None),
        )


def parse_segments(content: list, sources: list[Source]) -> list[Segment]:
    """Text blocks -> segments; search_result_location citations -> our sources.

    `search_result_index` is the position of the search_result block in the request,
    which is exactly sources[i]. Thinking and fallback blocks are skipped.
    """
    segments = []
    for block in content:
        if getattr(block, "type", None) != "text":
            continue
        cites = []
        for c in getattr(block, "citations", None) or []:
            if getattr(c, "type", None) != "search_result_location":
                continue
            i = c.search_result_index
            if not 0 <= i < len(sources):
                continue  # never trust an index blindly
            src = sources[i]
            cites.append(Citation(source=src.n, chunk_id=src.chunk_id, cited_text=c.cited_text))
        segments.append(Segment(text=block.text, citations=cites))
    return segments


# "[1]", "[1, 3]", "[S2]", "[Source 1]", "【1】", "[١]" (\d and int() accept Arabic-Indic).
_MARKER = re.compile(
    r"[\[【]\s*((?:s|source)?\s*\d+(?:\s*[,،;]\s*(?:s|source)?\s*\d+)*)\s*[\]】]", re.I
)
_LEADING_PUNCT = re.compile(r"^\s*[.,;:!?،؛]+")


def parse_marked(text: str, sources: list[Source]) -> list[Segment]:
    """ "A [1]. B [2]." -> [Segment("A.", cites 1), Segment(" B.", cites 2)].

    The text before a marker is the claim it supports. Markers are removed from the
    text; out-of-range numbers are dropped (never trust an index blindly). The
    citation covers the WHOLE passage: the model does not say which line it used.
    """
    by_n = {s.n: s for s in sources}
    segments: list[Segment] = []
    pos = 0

    def push(piece: str, cites: list[Citation]) -> None:
        # Punctuation right after a marker ("[1].") belongs to the previous claim.
        if segments and (m := _LEADING_PUNCT.match(piece)):
            segments[-1].text += m.group().strip()
            piece = piece[m.end() :]
        if piece.strip():
            segments.append(Segment(text=piece.rstrip(), citations=cites))
        elif segments and cites:  # consecutive markers: "claim [1][2]"
            known = {c.source for c in segments[-1].citations}
            segments[-1].citations += [c for c in cites if c.source not in known]

    for m in _MARKER.finditer(text):
        cites = []
        for n in map(int, re.findall(r"\d+", m.group(1))):
            if (src := by_n.get(n)) and n not in {c.source for c in cites}:
                cites.append(Citation(source=n, chunk_id=src.chunk_id, cited_text=src.text))
        push(text[pos : m.start()], cites)
        pos = m.end()
    push(text[pos:], [])
    return segments


class OllamaGenerator:
    """A local model served by the Ollama container: nothing leaves the machine."""

    provider = "ollama"
    cloud = False

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        max_tokens: int,
        num_ctx: int,
        max_source_chars: int,
        timeout_s: float,
    ):
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)
        self.model = model
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.max_source_chars = max_source_chars
        self._checked_at, self._available = 0.0, False
        self._lock = threading.Lock()

    def available(self, ttl_s: float = 30.0) -> bool:
        """Is the server up with our model pulled? Cached: routing calls this per question."""
        with self._lock:
            if time.monotonic() - self._checked_at < ttl_s:
                return self._available
            try:
                r = self._client.get("/api/tags", timeout=2.0)
                names = {m["name"] for m in r.json().get("models", [])}
                self._available = r.is_success and self.model in names
            except (httpx.HTTPError, ValueError, KeyError):
                self._available = False
            self._checked_at = time.monotonic()
            return self._available

    def generate(self, question: str, sources: list[Source]) -> Draft:
        # A 1.5B model obeys planted instructions; remove them first. Citations then
        # quote the CLEANED text, so an answer built on a planted line has no support.
        sources = [s.model_copy(update={"text": strip_instructions(s.text)}) for s in sources]
        try:
            r = self._client.post(
                "/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": LOCAL_SYSTEM_PROMPT},
                        {"role": "user", "content": local_prompt(question, sources)},
                    ],
                    # temperature 0: the same question gives the same answer (and eval).
                    "options": {
                        "temperature": 0,
                        "num_predict": self.max_tokens,
                        "num_ctx": self.num_ctx,
                    },
                },
            )
            r.raise_for_status()
            body = r.json()
        except httpx.TimeoutException as e:
            raise GenerationError("The local model timed out.") from e
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise GenerationError(
                    f"The local model is not installed: "
                    f"docker compose exec ollama ollama pull {self.model}"
                ) from e
            raise GenerationError(f"Local model error ({e.response.status_code}).") from e
        except (httpx.HTTPError, ValueError) as e:
            raise GenerationError("Could not reach the local model (ollama container).") from e

        with self._lock:  # a successful call proves availability
            self._checked_at, self._available = time.monotonic(), True
        done = body.get("done_reason")
        return Draft(
            segments=parse_marked(body.get("message", {}).get("content", ""), sources),
            stop_reason={"stop": "end_turn", "length": "max_tokens"}.get(done, done),
            model=body.get("model", self.model),
            usage=Usage(
                input_tokens=body.get("prompt_eval_count", 0),
                output_tokens=body.get("eval_count", 0),
            ),
        )


@lru_cache(maxsize=1)
def _claude() -> ClaudeGenerator:
    from docai.config import get_settings

    s = get_settings()
    return ClaudeGenerator(
        s.llm_model, effort=s.llm_effort, max_tokens=s.llm_max_tokens, timeout_s=s.llm_timeout_s
    )


def get_generator() -> Generator | None:
    """The cloud generator, or None when no API key is configured."""
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return None
    return _claude()


@lru_cache(maxsize=1)
def _ollama() -> OllamaGenerator | None:
    from docai.config import get_settings

    s = get_settings()
    if not s.local_llm_model:
        return None
    return OllamaGenerator(
        s.local_llm_url,
        s.local_llm_model,
        max_tokens=s.local_llm_max_tokens,
        num_ctx=s.local_llm_num_ctx,
        max_source_chars=s.local_llm_max_source_chars,
        timeout_s=s.local_llm_timeout_s,
    )


def get_local_generator() -> Generator | None:
    """The local generator if its server is up with the model pulled, else None."""
    g = _ollama()
    return g if g is not None and g.available() else None
