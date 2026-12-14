"""Grounded answering: gate 1 -> consent routing -> generation -> gate 2.

    reranked hits ──► GATE 1 ──► ROUTE ──► LLM ──► GATE 2 ──► answered / partial
                        │          │        │         │
                        ▼          ▼        ▼         ▼
                     abstain    abstain  abstain   abstain (draft kept for inspection)
                  (no_results, (local_only) (refusal, (not_in_sources, uncited,
                low_relevance)            llm_error)  unsupported_numbers)

Fail closed everywhere: when in doubt the assistant says "not found" and shows the
closest chunks, because for a bill a fluent wrong amount is worse than no answer.

Gate 1 and routing run BEFORE any network call: an abstention there costs nothing
and sends nothing.

Routing, per question:
  * best passage in a cloud-allowed document + cloud model configured -> cloud model,
    sent ONLY cloud-allowed passages (others are listed as withheld -> "partial");
  * otherwise, local model running -> local model, which may read everything;
  * otherwise abstain "local_only" (cloud configured) or "no_provider".
"""

from __future__ import annotations

import re
import time

from docai.config import Settings
from docai.generation.audit import AuditLog
from docai.generation.models import AbstainReason, Answer, Draft, Source, Withheld
from docai.generation.numbers import unsupported
from docai.generation.prompt import NOT_FOUND
from docai.generation.providers import GenerationError, Generator
from docai.retrieval.search import SearchHit

_ARABIC = re.compile(r"[؀-ۿ]")

_MESSAGES: dict[AbstainReason, tuple[str, str]] = {
    "no_results": (
        "Nothing in your indexed documents matches this question.",
        "لا يوجد في مستنداتك ما يطابق هذا السؤال.",
    ),
    "low_relevance": (
        "Not found in your documents: even the closest passages look unrelated.",
        "لم يتم العثور على إجابة: أقرب المقاطع لا تبدو ذات صلة.",
    ),
    "local_only": (
        "The most relevant passages are in local-only documents, which are never sent "
        "to the cloud model, and the local model is not running. Allow the document to "
        "be sent, start the local model, or check the passages below.",
        "أهم المقاطع موجودة في مستندات محلية فقط ولا تُرسل إلى النموذج السحابي، "
        "والنموذج المحلي غير مُشغّل. اسمح بإرسال المستند أو شغّل النموذج المحلي "
        "أو راجع المقاطع أدناه.",
    ),
    "no_provider": (
        "No language model is available (set ANTHROPIC_API_KEY or start the local model).",
        "لا يوجد نموذج لغوي متاح (اضبط ANTHROPIC_API_KEY أو شغّل النموذج المحلي).",
    ),
    "not_in_sources": (
        "Not found in your documents: the retrieved passages do not answer this.",
        "لم يتم العثور على إجابة في مستنداتك: المقاطع المسترجعة لا تجيب عن السؤال.",
    ),
    "uncited": (
        "The model answered without citing any passage, so the answer was withheld.",
        "أجاب النموذج دون الاستشهاد بأي مقطع، لذلك تم حجب الإجابة.",
    ),
    "unsupported_numbers": (
        "The draft answer contained numbers that appear in none of the cited passages, "
        "so it was withheld.",
        "احتوت الإجابة على أرقام غير موجودة في المقاطع المستشهد بها، لذلك تم حجبها.",
    ),
    "refusal": (
        "The model declined to answer this question.",
        "رفض النموذج الإجابة عن هذا السؤال.",
    ),
    "llm_error": ("The language model could not be reached.", "تعذر الوصول إلى النموذج اللغوي."),
}


def message(reason: AbstainReason, question: str) -> str:
    en, ar = _MESSAGES[reason]
    return ar if _ARABIC.search(question) else en


def to_source(n: int, h: SearchHit) -> Source:
    return Source(
        n=n,
        chunk_id=h.chunk_id,
        doc_id=h.doc_id,
        filename=h.filename,
        seq=h.seq,
        type=h.type,
        section_path=h.section_path,
        text=h.text,
        pages=h.pages,
        regions=h.regions,
        lang=h.lang,
        rerank_score=h.rerank_score,
    )


def withheld_summary(
    hits: list[SearchHit], allowed: set[str], margin: float = 1.0, min_score: float = 0.0
) -> list[Withheld]:
    sent_scores = [
        h.rerank_score for h in hits if h.doc_id in allowed and h.rerank_score is not None
    ]
    bar = max(max(sent_scores) - margin, min_score) if sent_scores else None
    out: dict[str, Withheld] = {}
    for rank, h in enumerate(hits, start=1):
        if h.doc_id in allowed:
            continue
        w = out.setdefault(
            h.doc_id,
            Withheld(
                doc_id=h.doc_id,
                filename=h.filename,
                chunks=0,
                best_rank=rank,
                best_score=h.rerank_score,
            ),
        )
        w.chunks += 1
        if bar is not None and h.rerank_score is not None and h.rerank_score >= bar:
            w.relevant = True
    return list(out.values())


def verify(question: str, draft: Draft, base: Answer) -> Answer:
    """Gate 2: decide whether the draft may be shown."""
    a = base.model_copy(update={"model": draft.model, "usage": draft.usage})
    text = "".join(s.text for s in draft.segments).strip()

    def abstain(reason: AbstainReason, **extra) -> Answer:
        return a.model_copy(
            update={"status": "abstained", "reason": reason, "message": message(reason, question)}
            | extra
        )

    if draft.stop_reason == "refusal":
        return abstain("refusal")
    if draft.stop_reason == "max_tokens":
        return abstain("llm_error", message="The answer was cut off (max_tokens).")
    if not text or text.startswith(NOT_FOUND):
        return abstain("not_in_sources")
    citations = [c for s in draft.segments for c in s.citations]
    if not citations:
        return abstain("uncited", rejected_draft=draft.segments)
    bad = unsupported(text, [c.cited_text for c in citations], question)
    if bad:
        return abstain(
            "unsupported_numbers", rejected_draft=draft.segments, unsupported_numbers=bad
        )

    if relevant := [w for w in a.withheld if w.relevant]:
        names = ", ".join(w.filename for w in relevant)
        return a.model_copy(
            update={
                "status": "partial",
                "segments": draft.segments,
                "message": f"Relevant passages from local-only documents were not used ({names}); "
                "the answer may be incomplete.",
            }
        )
    return a.model_copy(update={"status": "answered", "segments": draft.segments})


def answer_question(
    question: str,
    hits: list[SearchHit],
    *,
    allowed: set[str],
    generator: Generator | None,
    settings: Settings,
    audit: AuditLog | None = None,
    local: Generator | None = None,
) -> Answer:
    """`hits` must be reranked (best first). `allowed` = doc_ids cleared for the cloud.

    `generator` is the preferred model (cloud or local); `local` is the fallback for
    questions whose evidence may not leave the machine.
    """
    context = hits[: settings.answer_context_chunks]
    base = Answer(question=question, status="abstained")

    def abstain(reason: AbstainReason, **extra) -> Answer:
        return base.model_copy(
            update={"reason": reason, "message": message(reason, question)} | extra
        )

    # ---- gate 1: is there anything worth asking about? -------------------------
    if not context:
        return abstain("no_results")
    top = context[0].rerank_score
    if top is not None and top < settings.answer_min_rerank_score:
        return abstain("low_relevance")
    if generator is None and local is None:
        return abstain("no_provider")

    # ---- route: only cleared chunks may reach a cloud model ---------------------
    def summary() -> list[Withheld]:
        return withheld_summary(
            context, allowed, settings.answer_withheld_margin, settings.answer_withheld_min_score
        )

    withheld: list[Withheld] = []
    send = context
    if generator is not None and not generator.cloud:
        use = generator
    # The single best passage must be cleared: answering from the rest would mean
    # answering without the strongest evidence.
    elif generator is not None and context[0].doc_id in allowed:
        use, withheld = generator, summary()
        send = [h for h in context if h.doc_id in allowed]
    elif local is not None:
        use = local  # private evidence: answer on this machine instead
    else:
        return abstain("local_only", withheld=summary())

    # Data minimisation: drop passages the reranker rates far below the best one.
    if top is not None:
        bar = top - settings.answer_context_margin
        send = [h for h in send if h.rerank_score is None or h.rerank_score >= bar]
    # A small context window: keep the strongest passages that fit (at least one).
    if use.max_source_chars:
        kept, total = [], 0
        for h in send:
            if kept and total + len(h.text) > use.max_source_chars:
                break
            kept.append(h)
            total += len(h.text)
        send = kept
    base.withheld = withheld
    base.sources = [to_source(i + 1, h) for i, h in enumerate(send)]
    base.sent_to_cloud = use.cloud
    base.provider = use.provider

    # ---- generate ---------------------------------------------------------------
    t = time.perf_counter()
    try:
        draft = use.generate(question, base.sources)
    except GenerationError as e:
        draft = None
        error = e.user_message
    generate_ms = round((time.perf_counter() - t) * 1000, 1)
    if audit is not None and use.cloud:
        audit.record(
            provider=use.provider,
            model=use.model,
            question=question,
            doc_ids=sorted({s.doc_id for s in base.sources}),
            chunk_ids=[s.chunk_id for s in base.sources],
            chars_sent=sum(len(s.text) for s in base.sources) + len(question),
            ok=draft is not None,
            request_id=draft.request_id if draft else None,
            input_tokens=draft.usage.input_tokens if draft else None,
            output_tokens=draft.usage.output_tokens if draft else None,
        )
    base.timings = {"generate_ms": generate_ms}
    if draft is None:
        return abstain("llm_error", message=error)

    # ---- gate 2 -------------------------------------------------------------------
    return verify(question, draft, base)
