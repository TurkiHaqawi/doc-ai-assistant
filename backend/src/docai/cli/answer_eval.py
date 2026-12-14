"""End-to-end answer evaluation: retrieval + rerank + generation + both gates.

docker compose exec api docai-answer-eval --dry-run          # what WOULD be sent; free
docker compose exec api docai-answer-eval -v \\
    --questions data/eval/questions.json data/eval/questions_paraphrase.json \\
    data/eval/questions_gcp.json --unanswerable data/eval/questions_unanswerable.json

--provider local answers every question with the local model (nothing leaves the
machine, so all documents are evaluated); auto (default) mirrors the API's routing.

Every non-dry run calls the LLM once per question that passes gate 1 and routing:
it costs money and sends the chunks of cloud-allowed documents (each call is also
written to the local audit log). Questions whose evidence is local-only are reported
as "local-only", not scored - consent is respected by the eval too.

Metrics
  answerable:   cites-gold  = the answer cites at least one chunk that contains the fact
                value-ok    = every number of the expected fact appears in the answer
                false-abst  = abstained although a gold chunk was retrieved
                WRONG       = answered without citing any gold chunk (the number to drive to 0)
  unanswerable: abstained   = said "not found" (good)
                WRONG       = answered anyway
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from docai.chunking.evaluation import EvalQuestion, normalize
from docai.chunking.models import ChunkSet
from docai.config import get_settings
from docai.documents.store import DocumentStore
from docai.generation.answer import answer_question
from docai.generation.audit import AuditLog
from docai.generation.models import Answer, Draft, Segment, Source
from docai.generation.numbers import numbers
from docai.generation.prompt import NOT_FOUND
from docai.generation.providers import get_generator, get_local_generator
from docai.indexing.embedder import get_embedder
from docai.indexing.sparse import BM25
from docai.qdrant import make_sync_client
from docai.retrieval.evaluation import gold_chunk_ids
from docai.retrieval.reranker import get_reranker
from docai.retrieval.search import SearchParams, rerank, search_sync

# USD per million tokens (input, output), for the cost estimate only.
PRICES = {"claude-opus-5-5": (4.0, 20.0)}


class DryRun:
    """Routes like the real thing, records what would be sent, never calls out."""

    provider, model, cloud = "dry-run", "dry-run", True
    max_source_chars = None

    def __init__(self):
        self.sent: list[Source] = []

    def generate(self, question: str, sources: list[Source]) -> Draft:
        self.sent = sources
        return Draft(segments=[Segment(text=NOT_FOUND)], stop_reason="end_turn", model=self.model)


def expected_numbers(q: EvalQuestion, gold_texts: list[str]) -> set:
    """Numbers of the first must_contain alternative that a gold chunk satisfies."""
    for alt in q.must_contain:
        if any(all(normalize(s) in normalize(t) for s in alt) for t in gold_texts):
            return {v for s in alt for v in numbers(s)}
    return set()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", type=Path, nargs="+", default=[Path("data/eval/questions.json")])
    ap.add_argument("--unanswerable", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="show what would be sent; no LLM")
    ap.add_argument("--provider", choices=["auto", "cloud", "local"], default="auto")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    settings = get_settings()
    store = DocumentStore(settings.data_dir)
    questions = []
    for path in args.questions:
        questions += [EvalQuestion.model_validate(q) for q in json.loads(path.read_text())]
    unanswerable = json.loads(args.unanswerable.read_text()) if args.unanswerable else []
    chunks = {}
    for doc_id in {q.doc_id for q in questions}:
        if (p := store.chunks_path(doc_id)).exists():
            chunks[doc_id] = ChunkSet.model_validate_json(p.read_text("utf-8")).chunks

    allowed = store.cloud_allowed_ids()
    names = {m.doc_id: m.filename for m in store.list()}
    print("Cloud-allowed documents:", ", ".join(names[d] for d in allowed) or "none")
    cloud = None if args.dry_run or args.provider == "local" else get_generator()
    local = None if args.dry_run or args.provider == "cloud" else get_local_generator()
    generator, fallback = (local, None) if args.provider == "local" else (cloud, local)
    if not args.dry_run and generator is None and fallback is None:
        print("✗ No LLM available for --provider", args.provider, file=sys.stderr)
        return 1
    print("Models:", ", ".join(f"{g.provider}/{g.model}" for g in (cloud, local) if g) or "-")
    audit = None if args.dry_run else AuditLog(settings.data_dir / "audit" / "llm_requests.jsonl")

    client = make_sync_client(settings, timeout=30)
    embedder, reranker = get_embedder(), get_reranker()
    bm25 = BM25(k1=settings.bm25_k1, b=settings.bm25_b, avg_len=settings.bm25_avg_len)
    params = SearchParams(
        limit=settings.rerank_candidates,
        prefetch=max(settings.search_prefetch, settings.rerank_candidates),
        rrf_k=settings.rrf_k,
    )

    def run(question: str) -> tuple[Answer, list[Source]]:
        dense, sparse = embedder.embed_query(question), bm25.query(question)
        hits = search_sync(client, settings.collection_name, dense, sparse, "hybrid", params)
        hits = rerank(question, hits, reranker, settings.answer_context_chunks)
        gen = DryRun() if args.dry_run else generator
        a = answer_question(
            question,
            hits,
            allowed=allowed,
            generator=gen,
            local=None if args.dry_run else fallback,
            settings=settings,
            audit=audit,
        )
        return a, (gen.sent if args.dry_run else a.sources)

    tally: dict[str, Counter] = {"answerable": Counter(), "unanswerable": Counter()}
    tokens_in = tokens_out = chars_sent = calls = 0
    local_calls, local_ms = 0, 0.0
    rows = [(q, True) for q in questions] + [
        (EvalQuestion(id=u["id"], question=u["question"], doc_id="", must_contain=[]), False)
        for u in unanswerable
    ]
    width = max(len(q.id) for q, _ in rows)
    for q, answerable in rows:
        a, sent = run(q.question)
        t = tally["answerable" if answerable else "unanswerable"]
        if sent and (args.dry_run or a.sent_to_cloud):
            calls += 1
            chars_sent += sum(len(s.text) for s in sent)
            if a.usage:
                tokens_in += a.usage.input_tokens
                tokens_out += a.usage.output_tokens
        elif sent:
            local_calls += 1
            local_ms += (a.timings or {}).get("generate_ms", 0.0)

        if a.reason == "local_only":
            verdict = "local-only"
        elif args.dry_run:
            verdict = f"would send {len(sent)}" if sent else f"abstain:{a.reason}"
        elif not answerable:
            verdict = "abstained" if a.status == "abstained" else "WRONG"
        else:
            gold = gold_chunk_ids(q, chunks.get(q.doc_id, []))
            cited = {c.chunk_id for s in a.segments for c in s.citations}
            retrieved_gold = bool(gold & {s.chunk_id for s in a.sources})
            if a.status == "abstained":
                verdict = "false-abst" if retrieved_gold else f"abstain:{a.reason}"
            elif cited & gold:
                gold_texts = [c.embed_text for c in chunks[q.doc_id] if c.chunk_id in gold]
                want = expected_numbers(q, gold_texts)
                got = set(numbers(a.text))
                verdict = "cites-gold" + ("" if want <= got else " value-MISSING")
            else:
                verdict = "WRONG"
        t[verdict] += 1
        if args.verbose:
            line = a.text.replace("\n", " ")[:90] if a.segments else (a.reason or "")
            who = {"anthropic": "☁", "ollama": "⌂"}.get(a.provider or "", " ")
            print(f"{q.id:<{width}} {who} {verdict:<22} {line}")

    for kind, t in tally.items():
        if t:
            total = sum(t.values())
            print(f"\n{kind} ({total})")
            for verdict, n in t.most_common():
                print(f"  {verdict:<22} {n:>3}  {n / total:>4.0%}")
    print(f"\nCloud LLM calls: {calls}, document characters sent: {chars_sent:,}")
    if local_calls:
        print(f"Local LLM calls: {local_calls}, mean {local_ms / local_calls / 1000:.1f} s each")
    if calls and not args.dry_run:
        price = PRICES.get(settings.llm_model)
        cost = f" ≈ ${(tokens_in * price[0] + tokens_out * price[1]) / 1e6:.2f}" if price else ""
        print(f"Tokens: {tokens_in:,} in / {tokens_out:,} out{cost}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
