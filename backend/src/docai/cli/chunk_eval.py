"""Compare chunkers on the eval questions: answerable-from-one-chunk rate.

docker compose exec api docai-chunk-eval                 # data/eval/questions.json
docker compose exec api docai-chunk-eval --questions other.json
"""

import argparse
import json
import sys
from pathlib import Path

from docai.chunking.evaluation import EvalQuestion, evaluate
from docai.chunking.models import ChunkSet
from docai.config import get_settings
from docai.documents.store import DocumentStore


def _load_sets(store: DocumentStore, doc_ids: set[str], baseline: bool) -> dict[str, ChunkSet]:
    sets = {}
    for doc_id in doc_ids:
        path = store.chunks_baseline_path(doc_id) if baseline else store.chunks_path(doc_id)
        if path.exists():
            sets[doc_id] = ChunkSet.model_validate_json(path.read_text("utf-8"))
    return sets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", type=Path, default=Path("data/eval/questions.json"))
    args = ap.parse_args()
    if not args.questions.exists():
        print(f"✗ No question file at {args.questions}", file=sys.stderr)
        return 1

    questions = [EvalQuestion.model_validate(q) for q in json.loads(args.questions.read_text())]
    store = DocumentStore(get_settings().data_dir)
    doc_ids = {q.doc_id for q in questions}
    ours = evaluate(questions, _load_sets(store, doc_ids, baseline=False))
    base = evaluate(questions, _load_sets(store, doc_ids, baseline=True))

    width = max(len(q.id) for q in questions)
    print(f"{'question':<{width}}  ours  baseline")
    for o, b in zip(ours, base, strict=True):
        mark = lambda r: f"✓ #{r.chunk_seq:<3}" if r.answerable else "✗     "  # noqa: E731
        print(f"{o.id:<{width}}  {mark(o)} {mark(b)}  {o.question}")
    n = len(questions)
    so, sb = sum(r.answerable for r in ours), sum(r.answerable for r in base)
    print(f"\nanswerable from one chunk:  ours {so}/{n} ({so / n:.0%})", end="")
    print(f"   baseline {sb}/{n} ({sb / n:.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
