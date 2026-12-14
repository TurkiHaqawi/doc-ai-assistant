"""Parse a single file from the command line - for debugging the parser without the UI.

docker compose exec worker docai-parse /app/data/raw/<doc_id>/source.pdf --ocr auto
docker compose exec worker docai-parse some.pdf --ocr force --show 40 --markdown
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from docai.documents.models import Element


def _fmt(el: Element) -> str:
    where = f"p{el.page}" if el.page else "  -"
    flag = " [furniture]" if el.layer == "furniture" else ""
    flag += " [in-picture]" if el.inside_picture else ""
    if el.table is not None:
        body = f"<table {len(el.table)}x{len(el.table[0]) if el.table else 0}>"
    else:
        body = repr(el.text[:100])
    return f"{where:>4} {el.label:<15} {body}{flag}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Parse one document with Docling and summarize it.")
    ap.add_argument("path", type=Path)
    ap.add_argument("--ocr", choices=["auto", "force", "off"], default="auto")
    ap.add_argument("--show", type=int, default=30, help="number of elements to print")
    ap.add_argument("--markdown", action="store_true", help="print the markdown export")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"✗ No such file: {args.path}", file=sys.stderr)
        return 1

    logging.basicConfig(level=logging.WARNING)
    from docai.parsing.pipeline import parse_file  # heavy import

    out = parse_file(
        args.path,
        doc_id="cli",
        ocr_mode=args.ocr,
        on_progress=lambda d, t: print(f"  page {d}/{t}", file=sys.stderr),
    )
    els = out.parsed.elements
    print(
        f"✓ {args.path.name}: {len(out.parsed.pages)} pages, {len(els)} elements "
        f"in {out.seconds:.1f}s (ocr={args.ocr})"
    )
    print("  labels:", dict(Counter(e.label for e in els).most_common()))
    for w in out.warnings:
        print("  ⚠", w)
    print()
    for el in els[: args.show]:
        print(_fmt(el))
    if args.markdown:
        print("\n" + out.document.export_to_markdown(image_placeholder=""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
