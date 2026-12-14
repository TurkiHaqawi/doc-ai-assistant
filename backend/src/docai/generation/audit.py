"""Local, append-only record of every request that sent document text off the machine.

One JSON line per LLM call: when, which model, the question, which chunks of which
documents and how many characters. Chunk TEXT is not copied here (it already lives
in data/processed); the log answers "what left, and when", not "what did it say".
Lives under data/ (gitignored), next to the documents it describes.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from docai.documents.models import utcnow


class AuditLog:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def record(self, **fields: Any) -> None:
        line = json.dumps({"ts": utcnow().isoformat(), **fields}, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def tail(self, n: int = 50) -> list[dict[str, Any]]:
        return list(reversed(self.entries()[-n:]))

    def entries(self) -> list[dict[str, Any]]:
        """Every request, oldest first."""
        if not self.path.exists():
            return []
        return [json.loads(ln) for ln in self.path.read_text("utf-8").splitlines() if ln.strip()]


def exposure(
    entries: list[dict[str, Any]], chunk_ids: dict[str, set[str]]
) -> dict[str, dict[str, Any]]:
    """Per document: how much of it has ever been sent to a cloud model.

    `chunk_ids` maps doc_id -> the ids of its CURRENT chunks. A sent chunk counts once,
    however often it was sent. After a re-chunk the ids change, so older sends no longer
    match: the share then starts again from zero (`requests` still counts them).
    Failed calls count too: the passages were transmitted even if no answer came back.
    """
    out: dict[str, dict[str, Any]] = {}
    for e in entries:
        sent = set(e.get("chunk_ids", []))
        for d in e.get("doc_ids", []):
            x = out.setdefault(d, {"requests": 0, "sent": set(), "last_sent": None})
            x["requests"] += 1
            x["sent"] |= sent & chunk_ids.get(d, set())
            x["last_sent"] = max(x["last_sent"] or "", e["ts"])
    return {
        d: {
            "requests": x["requests"],
            "sent_chunks": len(x["sent"]),
            "total_chunks": len(chunk_ids.get(d, ())),
            "last_sent": x["last_sent"],
        }
        for d, x in out.items()
    }
