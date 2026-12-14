"""Connectivity smoke test for Qdrant.

Run inside the container:  docker compose exec api docai-check-qdrant
Exit code 0 = reachable, 1 = not reachable (usable in scripts/CI).
"""

import sys

from docai.config import get_settings
from docai.qdrant import make_sync_client


def main() -> int:
    settings = get_settings()
    client = make_sync_client(settings)
    try:
        info = client.info()
        collections = [c.name for c in client.get_collections().collections]
    except Exception as exc:
        print(f"✗ Cannot reach Qdrant at {settings.qdrant_url}: {exc!r}", file=sys.stderr)
        return 1
    finally:
        client.close()

    print(f"✓ Qdrant {info.version} reachable at {settings.qdrant_url}")
    print(f"  collections: {collections or '(none yet)'}")
    print(f"  configured collection: {settings.collection_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
