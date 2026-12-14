# Development image for the DocAI backend: used by both the `api` and `worker` services.
FROM python:3.11.18-slim

# Pinned uv binary copied from its official image (no pip install needed).
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    # ML model weights (Docling layout/table models, EasyOCR) are downloaded here
    # at first use. Compose mounts a named volume on /models so they survive rebuilds.
    HF_HOME=/models/huggingface \
    DOCAI_MODELS_DIR=/models

# --- Layer 1: dependencies only --------------------------------------------
# Only the manifests are copied, so this (slow) layer is rebuilt only when
# dependencies change - not on every code edit.
# The cache mount keeps uv's download cache OUT of the image (it was ~1.3 GB)
# while still reusing it across builds.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# --- Layer 2: our own package ------------------------------------------------
# Installed in editable mode, so the bind-mounted /app/src is what actually runs.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen

EXPOSE 8000
CMD ["uvicorn", "docai.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "/app/src"]
