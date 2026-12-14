# syntax=docker/dockerfile:1

# ---- build: resolve the locked environment with uv ----
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first so they cache independently of source changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra langfuse --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --extra langfuse

# ---- runtime: no uv, no build tooling, non-root ----
FROM python:3.12-slim AS runtime

# Tesseract (Arabic) and Poppler let scans and PDFs run without an API key.
RUN apt-get update -q \
    && apt-get install -y -q --no-install-recommends \
        tesseract-ocr tesseract-ocr-ara poppler-utils \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 muaqqib \
    && mkdir -p /app/data && chown muaqqib:muaqqib /app/data
WORKDIR /app
COPY --from=build --chown=muaqqib:muaqqib /app /app
COPY --chown=muaqqib:muaqqib examples ./examples

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MUAQQIB_DB_PATH=/app/data/muaqqib.sqlite3

USER muaqqib
# Runs and deadlines; mount a volume here to keep them between containers.
VOLUME ["/app/data"]

# docker run --rm muaqqib process examples/sample_letter.pdf --rules
# docker run --rm -v "$PWD:/in:ro" muaqqib process /in/letter.txt --rules
# docker run --rm -i muaqqib mcp
# docker run --rm -p 8000:8000 -e MUAQQIB_API_TOKEN=... muaqqib api --host 0.0.0.0
# Without arguments it prints the help.
ENTRYPOINT ["muaqqib"]
CMD ["--help"]
