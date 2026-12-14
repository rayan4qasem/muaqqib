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
RUN uv sync --locked --no-dev --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev

# ---- runtime: no uv, no build tooling, non-root ----
FROM python:3.12-slim AS runtime

RUN useradd --create-home --uid 10001 muaqqib
WORKDIR /app
COPY --from=build --chown=muaqqib:muaqqib /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER muaqqib

# The CLI arrives in Phase 5; until then the image proves the package installs, imports
# and ships its versioned prompt files.
CMD ["python", "-c", "import muaqqib; from muaqqib.agent.prompts import load_prompt; print(f'muaqqib {muaqqib.__version__}', load_prompt('extract').ref)"]
