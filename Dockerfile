# syntax=docker/dockerfile:1

# Multi-stage so the runtime image doesn't carry uv, pip caches, or build tooling --
# only the synced venv and the source it points at (er_sim is installed editable;
# see the second RUN below). CPU-only torch (sbi's heaviest transitive dependency)
# comes for free from pyproject.toml's own `[tool.uv.index]`/`[tool.uv.sources]`
# override -- nothing Docker-specific is needed for that.

FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim AS builder
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Sync dependencies before copying source, so an unrelated src/ change doesn't
# bust this layer -- it's the slow one (sbi pulls in CPU-only torch).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev

# er_sim is installed editable (hatchling + `uv sync`'s default for the current
# project), so the venv only ever references this absolute path -- the runtime
# stage below copies src/ to this same /app/src for that reason.
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

FROM python:3.14-slim-bookworm AS runtime
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH"

RUN groupadd --system er-sim && useradd --system --gid er-sim --create-home er-sim

COPY --from=builder /app/.venv .venv
COPY src/ src/
COPY configs/ configs/

RUN chown -R er-sim:er-sim /app
USER er-sim

ENTRYPOINT ["er-sim"]
CMD ["--help"]

# The `dashboard` subcommand shells out to `streamlit run` itself (see cli.py) --
# just publish the configured port and pass that subcommand through:
#   docker run -p 8501:8501 <image> dashboard
