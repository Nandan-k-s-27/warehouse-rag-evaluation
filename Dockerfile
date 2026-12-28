# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.14.0-python3.12-trixie-slim@sha256:fd279291e8bc9a27f105c097ecb4827625ef874b142a214bad13304dbeaaab91 AS dependencies
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --all-extras --no-install-project

FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
RUN useradd --uid 10001 --create-home app && mkdir -p /app/.models && chown app /app/.models
WORKDIR /app
# The large layer. It changes only with uv.lock, so a change of the code rebuilds in seconds.
COPY --from=dependencies /app/.venv .venv
COPY gold gold
COPY corpus corpus
COPY src src
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/tmp/huggingface
USER app
EXPOSE 8000
CMD ["python", "-m", "answers.cli", "serve", "--host", "0.0.0.0"]
