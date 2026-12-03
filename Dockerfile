# Multi-stage pinned Python 3.12 container for 100% offline VigilVoice execution
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY src/ src/
COPY policies/ policies/
RUN uv sync --frozen


FROM python:3.12-slim AS runtime

RUN groupadd -r -g 1000 appuser \
    && useradd -r -u 1000 -g appuser -m appuser

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml uv.lock README.md ./
COPY policies/ policies/
COPY src/ src/
COPY tests/ tests/

RUN mkdir -p /app/artifacts && chown -R appuser:appuser /app

USER appuser

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

EXPOSE 8000

CMD ["python", "-m", "voice_guard.cli", "run"]
