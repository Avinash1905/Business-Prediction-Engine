# syntax=docker/dockerfile:1.6
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src

RUN python -m pip install --upgrade pip && \
    python -m pip wheel --wheel-dir /wheels ".[api]" || \
    python -m pip wheel --wheel-dir /wheels .

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BPE_ENV=production \
    PORT=8000

RUN groupadd --system bpe && useradd --system --gid bpe --create-home bpe

WORKDIR /app
COPY --from=builder /wheels /wheels
COPY src ./src
RUN python -m pip install --no-cache-dir --no-index --find-links=/wheels bpe || true && \
    rm -rf /wheels

USER bpe
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "bpe.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
