# syntax=docker/dockerfile:1
# MLflow tracking server + Model Registry (T05).
# SQLite backend and artifacts live in /mlflow, mounted as a named volume.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    MLFLOW_HOME=/mlflow

WORKDIR /app
COPY pyproject.toml uv.lock ./
# Only MLflow, at the version pinned in uv.lock; its own dependencies are
# constrained to the lock as well, so the server matches the training client.
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.2,source=/uv,target=/usr/local/bin/uv \
    uv export --frozen --no-dev --no-emit-project --no-hashes -o /tmp/lock.txt \
    && uv pip install --constraint /tmp/lock.txt mlflow \
    && rm /tmp/lock.txt

RUN useradd --create-home --uid 1000 app \
    && mkdir -p "$MLFLOW_HOME" \
    && chown app "$MLFLOW_HOME"
USER app

EXPOSE 5000
CMD exec mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri "sqlite:///${MLFLOW_HOME}/mlflow.db" \
    --artifacts-destination "${MLFLOW_HOME}/artifacts" \
    --allowed-hosts "${MLFLOW_ALLOWED_HOSTS:-mlflow,mlflow:5000,localhost,localhost:*,127.0.0.1,127.0.0.1:*}" \
    --workers 1
