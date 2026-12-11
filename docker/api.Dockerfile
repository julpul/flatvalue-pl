# syntax=docker/dockerfile:1
# FastAPI service (T05: hello world; T12: /predict, /health, /model-info).
FROM python:3.11-slim

# LightGBM needs OpenMP at import time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY pyproject.toml uv.lock ./
# Only what the API process imports, at the versions pinned in uv.lock:
# web stack, MLflow (model loading), LightGBM + SHAP (prediction and /explain).
# Training-only packages (optuna, evidently, pandera, kaggle) stay out, which
# keeps the image under the 1.5 GB limit.
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.2,source=/uv,target=/usr/local/bin/uv \
    uv export --frozen --no-dev --no-emit-project --no-hashes -o /tmp/lock.txt \
    && uv pip install --constraint /tmp/lock.txt \
        fastapi "uvicorn[standard]" pydantic pyyaml python-dotenv \
        mlflow lightgbm shap pandas numpy scikit-learn \
    && rm /tmp/lock.txt

COPY src ./src
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
CMD ["uvicorn", "flatvalue.app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
