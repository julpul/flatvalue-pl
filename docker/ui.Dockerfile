# syntax=docker/dockerfile:1
# Streamlit UI (T05: hello world; T13/T16: form and SHAP chart).
# Talks to the API over HTTP only, so it does not install the ML stack.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY pyproject.toml uv.lock ./
# The `ui` extra plus pydantic (the UI reuses the API schemas from T03),
# at the versions pinned in uv.lock.
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.2,source=/uv,target=/usr/local/bin/uv \
    uv export --frozen --no-dev --all-extras --no-emit-project --no-hashes \
        -o /tmp/lock.txt \
    && uv pip install --constraint /tmp/lock.txt streamlit requests plotly pydantic \
    && rm /tmp/lock.txt

COPY src ./src
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8501
CMD ["streamlit", "run", "src/flatvalue/app/ui/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
