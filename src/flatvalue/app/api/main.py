"""FastAPI application; the model endpoints arrive in T12."""

import os

from fastapi import FastAPI

from flatvalue import __version__

app = FastAPI(title="FlatValue PL API", version=__version__)


@app.get("/")
def root() -> dict[str, str]:
    """Say hello and show which MLflow server the API is configured to use."""
    return {
        "service": "flatvalue-api",
        "version": __version__,
        "mlflow_tracking_uri": os.environ.get("MLFLOW_TRACKING_URI", ""),
    }


@app.get("/health")
def health() -> dict[str, str | bool]:
    """Liveness probe used by the Docker Compose healthcheck."""
    return {"status": "ok", "model_loaded": False}
