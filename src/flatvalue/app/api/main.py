"""FastAPI application: ``/predict``, ``/health``, ``/model-info``.

Contains no ML logic - it delegates to a ``ModelLoader``.

Status: "hello world" for Docker Compose (T05); the model endpoints and the
loader arrive in T12.
"""

import os

from fastapi import FastAPI

from flatvalue import __version__

app = FastAPI(title="FlatValue PL API", version=__version__)


@app.get("/")
def root() -> dict[str, str]:
    """Say hello and show which MLflow server the API is configured to use.

    Returns:
        dict[str, str]: service name, package version and MLflow tracking URI.
    """
    return {
        "service": "flatvalue-api",
        "version": __version__,
        "mlflow_tracking_uri": os.environ.get("MLFLOW_TRACKING_URI", ""),
    }


@app.get("/health")
def health() -> dict[str, str | bool]:
    """Liveness probe used by the Docker Compose healthcheck.

    Returns:
        dict[str, str | bool]: ``status`` and whether a model is loaded
        (always ``False`` until T12).
    """
    return {"status": "ok", "model_loaded": False}
