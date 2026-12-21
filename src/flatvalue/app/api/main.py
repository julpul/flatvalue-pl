"""FastAPI application: /predict, /health and /model-info (T12).

The endpoints hold no ML logic: everything model-related happens behind
:mod:`flatvalue.app.api.model_loader`, selected with an environment variable.
"""

import os
import uuid

from fastapi import FastAPI, HTTPException

from flatvalue import __version__
from flatvalue.app.api.model_loader import get_loader
from flatvalue.app.api.prediction_log import get_prediction_log
from flatvalue.app.api.schemas import (
    ApartmentFeatures,
    FeatureContribution,
    HealthResponse,
    ModelInfo,
    PredictionResponse,
)

app = FastAPI(title="FlatValue PL API", version=__version__)


@app.get("/")
def root() -> dict[str, str]:
    """Say hello and show which MLflow server the API is configured to use."""
    return {
        "service": "flatvalue-api",
        "version": __version__,
        "mlflow_tracking_uri": os.environ.get("MLFLOW_TRACKING_URI", ""),
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness probe used by the Docker Compose healthcheck."""
    return HealthResponse(status="ok", model_loaded=get_loader().is_ready())


@app.post("/predict", response_model=PredictionResponse)
def predict(features: ApartmentFeatures) -> PredictionResponse:
    """Price one apartment; input outside the data contract gets a 422.

    The answer carries a ``request_id`` and is written to the prediction log
    (T17); a broken log never fails the prediction itself.
    """
    request_id = uuid.uuid4().hex
    try:
        prediction = get_loader().predict(features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    log = get_prediction_log()
    if log is not None:
        log.log(request_id=request_id, features=features, prediction=prediction)
    return PredictionResponse(
        request_id=request_id,
        price_pln=prediction.price_pln,
        model_version=prediction.model_version,
        data_version=prediction.data_version,
        base_price_pln=prediction.base_price_pln,
        contributions=[
            FeatureContribution(feature=name, value=value)
            for name, value in prediction.contributions
        ],
    )


@app.get("/model-info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    """Which model answers, under which alias, trained on which data version."""
    return get_loader().model_info()
