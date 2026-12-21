"""Tests of the prediction log (T17): JSONL round trip and API integration."""

import json
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from flatvalue.app.api import main as api_main
from flatvalue.app.api.model_loader import STUB_PRICE_PLN, Prediction
from flatvalue.app.api.prediction_log import (
    DEFAULT_LOG_PATH,
    JsonlPredictionLog,
    get_prediction_log,
)
from flatvalue.app.api.schemas import ApartmentFeatures

VALID_REQUEST = {
    "city": "krakow",
    "square_meters": 52.0,
    "rooms": 3,
    "floor": 4,
    "floor_count": 10,
    "build_year": 1975,
    "centre_distance": 2.5,
    "school_distance": 0.7,
    "clinic_distance": 1.2,
    "post_office_distance": 0.4,
    "kindergarten_distance": 0.5,
    "restaurant_distance": 0.3,
    "college_distance": 3.1,
    "pharmacy_distance": 0.8,
    "has_parking_space": True,
    "has_balcony": False,
    "has_elevator": True,
}


def sample_prediction() -> Prediction:
    """One Prediction as the loaders return it."""
    return Prediction(price_pln=750_000.0, model_version="stub", data_version="stub")


@pytest.fixture
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "predictions.jsonl"


def test_jsonl_round_trip(log_path: Path) -> None:
    log = JsonlPredictionLog(log_path)
    features = ApartmentFeatures.model_validate(VALID_REQUEST)
    log.log(request_id="first", features=features, prediction=sample_prediction())
    log.log(
        request_id="second",
        features=features,
        prediction=Prediction(
            price_pln=1.0, model_version="9", data_version="abc", base_price_pln=0.5
        ),
    )

    records = log.read_all()
    assert [record.request_id for record in records] == ["first", "second"]
    assert records[0].price_pln == 750_000.0
    assert records[0].model_version == "stub"
    assert records[0].data_version == "stub"
    assert records[0].input == VALID_REQUEST
    assert datetime.fromisoformat(records[0].timestamp)


def test_log_file_is_one_json_per_line(log_path: Path) -> None:
    log = JsonlPredictionLog(log_path)
    features = ApartmentFeatures.model_validate(VALID_REQUEST)
    log.log(request_id="only", features=features, prediction=sample_prediction())
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["request_id"] == "only"


def test_get_prediction_log_follows_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLATVALUE_PREDICTION_LOG", raising=False)
    assert get_prediction_log()._path == DEFAULT_LOG_PATH

    monkeypatch.setenv("FLATVALUE_PREDICTION_LOG", "C:/logs/predict.jsonl")
    assert get_prediction_log()._path == Path("C:/logs/predict.jsonl")

    monkeypatch.setenv("FLATVALUE_PREDICTION_LOG", "")
    assert get_prediction_log() is None


def test_api_prediction_is_logged(
    monkeypatch: pytest.MonkeyPatch, log_path: Path
) -> None:
    monkeypatch.setenv("FLATVALUE_PREDICTION_LOG", str(log_path))
    response = TestClient(api_main.app).post("/predict", json=VALID_REQUEST)

    assert response.status_code == 200
    body = response.json()
    records = JsonlPredictionLog(log_path).read_all()
    assert len(records) == 1
    record = records[0]
    assert record.request_id == body["request_id"]
    assert record.price_pln == STUB_PRICE_PLN
    assert record.model_version == "stub"
    assert record.data_version == "stub"
    assert record.input == VALID_REQUEST


def test_broken_log_does_not_fail_prediction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A directory instead of a file: opening for append raises OSError.
    monkeypatch.setenv("FLATVALUE_PREDICTION_LOG", str(tmp_path))
    response = TestClient(api_main.app).post("/predict", json=VALID_REQUEST)
    assert response.status_code == 200
    assert response.json()["request_id"]
