"""Tests of the API endpoints (T12): stub loader, validation, model info."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from flatvalue.app.api import model_loader
from flatvalue.app.api.main import app
from flatvalue.data import contract, features

STUB_PRICE = model_loader.STUB_PRICE_PLN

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


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_root_reports_mlflow_uri(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    body = client.get("/").json()
    assert body["version"] != ""
    assert body["mlflow_tracking_uri"] == "http://mlflow:5000"


def test_predict_uses_stub_loader(client: TestClient) -> None:
    response = client.post("/predict", json=VALID_REQUEST)
    assert response.status_code == 200
    body = response.json()
    assert body["price_pln"] == STUB_PRICE
    assert body["model_version"] == "stub"
    assert body["data_version"] == "stub"
    assert body["contributions"] == []
    assert body["base_price_pln"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {**VALID_REQUEST, "surprise": 1},  # extra field
        {**VALID_REQUEST, "square_meters": 5.0},  # below the contract area
        {**VALID_REQUEST, "floor": 12},  # above floor_count
        {**VALID_REQUEST, "city": "atlantyda"},  # not in the city list
    ],
)
def test_predict_rejects_bad_input(client: TestClient, payload: dict) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_model_info(client: TestClient) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json() == {
        "model_name": "flatvalue",
        "model_version": "stub",
        "alias": "stub",
        "data_version": "stub",
        "metrics": {},
    }


def test_get_loader_selects_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLATVALUE_MODEL_LOADER", "stub")
    assert isinstance(model_loader.get_loader(), model_loader.StubModelLoader)

    monkeypatch.setenv("FLATVALUE_MODEL_LOADER", "mlflow")
    monkeypatch.setenv("FLATVALUE_MODEL_ALIAS", "challenger")
    loader = model_loader.get_loader()
    assert isinstance(loader, model_loader.MlflowModelLoader)
    assert loader._settings.alias == "challenger"


def test_get_loader_rejects_unknown_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLATVALUE_MODEL_LOADER", "hf-hub")
    with pytest.raises(ValueError, match="FLATVALUE_MODEL_LOADER"):
        model_loader.get_loader()


def test_request_frame_featurizes_like_training() -> None:
    request = model_loader.ApartmentFeatures.model_validate(VALID_REQUEST)
    raw = model_loader.request_frame(request)

    stats = features.fit_imputation(pd.concat([raw, raw], ignore_index=True))
    built = features.build_features(raw, stats)

    expected = [
        column.name
        for column in contract.COLUMNS
        if column.name != contract.TARGET_COLUMN
    ]
    assert list(built.columns) == expected
    assert built.loc[0, "building_age"] == pd.Timestamp.now().year - 1975
