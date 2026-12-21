"""Tests of SHAP explanations (T15): additivity, sorting, latency and API."""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from flatvalue.app.api import main as api_main
from flatvalue.app.api import model_loader
from flatvalue.app.api.model_loader import MlflowSettings
from flatvalue.app.api.schemas import ApartmentFeatures, ModelInfo
from flatvalue.data import contract, features
from flatvalue.model import explain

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


def synthetic_raw(rows: int, seed: int) -> pd.DataFrame:
    """Raw-style rows across a few cities, with a price signal to learn."""
    rng = np.random.default_rng(seed)
    cities = [city.value for city in list(contract.City)[:3]]
    frame = pd.DataFrame(
        {
            "month": "2024-03",
            "city": rng.choice(cities, rows),
            "squareMeters": rng.uniform(25, 120, rows),
            "rooms": rng.integers(1, 6, rows),
            "floor": rng.integers(0, 10, rows),
            "floorCount": rng.integers(1, 12, rows),
            "buildYear": rng.integers(1950, 2020, rows),
            "centreDistance": rng.uniform(0.2, 10.0, rows),
            "schoolDistance": rng.uniform(0.1, 5.0, rows),
            "clinicDistance": rng.uniform(0.1, 5.0, rows),
            "postOfficeDistance": rng.uniform(0.1, 3.0, rows),
            "kindergartenDistance": rng.uniform(0.1, 3.0, rows),
            "restaurantDistance": rng.uniform(0.1, 3.0, rows),
            "collegeDistance": rng.uniform(0.1, 5.0, rows),
            "pharmacyDistance": rng.uniform(0.1, 3.0, rows),
            "hasParkingSpace": rng.choice(["yes", "no"], rows),
            "hasBalcony": rng.choice(["yes", "no"], rows),
            "hasElevator": rng.choice(["yes", "no"], rows),
        }
    )
    frame["price"] = (
        300_000.0
        + 9_000 * frame["squareMeters"]
        + 25_000 * frame["rooms"]
        - 3_000 * (2024 - frame["buildYear"])
        - 15_000 * frame["centreDistance"]
        + rng.normal(0, 10_000, rows)
    )
    return frame


@pytest.fixture(scope="module")
def tiny_setup() -> tuple[lgb.LGBMRegressor, features.ImputationStats]:
    """Small LightGBM trained on real featurized rows, plus the medians.

    The model sees exactly the columns and dtypes ``build_features`` emits,
    including the categorical city, so the request path matches training.
    """
    raw = synthetic_raw(300, seed=0)
    stats = features.fit_imputation(raw)
    frame = features.build_features(raw, stats)
    model = lgb.LGBMRegressor(n_estimators=20, max_depth=3, random_state=0, verbose=-1)
    model.fit(frame[list(contract.FEATURE_COLUMNS)], frame[contract.TARGET_COLUMN])
    return model, stats


def one_row(tiny_setup) -> pd.DataFrame:
    """One feature row to explain, featurized like a request."""
    model, stats = tiny_setup
    request = ApartmentFeatures.model_validate(VALID_REQUEST)
    frame = features.build_features(model_loader.request_frame(request), stats)
    return frame[list(contract.FEATURE_COLUMNS)]


def test_contributions_sum_to_prediction(tiny_setup) -> None:
    model, _ = tiny_setup
    frame = one_row(tiny_setup)
    explanation = explain.explain(model, frame)
    total = explanation.base_price_pln + sum(v for _, v in explanation.contributions)
    assert abs(total - float(model.predict(frame)[0])) < 1.0


def test_contributions_sorted_and_complete(tiny_setup) -> None:
    model, _ = tiny_setup
    explanation = explain.explain(model, one_row(tiny_setup))
    values = [abs(value) for _, value in explanation.contributions]
    assert values == sorted(values, reverse=True)
    expected = set(one_row(tiny_setup).columns) - {contract.TARGET_COLUMN}
    assert {name for name, _ in explanation.contributions} == expected


def test_single_row_latency(tiny_setup) -> None:
    model, _ = tiny_setup
    start = time.perf_counter()
    explain.explain(model, one_row(tiny_setup))
    assert time.perf_counter() - start < 0.5


class FakePyfunc:
    """Stands in for an mlflow.pyfunc model; ``impl`` is optional."""

    def __init__(self, impl: object = None) -> None:
        if impl is not None:
            self._model_impl = impl

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        impl = getattr(self, "_model_impl", None)
        if impl is None:
            return np.array([123_456.0])
        return np.asarray(impl.predict(frame))


class FakeLoader(model_loader.MlflowModelLoader):
    """Skips MLflow: injects a fake pyfunc model, info and medians."""

    def __init__(self, model: FakePyfunc, stats: features.ImputationStats) -> None:
        super().__init__(
            MlflowSettings(
                tracking_uri="",
                model_name="flatvalue",
                alias="champion",
                stats_path=None,
            )
        )
        self._fake_model = model
        self._fake_stats = stats

    def _load(self) -> None:
        self._model = self._fake_model
        self._info = ModelInfo(
            model_name="flatvalue",
            model_version="7",
            alias="champion",
            data_version="abc123",
            metrics={"mae": 91_000.0},
        )

    def _stats(self) -> features.ImputationStats:
        return self._fake_stats


def test_predict_returns_shap_contributions(
    monkeypatch: pytest.MonkeyPatch, tiny_setup
) -> None:
    model, stats = tiny_setup
    loader = FakeLoader(FakePyfunc(model), stats)
    monkeypatch.setattr(api_main, "get_loader", lambda: loader)
    response = TestClient(api_main.app).post("/predict", json=VALID_REQUEST)

    assert response.status_code == 200
    body = response.json()
    values = [abs(item["value"]) for item in body["contributions"]]
    assert values == sorted(values, reverse=True)
    total = body["base_price_pln"] + sum(
        item["value"] for item in body["contributions"]
    )
    assert abs(total - body["price_pln"]) < 1.0


def test_predict_without_tree_support_keeps_price(
    monkeypatch: pytest.MonkeyPatch, tiny_setup
) -> None:
    _, stats = tiny_setup
    loader = FakeLoader(FakePyfunc(), stats)
    monkeypatch.setattr(api_main, "get_loader", lambda: loader)
    response = TestClient(api_main.app).post("/predict", json=VALID_REQUEST)

    assert response.status_code == 200
    body = response.json()
    assert body["price_pln"] == 123_456.0
    assert body["base_price_pln"] is None
    assert body["contributions"] == []
