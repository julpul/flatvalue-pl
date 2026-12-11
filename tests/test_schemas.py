"""Tests for the API schemas (``flatvalue.app.api.schemas``)."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from flatvalue.app.api import schemas
from flatvalue.data import contract

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "docs" / "examples"


def load_example(name: str) -> dict[str, Any]:
    return json.loads((EXAMPLES_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture
def request_payload() -> dict[str, Any]:
    return load_example("predict_request.json")


def test_full_request_example_is_valid(request_payload: dict[str, Any]) -> None:
    features = schemas.ApartmentFeatures.model_validate(request_payload)
    assert features.city is contract.City.WARSZAWA


def test_minimal_request_example_is_valid() -> None:
    features = schemas.ApartmentFeatures.model_validate(
        load_example("predict_request_minimal.json")
    )
    assert features.floor_count is None
    assert features.school_distance is None


def test_response_examples_are_valid() -> None:
    response = schemas.PredictionResponse.model_validate(
        load_example("predict_response.json")
    )
    total = response.base_price_pln + sum(c.value for c in response.contributions)
    assert total == pytest.approx(response.price_pln)
    values = [abs(c.value) for c in response.contributions]
    assert values == sorted(values, reverse=True)
    schemas.ModelInfo.model_validate(load_example("model_info_response.json"))


def test_request_fields_cover_model_inputs() -> None:
    fields = set(schemas.ApartmentFeatures.model_fields)
    # The API takes the build year; the feature builder turns it into an age.
    expected = (set(contract.FEATURE_COLUMNS) - {"building_age"}) | {"build_year"}
    assert fields == expected


@pytest.mark.parametrize(
    "field", ["square_meters", "rooms", "floor", "floor_count", "centre_distance"]
)
def test_request_ranges_come_from_contract(field: str) -> None:
    bounds = contract.get_column(field).bounds
    schema = schemas.ApartmentFeatures.model_json_schema()["properties"][field]
    limits = schema.get("anyOf", [schema])[0]
    assert limits["minimum"] == bounds.min_value
    assert limits["maximum"] == bounds.max_value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("square_meters", 10),
        ("square_meters", 501),
        ("rooms", 0),
        ("rooms", 11),
        ("floor", -1),
        ("build_year", 1849),
        ("build_year", contract.MAX_BUILD_YEAR + 1),
        ("centre_distance", -0.1),
        ("pharmacy_distance", 10.5),
        ("city", "berlin"),
        ("has_elevator", "maybe"),
    ],
)
def test_out_of_range_values_are_rejected(
    request_payload: dict[str, Any], field: str, value: Any
) -> None:
    request_payload[field] = value
    with pytest.raises(ValidationError, match=field):
        schemas.ApartmentFeatures.model_validate(request_payload)


def test_floor_above_floor_count_is_rejected(request_payload: dict[str, Any]) -> None:
    request_payload.update(floor=9, floor_count=8)
    with pytest.raises(ValidationError, match="cannot be above floor_count"):
        schemas.ApartmentFeatures.model_validate(request_payload)


def test_unknown_field_is_rejected(request_payload: dict[str, Any]) -> None:
    request_payload["price_per_sqm"] = 16_000
    with pytest.raises(ValidationError, match="price_per_sqm"):
        schemas.ApartmentFeatures.model_validate(request_payload)


def test_missing_required_field_is_rejected(request_payload: dict[str, Any]) -> None:
    del request_payload["square_meters"]
    with pytest.raises(ValidationError, match="square_meters"):
        schemas.ApartmentFeatures.model_validate(request_payload)


def test_contribution_must_name_a_feature() -> None:
    with pytest.raises(ValidationError, match="not a model feature"):
        schemas.FeatureContribution(feature="price", value=1.0)


def test_response_defaults_before_shap() -> None:
    response = schemas.PredictionResponse(
        price_pln=500_000, model_version="stub", data_version="none"
    )
    assert response.contributions == []
    assert response.base_price_pln is None


def test_response_rejects_non_positive_price() -> None:
    with pytest.raises(ValidationError, match="price_pln"):
        schemas.PredictionResponse(price_pln=0, model_version="1", data_version="x")


def test_health_response() -> None:
    assert schemas.HealthResponse(model_loaded=True).model_dump() == {
        "status": "ok",
        "model_loaded": True,
    }
