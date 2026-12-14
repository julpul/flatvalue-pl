"""Tests for ``flatvalue.data.features`` - the T07 transform."""

import json
from pathlib import Path

import pandas as pd
import pytest

from flatvalue.app.api.schemas import ApartmentFeatures
from flatvalue.data import contract, features

RAW_ROW = {
    "month": "2024-03",
    "city": "krakow",
    "squareMeters": 52.0,
    "rooms": 3,
    "floor": 4,
    "floorCount": 10,
    "buildYear": 1975,
    "centreDistance": 2.5,
    "schoolDistance": 0.7,
    "clinicDistance": 1.2,
    "postOfficeDistance": 0.4,
    "kindergartenDistance": 0.5,
    "restaurantDistance": 0.3,
    "collegeDistance": 3.1,
    "pharmacyDistance": 0.8,
    "hasParkingSpace": "yes",
    "hasBalcony": "no",
    "hasElevator": "yes",
    "price": 780_000.0,
}


def raw_frame(*rows: dict) -> pd.DataFrame:
    """Build a raw-style frame from row dicts merged over :data:`RAW_ROW`.

    With no arguments the frame holds a single unmodified base row.

    Args:
        *rows: overrides for the base row.

    Returns:
        pd.DataFrame: synthetic cleaned-style frame (pre-rename columns).
    """
    data = [{**RAW_ROW, **row} for row in rows] or [{**RAW_ROW}]
    return pd.DataFrame(data)


def build(frame: pd.DataFrame) -> pd.DataFrame:
    """Fit the medians on a frame and build its features in one go."""
    return features.build_features(frame, features.fit_imputation(frame))


def request_frame(example: str) -> pd.DataFrame:
    """Turn a documented API request into a one-row raw frame, without price."""
    path = features.PROJECT_ROOT / "docs" / "examples" / example
    request = ApartmentFeatures.model_validate_json(path.read_text(encoding="utf-8"))
    values = request.model_dump(mode="json")
    row = {features.PROCESSED_TO_RAW.get(name, name): v for name, v in values.items()}
    row["buildYear"] = row.pop("build_year")
    return pd.DataFrame([{"month": "2026-12", **row}])


def test_columns_match_contract() -> None:
    """The output carries exactly the contract columns, in contract order."""
    result = build(raw_frame())
    assert list(result.columns) == [column.name for column in contract.COLUMNS]


def test_dtypes_match_contract() -> None:
    """Key columns land on the contract dtypes."""
    result = build(raw_frame())
    assert result["city"].dtype == "category"
    assert result["rooms"].dtype == "int64"
    assert result["floor"].dtype == "int64"
    assert result["floor_count"].dtype == "int64"
    assert result["building_age"].dtype == "int64"
    assert result["square_meters"].dtype == "float64"
    assert result["school_distance"].dtype == "float64"
    assert result["has_elevator"].dtype == "bool"
    assert result["price"].dtype == "float64"


def test_building_age_from_month_and_year() -> None:
    """building_age = offer year - buildYear."""
    result = build(raw_frame({"buildYear": 1990}))
    assert result["building_age"].iloc[0] == 2024 - 1990


def test_building_age_clipped_at_zero() -> None:
    """Pre-completion offers never age below zero."""
    result = build(raw_frame({"buildYear": 2040}))
    assert result["building_age"].iloc[0] == 0


def test_missing_build_year_imputed_per_city() -> None:
    """R8: a lone missing buildYear takes the median of its city group."""
    frame = raw_frame({"buildYear": None}, {"buildYear": 2000})
    result = build(frame)
    assert result["building_age"].tolist() == [2024 - 2000, 2024 - 2000]


def test_amenities_map_yes_no_missing() -> None:
    """yes -> True, no and missing -> False, dtype bool."""
    frame = raw_frame({"hasBalcony": "yes"}, {"hasBalcony": "no"}, {"hasBalcony": None})
    result = build(frame)
    assert result["has_balcony"].tolist() == [True, False, False]
    assert result["has_balcony"].dtype == "bool"


def test_missing_floor_imputed_and_cast_int() -> None:
    """R8: missing floor/floorCount take the city median, become int."""
    frame = raw_frame(
        {"floor": None, "floorCount": None}, {"floor": 5, "floorCount": 8}
    )
    result = build(frame)
    assert result["floor"].tolist() == [5, 5]
    assert result["floor_count"].tolist() == [8, 8]
    assert result["floor"].dtype == "int64"


def test_missing_distance_imputed_per_city() -> None:
    """R8: missing POI / centre distances take the city median."""
    frame = raw_frame({"centreDistance": None}, {"centreDistance": 4.0})
    result = build(frame)
    assert result["centre_distance"].tolist() == [4.0, 4.0]


def test_empty_column_raises() -> None:
    """A fully NaN column is an error, not silent invention."""
    with pytest.raises(ValueError, match="centreDistance"):
        build(raw_frame({"centreDistance": None}))


def test_unknown_city_rejected() -> None:
    """Cities outside the contract whitelist are rejected."""
    with pytest.raises(ValueError, match="unknown cities"):
        build(raw_frame({"city": "warsawa"}))


def test_missing_city_rejected() -> None:
    """R7 rows (no city) never reach the transform silently."""
    with pytest.raises(ValueError, match="missing city"):
        build(raw_frame({"city": None}))


def test_missing_raw_column_rejected() -> None:
    """A dropped raw column fails loudly instead of lining up NaNs."""
    frame = raw_frame().drop(columns=["rooms"])
    with pytest.raises(ValueError, match="rooms"):
        build(frame)


@pytest.mark.parametrize(
    "example", ["predict_request.json", "predict_request_minimal.json"]
)
def test_documented_api_requests_work(example: str) -> None:
    """A single request without a price gives exactly the model inputs."""
    stats = features.fit_imputation(raw_frame())
    result = features.build_features(request_frame(example), stats)
    assert list(result.columns) == ["month", *contract.FEATURE_COLUMNS]
    assert not result.isna().any().any()


def test_request_gaps_use_training_medians() -> None:
    """Missing request fields come from the stored medians of the city."""
    stats = features.fit_imputation(
        raw_frame({"floorCount": 4}, {"floorCount": 6}, {"city": "lodz"})
    )
    result = features.build_features(
        request_frame("predict_request_minimal.json"), stats
    )
    assert result["floor_count"].tolist() == [5]


def test_city_without_training_rows_uses_overall_median() -> None:
    """A city absent from the training months falls back to all cities."""
    stats = features.fit_imputation(raw_frame({"floorCount": 8}))
    frame = raw_frame({"city": "radom", "floorCount": None})
    assert features.build_features(frame, stats)["floor_count"].tolist() == [8]


def test_api_booleans_are_not_lost() -> None:
    """True from an API request means yes, just like in the raw files."""
    result = build(raw_frame({"hasBalcony": True}, {"hasBalcony": False}))
    assert result["has_balcony"].tolist() == [True, False]


def test_single_row_knows_all_cities() -> None:
    """City encoding does not depend on which cities are in the batch."""
    result = build(raw_frame())
    assert list(result["city"].cat.categories) == [c.value for c in contract.City]


def test_stats_survive_save_and_load(tmp_path: Path) -> None:
    """Medians read back from JSON equal the fitted ones."""
    stats = features.fit_imputation(raw_frame())
    stats.save(tmp_path / "nested" / "imputation.json")
    assert features.ImputationStats.load(tmp_path / "nested/imputation.json") == stats


def test_price_per_m2_never_a_feature() -> None:
    """The forbidden derived feature does not leak into the output."""
    result = build(raw_frame())
    assert "price_per_sqm" not in result.columns
    assert "price_per_m2" not in result.columns


def test_processed_to_raw_map() -> None:
    """The API-side rename table covers the contract's raw spellings."""
    assert features.PROCESSED_TO_RAW["square_meters"] == "squareMeters"
    assert features.PROCESSED_TO_RAW["floor_count"] == "floorCount"
    assert features.PROCESSED_TO_RAW["centre_distance"] == "centreDistance"
    assert features.PROCESSED_TO_RAW["school_distance"] == "schoolDistance"
    assert features.PROCESSED_TO_RAW["has_balcony"] == "hasBalcony"


def test_main_cli_success_and_failure(tmp_path: Path) -> None:
    """main() writes the parquet and returns 2 on a missing input."""
    source = tmp_path / "clean.parquet"
    raw_frame(
        {"month": "2023-10", "floorCount": 4},
        {"month": "2024-03", "floorCount": 40},
    ).to_parquet(source, index=False)
    target = tmp_path / "processed" / "features.parquet"
    stats_path = tmp_path / "processed" / "imputation.json"
    config = tmp_path / "train.yaml"
    config.write_text('window: {train_start: "2023-08", train_end: "2023-12"}')

    arguments = ["--input", str(source), "--output", str(target)]
    arguments += ["--stats", str(stats_path), "--train-config", str(config)]
    assert features.main(arguments) == 0
    stored = pd.read_parquet(target)
    assert list(stored.columns) == [column.name for column in contract.COLUMNS]
    # Only the training month counts; 2024-03 must not leak into the medians.
    assert json.loads(stats_path.read_text())["overall"]["floorCount"] == 4

    missing = features.main(["--input", str(tmp_path / "nope.parquet")])
    assert missing == 2
