"""Tests for ``flatvalue.data.features`` - the T07 transform."""

from pathlib import Path

import pandas as pd
import pytest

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


def test_columns_match_contract() -> None:
    """The output carries exactly the contract columns, in contract order."""
    result = features.build_features(raw_frame())
    assert list(result.columns) == [column.name for column in contract.COLUMNS]


def test_dtypes_match_contract() -> None:
    """Key columns land on the contract dtypes."""
    result = features.build_features(raw_frame())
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
    result = features.build_features(raw_frame({"buildYear": 1990}))
    assert result["building_age"].iloc[0] == 2024 - 1990


def test_building_age_clipped_at_zero() -> None:
    """Pre-completion offers never age below zero."""
    result = features.build_features(raw_frame({"buildYear": 2040}))
    assert result["building_age"].iloc[0] == 0


def test_missing_build_year_imputed_per_city() -> None:
    """R8: a lone missing buildYear takes the median of its city group."""
    frame = raw_frame({"buildYear": None}, {"buildYear": 2000})
    result = features.build_features(frame)
    assert result["building_age"].tolist() == [2024 - 2000, 2024 - 2000]


def test_amenities_map_yes_no_missing() -> None:
    """yes -> True, no and missing -> False, dtype bool."""
    frame = raw_frame({"hasBalcony": "yes"}, {"hasBalcony": "no"}, {"hasBalcony": None})
    result = features.build_features(frame)
    assert result["has_balcony"].tolist() == [True, False, False]
    assert result["has_balcony"].dtype == "bool"


def test_missing_floor_imputed_and_cast_int() -> None:
    """R8: missing floor/floorCount take the city median, become int."""
    frame = raw_frame(
        {"floor": None, "floorCount": None}, {"floor": 5, "floorCount": 8}
    )
    result = features.build_features(frame)
    assert result["floor"].tolist() == [5, 5]
    assert result["floor_count"].tolist() == [8, 8]
    assert result["floor"].dtype == "int64"


def test_missing_distance_imputed_per_city() -> None:
    """R8: missing POI / centre distances take the city median."""
    frame = raw_frame({"centreDistance": None}, {"centreDistance": 4.0})
    result = features.build_features(frame)
    assert result["centre_distance"].tolist() == [4.0, 4.0]


def test_empty_column_raises() -> None:
    """A fully NaN column is an error, not silent invention."""
    with pytest.raises(ValueError, match="centreDistance"):
        features.build_features(raw_frame({"centreDistance": None}))


def test_unknown_city_rejected() -> None:
    """Cities outside the contract whitelist are rejected."""
    with pytest.raises(ValueError, match="unknown cities"):
        features.build_features(raw_frame({"city": "warsawa"}))


def test_missing_city_rejected() -> None:
    """R7 rows (no city) never reach the transform silently."""
    with pytest.raises(ValueError, match="missing city"):
        features.build_features(raw_frame({"city": None}))


def test_missing_raw_column_rejected() -> None:
    """A dropped raw column fails loudly instead of lining up NaNs."""
    frame = raw_frame().drop(columns=["price"])
    with pytest.raises(ValueError, match="price"):
        features.build_features(frame)


def test_price_per_m2_never_a_feature() -> None:
    """The forbidden derived feature does not leak into the output."""
    result = features.build_features(raw_frame())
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
    raw_frame().to_parquet(source, index=False)
    target = tmp_path / "processed" / "features.parquet"

    assert features.main(["--input", str(source), "--output", str(target)]) == 0
    stored = pd.read_parquet(target)
    assert list(stored.columns) == [column.name for column in contract.COLUMNS]

    missing = features.main(["--input", str(tmp_path / "nope.parquet")])
    assert missing == 2
