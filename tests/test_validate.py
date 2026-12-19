import json
from pathlib import Path

import pandas as pd
import pytest

from flatvalue.data import contract, features, validate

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
CONFIG = validate.ValidationConfig(max_missing_pct=5.0, max_duplicate_pct=5.0)


def batch(n_rows: int = 40) -> pd.DataFrame:
    """Processed batch with distinct rows, built by the real feature step."""
    frame = pd.DataFrame(
        [
            {**RAW_ROW, "squareMeters": 30.0 + i, "price": 400_000.0 + i}
            for i in range(n_rows)
        ]
    )
    return features.build_features(frame, features.fit_imputation(frame))


def check_names(report: validate.ValidationReport) -> set[str]:
    return {error["check"] for error in report.errors}


def test_clean_batch_passes() -> None:
    report = validate.validate_batch(batch(), CONFIG, batch="2024-03")
    assert report.ok
    assert report.status == "OK"
    assert report.n_rows == 40
    assert report.errors == ()


def test_negative_area_fails_with_readable_reason() -> None:
    frame = batch()
    frame.loc[0, "square_meters"] = -5.0

    report = validate.validate_batch(frame, CONFIG)

    assert report.status == "FAIL"
    [error] = report.errors
    assert error["column"] == "square_meters"
    assert error["failing_rows"] == 1
    assert error["examples"] == [-5.0]
    assert "square_meters" in error["message"]
    assert "outside the range" in error["message"]


def test_price_must_be_above_zero() -> None:
    frame = batch()
    frame.loc[0, "price"] = 0.0
    report = validate.validate_batch(frame, CONFIG)
    assert [error["column"] for error in report.errors] == ["price"]


def test_unknown_city_fails() -> None:
    frame = batch()
    frame["city"] = frame["city"].cat.add_categories(["paris"])
    frame.loc[0, "city"] = "paris"

    report = validate.validate_batch(frame, CONFIG)

    [error] = report.errors
    assert error["column"] == "city"
    assert error["examples"] == ["paris"]


def test_wrong_dtype_fails() -> None:
    frame = batch()
    frame["rooms"] = frame["rooms"].astype("float64")

    report = validate.validate_batch(frame, CONFIG)

    [error] = report.errors
    assert error["column"] == "rooms"
    assert "dtype" in error["message"]


def test_missing_and_extra_columns_fail() -> None:
    frame = batch().drop(columns=["rooms"]).assign(price_per_sqm=1.0)

    report = validate.validate_batch(frame, CONFIG)

    assert check_names(report) == {"column_in_dataframe", "column_in_schema"}
    messages = " ".join(error["message"] for error in report.errors)
    assert "'rooms' is missing" in messages
    assert "'price_per_sqm'" in messages


def test_missing_values_under_limit_pass() -> None:
    frame = batch()
    frame.loc[0, "centre_distance"] = None  # 1 of 40 rows = 2.5%
    assert validate.validate_batch(frame, CONFIG).ok


def test_missing_values_over_limit_fail() -> None:
    frame = batch()
    frame.loc[:3, "centre_distance"] = None  # 4 of 40 rows = 10%

    report = validate.validate_batch(frame, CONFIG)

    [error] = report.errors
    assert error["check"] == "max_missing_pct"
    assert error["failing_rows"] == 4
    assert "10.0% missing" in error["message"]


def test_duplicates_over_limit_fail() -> None:
    frame = batch()
    frame = pd.concat([frame, frame.head(4)], ignore_index=True)  # 4 of 44 rows

    report = validate.validate_batch(frame, CONFIG)

    [error] = report.errors
    assert error["check"] == "max_duplicate_pct"
    assert error["failing_rows"] == 4


def test_few_duplicates_pass() -> None:
    frame = batch()
    frame = pd.concat([frame, frame.head(1)], ignore_index=True)  # 1 of 41 rows
    assert validate.validate_batch(frame, CONFIG).ok


def test_empty_batch_fails() -> None:
    report = validate.validate_batch(batch().head(0), CONFIG)
    assert report.status == "FAIL"
    assert check_names(report) == {"not_empty"}


def test_all_errors_collected_at_once() -> None:
    frame = batch()
    frame.loc[0, "square_meters"] = -5.0
    frame.loc[1, "rooms"] = 99
    report = validate.validate_batch(frame, CONFIG)
    assert {error["column"] for error in report.errors} == {"square_meters", "rooms"}


def test_schema_covers_every_contract_column() -> None:
    schema = validate.build_schema(CONFIG)
    assert list(schema.columns) == [column.name for column in contract.COLUMNS]


def test_bundled_config_loads() -> None:
    config = validate.load_validation_config(validate.DEFAULT_CONFIG_PATH)
    assert 0 < config.max_missing_pct <= 100
    assert 0 < config.max_duplicate_pct <= 100


def test_config_without_section_rejected(tmp_path: Path) -> None:
    path = tmp_path / "data.yaml"
    path.write_text("io: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="validation"):
        validate.load_validation_config(path)


def test_report_path_sits_next_to_batch() -> None:
    path = validate.report_path(Path("data/batches/2024-02.parquet"))
    assert path == Path("data/batches/2024-02.validation.json")


def test_main_writes_report_and_sets_exit_code(tmp_path: Path) -> None:
    good = tmp_path / "2024-02.parquet"
    batch().to_parquet(good, index=False)
    bad_frame = batch()
    bad_frame.loc[0, "square_meters"] = -5.0
    bad = tmp_path / "2024-03.parquet"
    bad_frame.to_parquet(bad, index=False)

    assert validate.main([str(good)]) == 0
    assert validate.main([str(bad)]) == 1
    assert validate.main([str(tmp_path / "missing.parquet")]) == 2

    good_report = json.loads((tmp_path / "2024-02.validation.json").read_text())
    bad_report = json.loads((tmp_path / "2024-03.validation.json").read_text())
    assert good_report == {
        "batch": "2024-02",
        "status": "OK",
        "n_rows": 40,
        "errors": [],
    }
    assert bad_report["status"] == "FAIL"
    assert bad_report["errors"][0]["column"] == "square_meters"
