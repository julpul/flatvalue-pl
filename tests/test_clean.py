"""Tests for ``flatvalue.data.clean`` - the T06 cleaning rules."""

from pathlib import Path

import pandas as pd
import pytest

from flatvalue.data import clean, contract

BASE_ROW = {
    "id": "offer-1",
    "city": "warszawa",
    "squareMeters": 40.0,
    "rooms": 3,
    "floor": 2,
    "floorCount": 10,
    "buildYear": 1990,
    "centreDistance": 3.0,
    "schoolDistance": 0.5,
    "clinicDistance": 1.0,
    "postOfficeDistance": 0.3,
    "kindergartenDistance": 0.4,
    "restaurantDistance": 0.2,
    "collegeDistance": 2.0,
    "pharmacyDistance": 0.6,
    "hasParkingSpace": "yes",
    "hasBalcony": "no",
    "hasElevator": "yes",
    "price": 500_000.0,
}

SMALL_CONFIG_TEXT = """
io:
  raw_dir: raw
  file_pattern: "apartments_pl_*.csv"
  output: out/clean.parquet
critical_columns: [city, price, squareMeters, rooms]
range_filters:
  squareMeters: {min: 15.0, max: 500.0}
  rooms: {min: 1, max: 10}
  floor: {min: 0, max: 100}
  floorCount: {min: 1, max: 100}
  buildYear: {min: 1850, max: 2100}
  price: {min: 0.0, min_exclusive: true, max: 30000000.0}
price_per_m2: {min: 1000.0, max: 60000.0}
"""


def base_frame(*rows: dict) -> pd.DataFrame:
    """Build a frame from raw-style row dicts.

    Args:
        *rows: items merged over :data:`BASE_ROW`.

    Returns:
        pd.DataFrame: synthetic raw frame without a ``month`` column.
    """
    return pd.DataFrame([{**BASE_ROW, **row} for row in rows])


def write_month(raw_dir: Path, month: str, rows: list[dict]) -> None:
    """Write one monthly snapshot file (without a ``month`` column).

    Args:
        raw_dir: target directory, created when missing.
        month: month label ``YYYY-MM``.
        rows: row dicts of the snapshot.

    Returns:
        None: the file is written in place.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([BASE_ROW | row for row in rows])
    frame.to_csv(raw_dir / f"apartments_pl_{month.replace('-', '_')}.csv", index=False)


def test_dedupe_keeps_earliest_month() -> None:
    """R1: the same offer in two months collapses to its first month."""
    frame = base_frame({}, {}, {"id": "offer-2"})
    tagged = frame.copy()
    tagged.insert(0, "month", ["2023-08", "2023-09", "2023-10"])
    result, dropped = clean.dedupe_across_months(tagged)
    assert dropped == 1
    assert result["month"].tolist() == ["2023-08", "2023-10"]


def test_dedupe_ignores_price_changes() -> None:
    """R1: a re-priced offer is still the same offer, the first price stays."""
    frame = base_frame({"price": 440_000.0}, {"price": 426_000.0})
    frame.insert(0, "month", ["2023-11", "2024-01"])
    result, dropped = clean.dedupe_across_months(frame)
    assert dropped == 1
    assert result["price"].tolist() == [440_000.0]


def test_dedupe_keeps_identical_apartments_with_different_ids() -> None:
    """R1: two offers with equal attributes but different ids both stay."""
    frame = base_frame({"id": "offer-1"}, {"id": "offer-2"})
    frame.insert(0, "month", "2023-08")
    result, dropped = clean.dedupe_across_months(frame)
    assert dropped == 0
    assert len(result) == 2


def test_dedupe_without_id_column_raises() -> None:
    """R1: a snapshot without offer ids fails loudly."""
    with pytest.raises(ValueError, match="'id'"):
        clean.dedupe_across_months(base_frame({}).drop(columns="id"))


def test_range_filter_drops_only_out_of_range() -> None:
    """R6: bad ``rooms`` goes, in-range and NaN stay."""
    counts: dict[str, int] = {}
    frame = base_frame({"rooms": 0}, {"rooms": 3}, {"rooms": None})
    result = clean.drop_out_of_range(
        frame, "rooms", contract.ROOMS_BOUNDS, "R6_rooms", counts
    )
    assert counts == {"R6_rooms": 1}
    assert int(result["rooms"].isna().sum()) == 1


def test_price_bounds_are_exclusive_of_zero() -> None:
    """R3: a zero or negative price is never valid."""
    counts: dict[str, int] = {}
    frame = base_frame({"price": 0.0}, {"price": 500_000.0})
    result = clean.drop_out_of_range(
        frame, "price", contract.PRICE_BOUNDS, "R3_price", counts
    )
    assert counts == {"R3_price": 1}
    assert result["price"].tolist() == [500_000.0]


def test_missing_critical_row_dropped() -> None:
    """R7: a missing critical value drops the whole row."""
    counts: dict[str, int] = {}
    frame = base_frame({}, {"city": None})
    result = clean.drop_missing_critical(
        frame, ("city", "price", "squareMeters", "rooms"), counts
    )
    assert counts == {"R7_missing_city": 1}
    assert len(result) == 1


def test_missing_build_year_survives_cleaning() -> None:
    """R8 is T07's job: non-critical NaN passes through the cleaner."""
    counts: dict[str, int] = {}
    frame = base_frame({"buildYear": None})
    result = clean.drop_missing_critical(frame, ("city", "price"), counts)
    assert counts == {}
    assert result["buildYear"].isna().all()


def test_city_whitelist_drops_typos() -> None:
    """R9: only the 15 dataset cities survive."""
    counts: dict[str, int] = {}
    frame = base_frame({"city": "warszawa"}, {"city": "warsawa"})
    result = clean.apply_city_whitelist(frame, counts)
    assert counts == {"R9_city_not_whitelisted": 1}
    assert result["city"].tolist() == ["warszawa"]


def test_price_per_sqm_window() -> None:
    """R4/R5: implausible price per m2 is dropped both ways."""
    counts: dict[str, int] = {}
    bounds = contract.Bounds(min_value=1000.0, max_value=60_000.0)
    frame = base_frame(
        {"price": 20_000.0},  # 40 m2 -> 500 PLN/m2, R5
        {"price": 4_000_000.0},  # 40 m2 -> 100k PLN/m2, R4
        {"price": 800_000.0},  # 20k PLN/m2, stays
    )
    result = clean.drop_price_per_sqm_outliers(frame, bounds, counts)
    assert counts == {
        "R5_price_per_m2_too_low": 1,
        "R4_price_per_m2_too_high": 1,
    }
    assert result["price"].tolist() == [800_000.0]


def test_load_config_rejects_missing_output(tmp_path: Path) -> None:
    """The io.output key is mandatory."""
    path = tmp_path / "broken.yaml"
    path.write_text("io:\n  raw_dir: raw\n", encoding="utf-8")
    with pytest.raises(ValueError, match="io.output"):
        clean.load_config(path)


def test_bundled_config_matches_contract() -> None:
    """configs/data.yaml ranges mirror the contract, rule for rule."""
    cfg = clean.load_config(clean.DEFAULT_CONFIG_PATH)
    assert cfg.range_filters["squareMeters"] == contract.AREA_BOUNDS
    assert cfg.range_filters["rooms"] == contract.ROOMS_BOUNDS
    assert cfg.range_filters["floor"] == contract.FLOOR_BOUNDS
    assert cfg.range_filters["floorCount"] == contract.FLOOR_COUNT_BOUNDS
    # MAX_BUILD_YEAR moves with the calendar, the yaml cap does not.
    assert cfg.range_filters["buildYear"].min_value == contract.MIN_BUILD_YEAR
    assert cfg.range_filters["buildYear"].max_value <= contract.MAX_BUILD_YEAR
    assert cfg.range_filters["price"] == contract.PRICE_BOUNDS
    assert cfg.price_per_m2.min_value == 1000.0
    assert cfg.price_per_m2.max_value == 60_000.0


def test_clean_end_to_end(tmp_path: Path) -> None:
    """Every rule fires correctly across two small monthly files."""
    raw = tmp_path / "raw"
    write_month(
        raw,
        "2023-08",
        [
            {"id": "kept"},
            {"id": "too-small", "squareMeters": 5.0},
            {"id": "no-year", "buildYear": None},
        ],
    )
    write_month(
        raw,
        "2023-09",
        [
            {"id": "kept", "price": 480_000.0},
            {"id": "free", "price": 0.0},
            {"id": "typo", "city": "warsawa"},
        ],
    )

    config_path = tmp_path / "data.yaml"
    config_path.write_text(
        SMALL_CONFIG_TEXT.replace("raw_dir: raw", f"raw_dir: {raw}").replace(
            "output: out/clean.parquet", f"output: {tmp_path / 'out' / 'clean.parquet'}"
        ),
        encoding="utf-8",
    )
    report = clean.clean(clean.load_config(config_path))

    assert report.rows_in == 6
    assert report.rows_out == 2
    assert report.dropped == {
        "R1_duplicates_across_months": 1,
        "R2_square_meters_out_of_range": 1,
        "R3_price_out_of_range": 1,
        "R9_city_not_whitelisted": 1,
    }
    assert report.output.is_file()
    stored = pd.read_parquet(report.output)
    assert stored["buildYear"].isna().any()


def test_main_success_and_failure(tmp_path: Path) -> None:
    """main() returns 2 on an empty raw dir and 0 after a file lands."""
    raw = tmp_path / "raw"
    raw.mkdir()
    config_path = tmp_path / "data.yaml"
    config_path.write_text(SMALL_CONFIG_TEXT, encoding="utf-8")

    failed = clean.main(
        [
            "--config",
            str(config_path),
            "--raw-dir",
            str(raw),
            "--out",
            str(tmp_path / "empty.parquet"),
        ]
    )
    assert failed == 2

    write_month(raw, "2023-08", [{}])
    succeeded = clean.main(
        [
            "--config",
            str(config_path),
            "--raw-dir",
            str(raw),
            "--out",
            str(tmp_path / "ok.parquet"),
        ]
    )
    assert succeeded == 0
    assert (tmp_path / "ok.parquet").is_file()
