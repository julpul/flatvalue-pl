"""Tests for ``flatvalue.data.contract`` - the processed-data contract."""

import re
from pathlib import Path

import pytest

from flatvalue.data import contract

DOC_PATH = Path(__file__).resolve().parents[1] / "docs" / "data_contract.md"


def test_column_names_are_unique() -> None:
    names = [column.name for column in contract.COLUMNS]
    assert len(names) == len(set(names))


def test_feature_order_is_stable() -> None:
    assert contract.FEATURE_COLUMNS == (
        "city",
        "square_meters",
        "rooms",
        "floor",
        "floor_count",
        "building_age",
        "centre_distance",
        "school_distance",
        "clinic_distance",
        "post_office_distance",
        "kindergarten_distance",
        "restaurant_distance",
        "college_distance",
        "pharmacy_distance",
        "has_parking_space",
        "has_balcony",
        "has_elevator",
    )


def test_target_and_keys() -> None:
    assert contract.TARGET_COLUMN == "price"
    assert contract.get_column("price").role is contract.Role.TARGET
    assert contract.KEY_COLUMNS == ("month",)


def test_no_target_leakage_in_features() -> None:
    for name in contract.FEATURE_COLUMNS:
        assert name not in contract.FORBIDDEN_FEATURES
        assert "price" not in name


def test_city_column_allows_exactly_the_city_enum() -> None:
    allowed = contract.get_column("city").allowed_values
    assert allowed is not None
    assert set(allowed) == {city.value for city in contract.City}
    assert len(allowed) == 15


def test_every_city_has_a_label() -> None:
    assert set(contract.CITY_LABELS) == set(contract.City)


def test_numeric_columns_have_bounds() -> None:
    for column in contract.COLUMNS:
        if column.dtype in {"int64", "float64"}:
            assert column.bounds is not None, column.name


@pytest.mark.parametrize(
    ("bounds", "value", "expected"),
    [
        (contract.AREA_BOUNDS, 15.0, True),
        (contract.AREA_BOUNDS, 14.9, False),
        (contract.AREA_BOUNDS, 500.0, True),
        (contract.AREA_BOUNDS, 500.1, False),
        (contract.PRICE_BOUNDS, 0.0, False),
        (contract.PRICE_BOUNDS, 1.0, True),
    ],
)
def test_bounds_contains(bounds: contract.Bounds, value: float, expected: bool) -> None:
    assert bounds.contains(value) is expected


def test_get_unknown_column_raises() -> None:
    with pytest.raises(KeyError, match="not part of the data contract"):
        contract.get_column("price_per_sqm")


def test_doc_lists_every_column_in_order() -> None:
    doc = DOC_PATH.read_text(encoding="utf-8")
    table_rows = re.findall(r"^\| (\d+) \| `(\w+)` \| `(\w+)` \| (\w+) \|", doc, re.M)
    documented = [(name, dtype, role) for _, name, dtype, role in table_rows]
    expected = [
        (column.name, column.dtype, column.role.value) for column in contract.COLUMNS
    ]
    assert documented == expected
