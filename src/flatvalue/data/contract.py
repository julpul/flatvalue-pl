"""Data contract: columns of the processed dataset, their types and ranges.

Single source of truth for everything that crosses a task boundary:

* cleaning (T06) drops rows outside these ranges,
* feature engineering (T07) returns exactly :data:`FEATURE_COLUMNS`, in order,
* Pandera validation (T09) builds its schema from :data:`COLUMNS`,
* the API schemas (:mod:`flatvalue.app.api.schemas`) take their field ranges
  from here, so the UI, the API and the training data cannot drift apart.

The human-readable version is ``docs/data_contract.md``; change both in the
same pull request. The module lives in the data layer, because layers depend
on each other in one direction only (``data`` -> ``model`` -> ``app``).

Target decision: the model predicts the total price in PLN (``price``). The
price per m2 is derived from the target, so it must never be a feature
(target leakage); it is used only for outlier filtering in T06.
"""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum


class City(StrEnum):
    """Cities covered by the dataset, spelled as in the raw ``city`` column."""

    BIALYSTOK = "bialystok"
    BYDGOSZCZ = "bydgoszcz"
    CZESTOCHOWA = "czestochowa"
    GDANSK = "gdansk"
    GDYNIA = "gdynia"
    KATOWICE = "katowice"
    KRAKOW = "krakow"
    LODZ = "lodz"
    LUBLIN = "lublin"
    POZNAN = "poznan"
    RADOM = "radom"
    RZESZOW = "rzeszow"
    SZCZECIN = "szczecin"
    WARSZAWA = "warszawa"
    WROCLAW = "wroclaw"


#: Display names for the UI (raw values carry no Polish diacritics).
CITY_LABELS: dict[City, str] = {
    City.BIALYSTOK: "Białystok",
    City.BYDGOSZCZ: "Bydgoszcz",
    City.CZESTOCHOWA: "Częstochowa",
    City.GDANSK: "Gdańsk",
    City.GDYNIA: "Gdynia",
    City.KATOWICE: "Katowice",
    City.KRAKOW: "Kraków",
    City.LODZ: "Łódź",
    City.LUBLIN: "Lublin",
    City.POZNAN: "Poznań",
    City.RADOM: "Radom",
    City.RZESZOW: "Rzeszów",
    City.SZCZECIN: "Szczecin",
    City.WARSZAWA: "Warszawa",
    City.WROCLAW: "Wrocław",
}


class Role(StrEnum):
    """What a column is used for."""

    KEY = "key"
    FEATURE = "feature"
    TARGET = "target"


@dataclass(frozen=True)
class Bounds:
    """Closed range ``[min_value, max_value]``; the lower end may be open."""

    min_value: float
    max_value: float
    min_exclusive: bool = False

    def contains(self, value: float) -> bool:
        """Check whether a value lies inside the range.

        Args:
            value: number to check.

        Returns:
            bool: ``True`` if the value is allowed.
        """
        above_min = (
            value > self.min_value if self.min_exclusive else (value >= self.min_value)
        )
        return above_min and value <= self.max_value


@dataclass(frozen=True)
class ColumnSpec:
    """One column of the processed dataset (``data/processed/features.parquet``).

    ``dtype`` is a pandas dtype name. ``bounds`` applies to numeric columns and
    ``allowed_values`` to categorical ones. No column may contain missing
    values after feature engineering (T07 imputes them).
    """

    name: str
    dtype: str
    role: Role
    label: str
    description: str
    bounds: Bounds | None = None
    allowed_values: tuple[str, ...] | None = None


#: Raw ``buildYear`` range accepted by cleaning (T06) and by the API.
MIN_BUILD_YEAR = 1850
MAX_BUILD_YEAR = date.today().year

AREA_BOUNDS = Bounds(15.0, 500.0)
ROOMS_BOUNDS = Bounds(1, 10)
FLOOR_BOUNDS = Bounds(0, 100)
FLOOR_COUNT_BOUNDS = Bounds(1, 100)
BUILDING_AGE_BOUNDS = Bounds(0, MAX_BUILD_YEAR - MIN_BUILD_YEAR)
CENTRE_DISTANCE_BOUNDS = Bounds(0.0, 50.0)
POI_DISTANCE_BOUNDS = Bounds(0.0, 10.0)
PRICE_BOUNDS = Bounds(0.0, 30_000_000.0, min_exclusive=True)

#: Distance to the nearest point of interest, in km: ``name -> (label, raw)``.
POI_DISTANCES: dict[str, tuple[str, str]] = {
    "school_distance": ("Odległość do szkoły", "schoolDistance"),
    "clinic_distance": ("Odległość do przychodni", "clinicDistance"),
    "post_office_distance": ("Odległość do poczty", "postOfficeDistance"),
    "kindergarten_distance": ("Odległość do przedszkola", "kindergartenDistance"),
    "restaurant_distance": ("Odległość do restauracji", "restaurantDistance"),
    "college_distance": ("Odległość do uczelni", "collegeDistance"),
    "pharmacy_distance": ("Odległość do apteki", "pharmacyDistance"),
}

#: Amenity flags: ``name -> (label, raw column with "yes"/"no" values)``.
AMENITIES: dict[str, tuple[str, str]] = {
    "has_parking_space": ("Miejsce parkingowe", "hasParkingSpace"),
    "has_balcony": ("Balkon", "hasBalcony"),
    "has_elevator": ("Winda", "hasElevator"),
}

#: All processed columns, in the order of ``features.parquet``.
COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec(
        "month",
        "string",
        Role.KEY,
        "Miesiąc oferty",
        "Month of the snapshot the offer comes from, YYYY-MM (raw file name).",
    ),
    ColumnSpec(
        "city",
        "category",
        Role.FEATURE,
        "Miasto",
        "City, raw `city`.",
        allowed_values=tuple(city.value for city in City),
    ),
    ColumnSpec(
        "square_meters",
        "float64",
        Role.FEATURE,
        "Metraż [m²]",
        "Usable area in m2, raw `squareMeters`.",
        bounds=AREA_BOUNDS,
    ),
    ColumnSpec(
        "rooms",
        "int64",
        Role.FEATURE,
        "Liczba pokoi",
        "Number of rooms, raw `rooms`.",
        bounds=ROOMS_BOUNDS,
    ),
    ColumnSpec(
        "floor",
        "int64",
        Role.FEATURE,
        "Piętro",
        "Floor of the apartment (0 = ground floor), raw `floor`.",
        bounds=FLOOR_BOUNDS,
    ),
    ColumnSpec(
        "floor_count",
        "int64",
        Role.FEATURE,
        "Liczba pięter w budynku",
        "Number of floors in the building, raw `floorCount`.",
        bounds=FLOOR_COUNT_BOUNDS,
    ),
    ColumnSpec(
        "building_age",
        "int64",
        Role.FEATURE,
        "Wiek budynku [lata]",
        "Offer year minus raw `buildYear`, clipped at 0 for pre-sale offers.",
        bounds=BUILDING_AGE_BOUNDS,
    ),
    ColumnSpec(
        "centre_distance",
        "float64",
        Role.FEATURE,
        "Odległość od centrum [km]",
        "Distance to the city centre in km, raw `centreDistance`.",
        bounds=CENTRE_DISTANCE_BOUNDS,
    ),
    *(
        ColumnSpec(
            name,
            "float64",
            Role.FEATURE,
            f"{label} [km]",
            f"Distance to the nearest POI in km, raw `{raw}`.",
            bounds=POI_DISTANCE_BOUNDS,
        )
        for name, (label, raw) in POI_DISTANCES.items()
    ),
    *(
        ColumnSpec(
            name,
            "bool",
            Role.FEATURE,
            label,
            f"Amenity flag, raw `{raw}` mapped yes -> True, no/missing -> False.",
        )
        for name, (label, raw) in AMENITIES.items()
    ),
    ColumnSpec(
        "price",
        "float64",
        Role.TARGET,
        "Cena [PLN]",
        "Total offer price in PLN, raw `price`. Target of the model.",
        bounds=PRICE_BOUNDS,
    ),
)

COLUMNS_BY_NAME: dict[str, ColumnSpec] = {column.name: column for column in COLUMNS}

#: Model inputs, in the exact order the feature builder (T07) must return.
FEATURE_COLUMNS: tuple[str, ...] = tuple(
    column.name for column in COLUMNS if column.role is Role.FEATURE
)
TARGET_COLUMN = "price"
KEY_COLUMNS: tuple[str, ...] = tuple(
    column.name for column in COLUMNS if column.role is Role.KEY
)

#: Columns derived from the target - never allowed among the features.
FORBIDDEN_FEATURES: tuple[str, ...] = ("price", "price_per_sqm")


def get_column(name: str) -> ColumnSpec:
    """Return the contract entry of a processed column.

    Args:
        name: column name, e.g. ``square_meters``.

    Returns:
        ColumnSpec: the column specification.

    Raises:
        KeyError: if the column is not part of the contract.
    """
    try:
        return COLUMNS_BY_NAME[name]
    except KeyError:
        raise KeyError(f"Column {name!r} is not part of the data contract") from None
