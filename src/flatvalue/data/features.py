"""Feature engineering for the apartment price model (T07).

Reads ``data/interim/clean.parquet`` produced by :mod:`flatvalue.data.clean`
(T06) and writes ``data/processed/features.parquet`` matching the data
contract (:mod:`flatvalue.data.contract`, ``docs/data_contract.md``): contract
column names, dtypes and order, with no missing values.

:func:`build_features` is the single source of truth for model inputs. The
training pipeline calls it on the cleaned table; the API (T12) adapts a
validated ``ApartmentFeatures`` request into a one-row frame with raw column
names (renaming via :data:`PROCESSED_TO_RAW`) and pushes it through the same
function, so training and inference never drift apart.

Missing values follow EDA rule R8 (only non-critical columns - critical ones,
R7, are already gone after T06):

* ``buildYear`` -> per-city median (global median as last resort) -> used to
  compute ``building_age = offer year - buildYear``, clipped at 0 for
  pre-sale / pre-completion offers.
* ``floor``, ``floorCount``, ``centreDistance`` and the seven POI distance
  columns -> per-city median, global median as last resort.
* the three amenity columns: ``yes`` -> True, everything else (``no``,
  missing) -> False (contract docs).

Price per m2 is never a feature (target leakage, PLAN.md section 3.5); it
lives only in the T06 outlier filter. The offer year comes from the ``month``
column; API request rows are stamped with the current month by the caller.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from flatvalue.data import contract

logger = logging.getLogger(__name__)

#: Repository root, derived from this file location (``src/flatvalue/data/``).
PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: Default input produced by the T06 cleaning step.
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "clean.parquet"

#: Default output consumed by the training pipeline (T10/T11).
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "features.parquet"

#: Group column for the median imputations.
IMPUTE_GROUP = "city"

#: Processed column -> raw column rename table (shared with the API layer).
PROCESSED_TO_RAW = {
    "city": "city",
    "square_meters": "squareMeters",
    "rooms": "rooms",
    "floor": "floor",
    "floor_count": "floorCount",
    "centre_distance": "centreDistance",
    "price": "price",
    **{processed: raw for processed, (_, raw) in contract.POI_DISTANCES.items()},
    **{processed: raw for processed, (_, raw) in contract.AMENITIES.items()},
}

#: Raw column -> processed column (inverse of :data:`PROCESSED_TO_RAW`).
RAW_TO_CONTRACT = {raw: processed for processed, raw in PROCESSED_TO_RAW.items()}

#: Raw columns every input frame must carry (``building_age`` is derived).
REQUIRED_RAW_COLUMNS = ("month", "buildYear", *PROCESSED_TO_RAW.values())

#: Raw numeric columns imputed per city when missing.
IMPUTE_INT_RAW_COLUMNS = ("floor", "floorCount")
IMPUTE_FLOAT_RAW_COLUMNS = (
    "centreDistance",
    *(raw for _, raw in contract.POI_DISTANCES.values()),
)

#: Processed distance columns cast to float64.
DISTANCE_CONTRACT_COLUMNS = ("centre_distance", *contract.POI_DISTANCES)

#: Processed columns cast to int64.
INT_CONTRACT_COLUMNS = ("rooms", "floor", "floor_count", "building_age")

#: Processed columns cast to float64.
FLOAT_CONTRACT_COLUMNS = ("square_meters", "price", *DISTANCE_CONTRACT_COLUMNS)


def _impute_median(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Fill missing values of one column with the per-city median.

    The per-city median comes first; a global median fills the rest (whole
    groups without any valid value). An entirely empty column is an error -
    silently inventing numbers would hide a data bug.

    Args:
        frame: rows to impute (mutated in place).
        column: numeric column to fill.

    Returns:
        pd.DataFrame: the same frame with the column filled.

    Raises:
        ValueError: if the column is missing or fully NaN.
    """
    if column not in frame.columns:
        raise ValueError(f"input is missing raw column {column!r}")
    if frame[column].notna().all():
        return frame
    grouped = frame.groupby(IMPUTE_GROUP)[column].transform("median")
    filled = frame[column].fillna(grouped).fillna(frame[column].median())
    if filled.isna().any():
        raise ValueError(f"cannot impute {column!r}: the whole column is NaN")
    frame[column] = filled
    return frame


def add_building_age(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute ``building_age`` from the offer month and ``buildYear``.

    Missing ``buildYear`` values are imputed per city before the
    subtraction (rule R8). The age is clipped at 0 for pre-sale /
    pre-completion offers; upper plausibility is guaranteed by the T06
    ``buildYear`` range filter.

    Args:
        frame: cleaned rows with a ``month`` column (``YYYY-MM``).

    Returns:
        pd.DataFrame: the frame plus the int64 ``building_age`` column.
    """
    offer_years = pd.to_numeric(frame["month"].astype("string").str.slice(0, 4))
    frame = _impute_median(frame, "buildYear")
    build_years = pd.to_numeric(frame["buildYear"])
    age = (offer_years - build_years).clip(lower=0)
    frame["building_age"] = age.astype("int64")
    return frame


def map_amenities(frame: pd.DataFrame) -> pd.DataFrame:
    """Map the raw amenity flags to the contract booleans.

    ``yes`` becomes True; ``no``, missing and any other value become False
    (contract docs). The raw columns are dropped, the processed ones added.

    Args:
        frame: cleaned rows with the raw amenity columns.

    Returns:
        pd.DataFrame: the frame with bool amenity columns under contract
        names.
    """
    for processed, (_, raw) in contract.AMENITIES.items():
        if raw not in frame.columns:
            continue
        values = frame[raw].astype("string").str.strip().str.lower().fillna("")
        frame[processed] = values.eq("yes").astype("bool")
        frame = frame.drop(columns=raw)
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Transform raw cleaned rows into the processed contract frame.

    One call serves both the training pipeline and the API prediction path.
    The output has exactly the contract columns, in contract order, with
    contract dtypes and no missing values.

    Args:
        frame: cleaned rows with raw column names.

    Returns:
        pd.DataFrame: processed features, ordered like ``contract.COLUMNS``.

    Raises:
        ValueError: if required raw columns are missing, the city is
        unknown or missing, or a contract column would stay incomplete.
    """
    missing = [column for column in REQUIRED_RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"input is missing raw columns: {missing}")

    work = frame.copy()
    if work["city"].isna().any():
        raise ValueError("rows with a missing city cannot be featurized (rule R7)")

    work = add_building_age(work)
    work = map_amenities(work)
    for column in IMPUTE_INT_RAW_COLUMNS + IMPUTE_FLOAT_RAW_COLUMNS:
        work = _impute_median(work, column)

    work = work.rename(columns=RAW_TO_CONTRACT)

    contract_names = {column.name for column in contract.COLUMNS}
    incomplete = sorted(
        column
        for column in work.columns
        if column in contract_names and work[column].isna().any()
    )
    if incomplete:
        raise ValueError(f"missing values left in contract columns: {incomplete}")

    known_cities = {city.value for city in contract.CITY_LABELS}
    unknown = sorted(set(work["city"].astype("string")) - known_cities)
    if unknown:
        raise ValueError(f"unknown cities: {unknown}")

    work["city"] = work["city"].astype("category")
    for column in INT_CONTRACT_COLUMNS:
        work[column] = work[column].astype("int64")
    for column in FLOAT_CONTRACT_COLUMNS:
        work[column] = work[column].astype("float64")
    work["month"] = work["month"].astype("string")

    ordered = work[[column.name for column in contract.COLUMNS]]
    return ordered.reset_index(drop=True)


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser for the feature entry point.

    Returns:
        argparse.ArgumentParser: configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="flatvalue.data.features",
        description="Build data/processed/features.parquet from the cleaned data.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Cleaned parquet from T06 (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Processed parquet to write (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the feature routine.

    Args:
        argv: optional argument vector (defaults to ``sys.argv[1:]``).

    Returns:
        int: process exit code (0 on success, 2 on errors).
    """
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    try:
        frame = pd.read_parquet(args.input)
        features = build_features(frame)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        features.to_parquet(output, index=False)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    logger.info("wrote %d feature rows to %s", len(features), output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
