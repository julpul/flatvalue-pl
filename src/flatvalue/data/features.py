"""Feature engineering for the apartment price model (T07).

Reads ``data/interim/clean.parquet`` produced by :mod:`flatvalue.data.clean`
(T06) and writes ``data/processed/features.parquet`` matching the data
contract (:mod:`flatvalue.data.contract`, ``docs/data_contract.md``): contract
column names, dtypes and order, with no missing values.

Two steps, so that training and the API compute features identically:

1. :func:`fit_imputation` learns medians from the training months only and
   saves them to ``data/processed/imputation.json``.
2. :func:`build_features` uses those medians to turn raw rows into features -
   a whole monthly batch or a single API request.

Missing values (EDA rule R8): numbers get the median of their city, amenity
flags become False. Price per m2 is never a feature (target leakage).
The offer year comes from ``month``; the API passes the current month.
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import yaml

from flatvalue.data import contract

logger = logging.getLogger(__name__)

#: Repository root, derived from this file location (``src/flatvalue/data/``).
PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: Default input produced by the T06 cleaning step.
DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "clean.parquet"

#: Default output consumed by the training pipeline (T10/T11).
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "features.parquet"

#: Default file with the medians, loaded later together with the model.
DEFAULT_STATS = PROJECT_ROOT / "data" / "processed" / "imputation.json"

#: Training configuration; its window decides which months the medians use.
DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"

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
RAW_TO_PROCESSED = {raw: processed for processed, raw in PROCESSED_TO_RAW.items()}

#: Raw columns every input must carry. ``price`` is left out on purpose.
REQUIRED_RAW_COLUMNS = (
    "month",
    "buildYear",
    *(raw for raw in PROCESSED_TO_RAW.values() if raw != contract.TARGET_COLUMN),
)

#: Raw numeric columns that may be missing and are filled with medians.
IMPUTED_RAW_COLUMNS = (
    "buildYear",
    "floor",
    "floorCount",
    "centreDistance",
    *(raw for _, raw in contract.POI_DISTANCES.values()),
)

#: All contract cities, so one request gets the same encoding as a full batch.
CITY_DTYPE = pd.CategoricalDtype([city.value for city in contract.City])


@dataclass(frozen=True)
class ImputationStats:
    """Medians learned from the training months, used to fill missing values.

    They are computed once (:func:`fit_imputation`) and then reused for every
    later batch and API request: a single apartment has no median of its own.
    """

    by_city: dict[str, dict[str, float]]
    overall: dict[str, float]

    def save(self, path: Path) -> None:
        """Write the medians to a JSON file.

        Args:
            path: target file; its directory is created when missing.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ImputationStats":
        """Read medians written by :meth:`save`.

        Args:
            path: JSON file to read.

        Returns:
            ImputationStats: the stored medians.
        """
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Fail with a readable message if raw columns are missing.

    Args:
        frame: rows to check.
        columns: raw column names that must be present.

    Raises:
        ValueError: if any column is missing.
    """
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"input is missing raw columns: {missing}")


def fit_imputation(frame: pd.DataFrame) -> ImputationStats:
    """Learn the medians that fill missing values (rule R8).

    Pass only the training months, so nothing leaks from later batches.

    Args:
        frame: cleaned training rows with raw column names.

    Returns:
        ImputationStats: per-city medians, plus overall medians as fallback.

    Raises:
        ValueError: if there are no rows, or a column is missing or empty -
            inventing numbers would hide a data bug.
    """
    _require_columns(frame, ("city", *IMPUTED_RAW_COLUMNS))
    if frame.empty:
        raise ValueError("no training rows to compute medians from")
    numeric = frame[list(IMPUTED_RAW_COLUMNS)].apply(pd.to_numeric)
    overall = numeric.median()
    empty = sorted(overall[overall.isna()].index)
    if empty:
        raise ValueError(f"cannot compute medians, columns are empty: {empty}")
    by_city = numeric.groupby(frame["city"].astype(str)).median().fillna(overall)
    return ImputationStats(
        by_city=by_city.to_dict(orient="index"), overall=overall.to_dict()
    )


def _fill_missing(frame: pd.DataFrame, stats: ImputationStats) -> pd.DataFrame:
    """Fill missing numbers with the city median, else the overall median.

    Args:
        frame: rows with raw column names.
        stats: medians from :func:`fit_imputation`.

    Returns:
        pd.DataFrame: a copy without missing values in the imputed columns.
    """
    filled = frame.copy()
    for column in IMPUTED_RAW_COLUMNS:
        city_medians = {city: row[column] for city, row in stats.by_city.items()}
        filled[column] = (
            pd.to_numeric(frame[column])
            .astype("float64")
            .fillna(frame["city"].map(city_medians).astype("float64"))
            .fillna(stats.overall[column])
        )
    return filled


def _building_age(frame: pd.DataFrame) -> pd.Series:
    """Compute offer year minus ``buildYear``, clipped at 0 for pre-sale offers.

    Args:
        frame: rows with ``month`` (``YYYY-MM``) and a complete ``buildYear``.

    Returns:
        pd.Series: building age in years.
    """
    offer_year = frame["month"].astype("string").str.slice(0, 4).astype("int64")
    return (offer_year - frame["buildYear"]).clip(lower=0)


def _to_flag(values: pd.Series) -> pd.Series:
    """Map an amenity column to booleans.

    The raw files say ``yes``/``no``, an API request says ``True``/``False``.
    Missing values count as "no" (see the data contract).

    Args:
        values: raw amenity column.

    Returns:
        pd.Series: bool column.
    """
    text = values.astype("string").str.strip().str.lower()
    return text.isin(["yes", "true"]).astype("bool")


def _check_cities(cities: pd.Series) -> None:
    """Reject missing and unknown cities.

    Args:
        cities: raw ``city`` column.

    Raises:
        ValueError: if a city is missing or not in the data contract.
    """
    if cities.isna().any():
        raise ValueError("rows with a missing city cannot be featurized (rule R7)")
    unknown = sorted(set(cities.astype(str)) - set(CITY_DTYPE.categories))
    if unknown:
        raise ValueError(f"unknown cities: {unknown}")


def build_features(frame: pd.DataFrame, stats: ImputationStats) -> pd.DataFrame:
    """Transform raw rows into the columns defined by the data contract.

    One function serves both training and the API, so the model always sees
    features computed the same way.

    Args:
        frame: cleaned rows with raw column names. ``price`` is optional: an
            API request does not have one.
        stats: medians from :func:`fit_imputation`.

    Returns:
        pd.DataFrame: contract columns, in contract order and with contract
        dtypes; without ``price`` if the input had none.

    Raises:
        ValueError: if raw columns are missing or a city is unknown.
    """
    _require_columns(frame, REQUIRED_RAW_COLUMNS)
    _check_cities(frame["city"])

    work = _fill_missing(frame, stats)
    work["building_age"] = _building_age(work)
    for _, raw in contract.AMENITIES.values():
        work[raw] = _to_flag(work[raw])
    work = work.rename(columns=RAW_TO_PROCESSED)

    columns = [column for column in contract.COLUMNS if column.name in work.columns]
    dtypes = {column.name: column.dtype for column in columns} | {"city": CITY_DTYPE}
    return work[list(dtypes)].astype(dtypes).reset_index(drop=True)


def load_training_window(path: Path) -> tuple[str, str]:
    """Read the first and last training month from ``configs/train.yaml``.

    Args:
        path: path to the yaml file.

    Returns:
        tuple[str, str]: inclusive ``YYYY-MM`` bounds.

    Raises:
        ValueError: if the window is not defined.
    """
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    window = config.get("window", {})
    if not {"train_start", "train_end"} <= set(window):
        raise ValueError(f"{path} is missing window.train_start / window.train_end")
    return window["train_start"], window["train_end"]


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
    parser.add_argument(
        "--stats",
        default=str(DEFAULT_STATS),
        help="JSON file for the learned medians (default: %(default)s).",
    )
    parser.add_argument(
        "--train-config",
        default=str(DEFAULT_TRAIN_CONFIG),
        help="Yaml with the training window (default: %(default)s).",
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
        _require_columns(frame, ("month", contract.TARGET_COLUMN))
        start, end = load_training_window(Path(args.train_config))
        stats = fit_imputation(frame[frame["month"].between(start, end)])
        features = build_features(frame, stats)
        stats.save(Path(args.stats))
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
