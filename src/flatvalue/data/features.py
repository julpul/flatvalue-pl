"""Turn cleaned rows into the model features defined by the data contract (T07)."""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import yaml

from flatvalue.data import contract

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INPUT = PROJECT_ROOT / "data" / "interim" / "clean.parquet"

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "features.parquet"

DEFAULT_STATS = PROJECT_ROOT / "data" / "processed" / "imputation.json"

DEFAULT_TRAIN_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"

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

RAW_TO_PROCESSED = {raw: processed for processed, raw in PROCESSED_TO_RAW.items()}

# No price here: an API request does not have one.
REQUIRED_RAW_COLUMNS = (
    "month",
    "buildYear",
    *(raw for raw in PROCESSED_TO_RAW.values() if raw != contract.TARGET_COLUMN),
)

IMPUTED_RAW_COLUMNS = (
    "buildYear",
    "floor",
    "floorCount",
    "centreDistance",
    *(raw for _, raw in contract.POI_DISTANCES.values()),
)

# Fixed list, so one request gets the same encoding as a full batch.
CITY_DTYPE = pd.CategoricalDtype([city.value for city in contract.City])


@dataclass(frozen=True)
class ImputationStats:
    """Medians learned from the training months, used to fill missing values."""

    by_city: dict[str, dict[str, float]]
    overall: dict[str, float]

    def save(self, path: Path) -> None:
        """Write the medians to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ImputationStats":
        """Read medians written by :meth:`save`."""
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"input is missing raw columns: {missing}")


def fit_imputation(frame: pd.DataFrame) -> ImputationStats:
    """Learn the fill-in medians; pass training months only to avoid leakage."""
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
    offer_year = frame["month"].astype("string").str.slice(0, 4).astype("int64")
    return (offer_year - frame["buildYear"]).clip(lower=0)


def _to_flag(values: pd.Series) -> pd.Series:
    # Raw files say yes/no, API requests say True/False.
    text = values.astype("string").str.strip().str.lower()
    return text.isin(["yes", "true"]).astype("bool")


def _check_cities(cities: pd.Series) -> None:
    if cities.isna().any():
        raise ValueError("rows with a missing city cannot be featurized (rule R7)")
    unknown = sorted(set(cities.astype(str)) - set(CITY_DTYPE.categories))
    if unknown:
        raise ValueError(f"unknown cities: {unknown}")


def build_features(frame: pd.DataFrame, stats: ImputationStats) -> pd.DataFrame:
    """Turn raw rows into contract columns; ``price`` is optional (API requests)."""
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
    """Read the first and last training month from ``configs/train.yaml``."""
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    window = config.get("window", {})
    if not {"train_start", "train_end"} <= set(window):
        raise ValueError(f"{path} is missing window.train_start / window.train_end")
    return window["train_start"], window["train_end"]


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser for the feature entry point."""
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
    """Run the feature routine."""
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
