"""Clean the raw monthly sale files into one interim dataset (T06).

Implements the cleaning rules R1-R9 proposed by the T02 EDA
(``notebooks/01_eda.ipynb``, section 9): cross-month deduplication,
hard range filters and a city whitelist. Thresholds live in
``configs/data.yaml`` - never in code; a test keeps the range values in
sync with ``flatvalue.data.contract`` (the single source of truth).

``clean.parquet`` still uses the raw column names; renaming to the
processed contract columns is the job of ``flatvalue.data.features`` (T07).

Usage::

    python -m flatvalue.data.clean
    python -m flatvalue.data.clean --raw-dir data/raw --out data/interim/clean.parquet
"""

import argparse
import logging
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import yaml

from flatvalue.data.contract import CITY_LABELS, Bounds

logger = logging.getLogger(__name__)

#: Repository root, derived from this file location (``src/flatvalue/data/``).
PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: Default path of the cleaning configuration.
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"

#: Raw column that identifies an offer across the monthly snapshots.
ID_COLUMN = "id"

#: Column rule labels for the drop log (EDA section 9 numbering).
RANGE_RULE_LABELS = {
    "squareMeters": "R2_square_meters_out_of_range",
    "rooms": "R6_rooms_out_of_range",
    "floor": "R6_floor_out_of_range",
    "floorCount": "R6_floor_count_out_of_range",
    "buildYear": "R6_build_year_out_of_range",
    "price": "R3_price_out_of_range",
}

#: Columns coerced to numeric on read (stray text becomes NaN, then the
#: missing-value rules decide the row's fate).
NUMERIC_COLUMNS = (
    "squareMeters",
    "rooms",
    "floor",
    "floorCount",
    "buildYear",
    "centreDistance",
    "schoolDistance",
    "clinicDistance",
    "postOfficeDistance",
    "kindergartenDistance",
    "restaurantDistance",
    "collegeDistance",
    "pharmacyDistance",
    "price",
)

#: Canonical rule keys used in the drop log.
RULE_DUPLICATES = "R1_duplicates_across_months"
RULE_PRICE_PER_M2_HIGH = "R4_price_per_m2_too_high"
RULE_PRICE_PER_M2_LOW = "R5_price_per_m2_too_low"
RULE_CITY_WHITELIST = "R9_city_not_whitelisted"


@dataclass(frozen=True)
class CleaningConfig:
    """Paths and thresholds of one cleaning run."""

    raw_dir: Path
    file_pattern: str
    output: Path
    critical_columns: tuple[str, ...]
    range_filters: dict[str, Bounds]
    price_per_m2: Bounds


@dataclass(frozen=True)
class CleaningReport:
    """Outcome of a cleaning run.

    Attributes:
        rows_in: rows read from the raw files.
        rows_out: rows that survived every rule.
        dropped: per-rule count of dropped rows.
        output: path of the written parquet file.
    """

    rows_in: int
    rows_out: int
    dropped: dict[str, int]
    output: Path


def _parse_bounds(entry: dict) -> Bounds:
    """Turn one yaml range entry into a :class:`contract.Bounds`.

    Args:
        entry: mapping with ``min``/``max`` and optional ``min_exclusive``.

    Returns:
        Bounds: the parsed range.

    Raises:
        ValueError: if ``min``/``max`` are missing.
    """
    if "min" not in entry or "max" not in entry:
        raise ValueError(f"range filter entry needs min and max, got {entry}")
    return Bounds(
        min_value=float(entry["min"]),
        max_value=float(entry["max"]),
        min_exclusive=bool(entry.get("min_exclusive", False)),
    )


def load_config(path: Path) -> CleaningConfig:
    """Read the cleaning configuration from ``configs/data.yaml``.

    Args:
        path: path to the yaml file.

    Returns:
        CleaningConfig: validated configuration.

    Raises:
        ValueError: if a required section or key is missing.
    """
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not contain a yaml mapping")

    io_section = raw.get("io", {})
    out_path = io_section.get("output")
    if not out_path:
        raise ValueError(f"{path} is missing io.output")
    return CleaningConfig(
        raw_dir=Path(io_section.get("raw_dir", "data/raw")),
        file_pattern=io_section.get("file_pattern", "apartments_pl_*.csv"),
        output=Path(out_path),
        critical_columns=tuple(raw.get("critical_columns", ())),
        range_filters={
            column: _parse_bounds(entry)
            for column, entry in (raw.get("range_filters") or {}).items()
        },
        price_per_m2=_parse_bounds(raw.get("price_per_m2", {})),
    )


def iter_monthly_files(config: CleaningConfig) -> list[Path]:
    """List the raw snapshot files to clean, oldest month first.

    Args:
        config: cleaning configuration.

    Returns:
        list[Path]: matching files, sorted by name.

    Raises:
        ValueError: if the raw glob found no files.
    """
    files = sorted(config.raw_dir.glob(config.file_pattern))
    if not files:
        raise ValueError(
            f"no files matching {config.file_pattern!r} in {config.raw_dir}"
        )
    return files


def read_month(path: Path) -> pd.DataFrame:
    """Load one monthly snapshot and tag it with the ``month`` column.

    The month is parsed from the file name (``apartments_pl_YYYY_MM.csv``).

    Args:
        path: path to the raw CSV file.

    Returns:
        pd.DataFrame: rows of the file plus the leading ``month`` column.
    """
    frame = pd.read_csv(path)
    parts = path.stem.split("_")
    month = f"{parts[-2]}-{parts[-1]}"
    frame.insert(0, "month", month)

    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "city" in frame.columns:
        frame["city"] = frame["city"].astype("string").str.strip()
    return frame


def load_raw_frame(config: CleaningConfig) -> pd.DataFrame:
    """Read and concatenate every monthly snapshot into one frame.

    Args:
        config: cleaning configuration.

    Returns:
        pd.DataFrame: all raw rows, ``month``-tagged, oldest month first.
    """
    frames = [read_month(path) for path in iter_monthly_files(config)]
    return pd.concat(frames, ignore_index=True)


def dedupe_across_months(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop repeated offers that sit in several monthly snapshots (rule R1).

    An offer is identified by its ``id`` alone. Sellers change the price
    while the listing is up, so comparing whole rows would keep the same
    apartment several times and leak it from the training months into the
    evaluation month. The earliest occurrence wins (files are read in month
    order).

    Args:
        frame: raw rows with an ``id`` column, oldest month first.

    Returns:
        tuple[pd.DataFrame, int]: deduplicated frame and the drop count.

    Raises:
        ValueError: if the ``id`` column is missing.
    """
    if ID_COLUMN not in frame.columns:
        raise ValueError(f"raw data has no {ID_COLUMN!r} column to deduplicate by")
    deduplicated = frame.drop_duplicates(subset=ID_COLUMN, keep="first")
    return deduplicated, len(frame) - len(deduplicated)


def _within_bounds(values: pd.Series, bounds: Bounds) -> pd.Series:
    """Boolean mask of values inside the range (NaN counts as outside).

    Args:
        values: numeric series.
        bounds: allowed range.

    Returns:
        pd.Series: True where ``bounds`` allows the value.
    """
    lower = (
        values > bounds.min_value
        if bounds.min_exclusive
        else values >= bounds.min_value
    )
    return lower & (values <= bounds.max_value)


def drop_out_of_range(
    frame: pd.DataFrame,
    column: str,
    bounds: Bounds,
    rule_label: str,
    counts: dict[str, int],
) -> pd.DataFrame:
    """Drop rows whose ``column`` falls outside ``bounds``.

    Only present values are judged; NaN passes through to the imputation
    step (rule R8 lives in T07).

    Args:
        frame: rows to filter.
        column: column to check.
        bounds: allowed range.
        rule_label: log key for the drop count.
        counts: drop log updated in place.

    Returns:
        pd.DataFrame: rows with in-range or missing ``column``.
    """
    if column not in frame.columns:
        return frame
    outside = frame[column].notna() & ~_within_bounds(frame[column], bounds)
    dropped = int(outside.sum())
    if dropped:
        counts[rule_label] = counts.get(rule_label, 0) + dropped
    return frame[~outside]


def drop_missing_critical(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    counts: dict[str, int],
) -> pd.DataFrame:
    """Drop rows with a missing value in any critical column (rule R7).

    Args:
        frame: rows to filter.
        columns: critical column names.
        counts: drop log updated in place.

    Returns:
        pd.DataFrame: rows complete in every critical column.
    """
    for column in columns:
        if column not in frame.columns:
            continue
        missing = frame[column].isna()
        dropped = int(missing.sum())
        if dropped:
            label = f"R7_missing_{column}"
            counts[label] = counts.get(label, 0) + dropped
        frame = frame[~missing]
    return frame


def apply_city_whitelist(frame: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    """Keep only rows from the whitelisted dataset cities (rule R9).

    The whitelist comes from ``contract.City`` so it cannot drift from the
    data contract.

    Args:
        frame: rows to filter.
        counts: drop log updated in place.

    Returns:
        pd.DataFrame: rows with a known city.
    """
    if "city" not in frame.columns:
        return frame
    allowed = {city.value for city in CITY_LABELS}
    unknown = ~frame["city"].isin(allowed)
    dropped = int(unknown.sum())
    if dropped:
        counts[RULE_CITY_WHITELIST] = counts.get(RULE_CITY_WHITELIST, 0) + dropped
    return frame[~unknown]


def drop_price_per_sqm_outliers(
    frame: pd.DataFrame,
    bounds: Bounds,
    counts: dict[str, int],
) -> pd.DataFrame:
    """Drop implausible price-per-m2 rows (EDA rules R4/R5).

    ``price / squareMeters`` is used only as a plausibility filter here -
    never as a model feature (target leakage, PLAN.md section 3.5).

    Args:
        frame: rows to filter.
        bounds: allowed price-per-m2 range in PLN.
        counts: drop log updated in place.

    Returns:
        pd.DataFrame: rows whose price per m2 sits inside the window.
    """
    if "price" not in frame.columns or "squareMeters" not in frame.columns:
        return frame
    per_sqm = frame["price"] / frame["squareMeters"]
    too_high = per_sqm > bounds.max_value
    too_low = per_sqm < bounds.min_value
    dropped_high = int(too_high.sum())
    if dropped_high:
        counts[RULE_PRICE_PER_M2_HIGH] = counts.get(RULE_PRICE_PER_M2_HIGH, 0) + (
            dropped_high
        )
    dropped_low = int(too_low.sum())
    if dropped_low:
        counts[RULE_PRICE_PER_M2_LOW] = counts.get(RULE_PRICE_PER_M2_LOW, 0) + (
            dropped_low
        )
    return frame[~(too_high | too_low)]


def clean(config: CleaningConfig) -> CleaningReport:
    """Run every cleaning rule and write the interim parquet file.

    Args:
        config: paths and thresholds of the run.

    Returns:
        CleaningReport: row counts, per-rule drop log, output path.
    """
    frame = load_raw_frame(config)
    rows_in = len(frame)
    counts: dict[str, int] = {}

    frame, duplicates = dedupe_across_months(frame)
    if duplicates:
        counts[RULE_DUPLICATES] = duplicates
    frame = drop_missing_critical(frame, config.critical_columns, counts)
    for column, bounds in config.range_filters.items():
        label = RANGE_RULE_LABELS.get(column, f"R6_{column}_out_of_range")
        frame = drop_out_of_range(frame, column, bounds, label, counts)
    frame = apply_city_whitelist(frame, counts)
    frame = drop_price_per_sqm_outliers(frame, config.price_per_m2, counts)

    config.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(config.output, index=False)

    for rule, dropped in counts.items():
        if dropped:
            logger.info("dropped %d rows: %s", dropped, rule)
    report = CleaningReport(
        rows_in=rows_in,
        rows_out=len(frame),
        dropped=counts,
        output=config.output,
    )
    logger.info(
        "cleaned %s: %d rows kept, %d dropped, written to %s",
        config.file_pattern,
        report.rows_out,
        sum(counts.values()),
        config.output,
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser for the cleaning entry point.

    Returns:
        argparse.ArgumentParser: configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="flatvalue.data.clean",
        description="Clean raw monthly snapshots into data/interim/clean.parquet.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Cleaning configuration yaml (default: %(default)s).",
    )
    parser.add_argument(
        "--raw-dir",
        default=None,
        help="Override io.raw_dir from the config.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Override io.output from the config.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the cleaning routine.

    Args:
        argv: optional argument vector (defaults to ``sys.argv[1:]``).

    Returns:
        int: process exit code (0 on success, 2 on errors).
    """
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    config = load_config(Path(args.config))
    if args.raw_dir:
        config = replace(config, raw_dir=Path(args.raw_dir))
    if args.out:
        config = replace(config, output=Path(args.out))
    try:
        clean(config)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
