"""Validate a processed batch against the data contract (T09).

Types, ranges and the city list come from :mod:`flatvalue.data.contract`; only
the missing-value and duplicate thresholds live in ``configs/data.yaml``.
"""

import argparse
import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import yaml

from flatvalue.data import contract

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"

STATUS_OK = "OK"
STATUS_FAIL = "FAIL"

MISSING_CHECK = "max_missing_pct"
DUPLICATE_CHECK = "max_duplicate_pct"

MAX_EXAMPLES = 3


@dataclass(frozen=True)
class ValidationConfig:
    """Thresholds of the batch quality gate, in percent of rows."""

    max_missing_pct: float
    max_duplicate_pct: float


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of validating one batch; ``errors`` is empty when it passes."""

    batch: str
    status: str
    n_rows: int
    errors: tuple[dict[str, Any], ...] = ()

    @property
    def ok(self) -> bool:
        """Whether the batch passed every check."""
        return self.status == STATUS_OK

    def to_json(self) -> str:
        """Serialise the report as pretty-printed JSON."""
        payload = asdict(self)
        payload["errors"] = list(self.errors)
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def save(self, path: Path) -> None:
        """Write the report to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")


def load_validation_config(path: Path) -> ValidationConfig:
    """Read the ``validation`` section of ``configs/data.yaml``."""
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    section = raw.get("validation") if isinstance(raw, dict) else None
    if not isinstance(section, dict):
        raise ValueError(f"{path} is missing the validation section")
    missing = [key for key in (MISSING_CHECK, DUPLICATE_CHECK) if key not in section]
    if missing:
        raise ValueError(f"{path} is missing validation keys: {missing}")
    return ValidationConfig(
        max_missing_pct=float(section[MISSING_CHECK]),
        max_duplicate_pct=float(section[DUPLICATE_CHECK]),
    )


def _column_checks(spec: contract.ColumnSpec, max_missing_pct: float) -> list:
    checks = [
        pa.Check(
            lambda s: s.isna().mean() * 100 <= max_missing_pct,
            ignore_na=False,
            name=MISSING_CHECK,
        )
    ]
    if spec.bounds is not None:
        checks.append(
            pa.Check.in_range(
                spec.bounds.min_value,
                spec.bounds.max_value,
                include_min=not spec.bounds.min_exclusive,
            )
        )
    if spec.allowed_values is not None:
        checks.append(pa.Check.isin(list(spec.allowed_values)))
    return checks


def build_schema(config: ValidationConfig) -> pa.DataFrameSchema:
    """Build the Pandera schema of a processed batch from the data contract."""
    columns = {
        spec.name: pa.Column(
            spec.dtype,
            _column_checks(spec, config.max_missing_pct),
            nullable=True,
        )
        for spec in contract.COLUMNS
    }
    duplicates = pa.Check(
        lambda frame: frame.duplicated().mean() * 100 <= config.max_duplicate_pct,
        name=DUPLICATE_CHECK,
    )
    return pa.DataFrameSchema(columns, checks=[duplicates], strict=True)


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, bool | int | float | str) or value is None:
        return value
    return str(value)


def _describe(
    frame: pd.DataFrame, column: str | None, check: str, cases: pd.Series
) -> dict[str, Any]:
    examples = [
        _jsonable(value) for value in cases.drop_duplicates().head(MAX_EXAMPLES)
    ]
    failing = len(cases)
    if check == "column_in_dataframe":
        message = f"required column {cases.iloc[0]!r} is missing"
    elif check == "column_in_schema":
        message = f"unexpected column {cases.iloc[0]!r}"
    elif check.startswith("dtype("):
        message = f"column {column!r} has dtype {cases.iloc[0]}, expected {check}"
    elif check == MISSING_CHECK:
        failing = int(frame[column].isna().sum())
        message = (
            f"column {column!r} has {failing / len(frame):.1%} missing values, "
            "above the max_missing_pct limit"
        )
        examples = []
    elif check == DUPLICATE_CHECK:
        failing = int(frame.duplicated().sum())
        message = (
            f"{failing / len(frame):.1%} of rows are exact duplicates, "
            "above the max_duplicate_pct limit"
        )
        examples = []
    elif check.startswith("in_range"):
        bounds = check.removeprefix("in_range")
        message = f"column {column!r}: {failing} row(s) outside the range {bounds}"
    elif check.startswith("isin"):
        message = f"column {column!r}: {failing} row(s) with a value not allowed"
    else:
        message = f"column {column!r}: {failing} row(s) fail {check}"
    return {
        "column": column,
        "check": check,
        "message": message,
        "failing_rows": failing,
        "examples": examples,
    }


def _errors_from(frame: pd.DataFrame, exc: pa.errors.SchemaErrors) -> list[dict]:
    cases = exc.failure_cases.astype({"column": object, "check": str})
    return [
        _describe(
            frame, None if pd.isna(column) else column, check, group["failure_case"]
        )
        for (column, check), group in cases.groupby(
            ["column", "check"], dropna=False, sort=False
        )
    ]


def validate_batch(
    frame: pd.DataFrame,
    config: ValidationConfig | None = None,
    batch: str = "batch",
) -> ValidationReport:
    """Check a processed batch and return a report; never raises on bad data."""
    config = config or load_validation_config(DEFAULT_CONFIG_PATH)
    if frame.empty:
        return ValidationReport(
            batch=batch,
            status=STATUS_FAIL,
            n_rows=0,
            errors=(
                {
                    "column": None,
                    "check": "not_empty",
                    "message": "batch has no rows",
                    "failing_rows": 0,
                    "examples": [],
                },
            ),
        )
    try:
        build_schema(config).validate(frame, lazy=True)
    except pa.errors.SchemaErrors as exc:
        return ValidationReport(
            batch=batch,
            status=STATUS_FAIL,
            n_rows=len(frame),
            errors=tuple(_errors_from(frame, exc)),
        )
    return ValidationReport(batch=batch, status=STATUS_OK, n_rows=len(frame))


def report_path(batch_path: Path) -> Path:
    """Return where the report of a batch goes, e.g. ``2024-02.validation.json``."""
    return batch_path.with_suffix(".validation.json")


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser for the validation entry point."""
    parser = argparse.ArgumentParser(
        prog="flatvalue.data.validate",
        description="Validate a processed monthly batch against the data contract.",
    )
    parser.add_argument(
        "batch", help="Batch parquet, e.g. data/batches/2024-02.parquet."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Yaml with the validation thresholds (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Validate one batch, write the JSON report next to it; exit 1 on FAIL."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    batch_path = Path(args.batch)
    try:
        config = load_validation_config(Path(args.config))
        frame = pd.read_parquet(batch_path)
        report = validate_batch(frame, config, batch=batch_path.stem)
        out = report_path(batch_path)
        report.save(out)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    for error in report.errors:
        logger.warning("%s", error["message"])
    logger.info(
        "%s: %s (%d rows), report in %s",
        report.batch,
        report.status,
        report.n_rows,
        out,
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
