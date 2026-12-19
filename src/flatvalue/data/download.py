"""Download the monthly sale files from Kaggle to ``data/raw/`` (T02)."""

import argparse
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_DATASET = "krzysztofjamroz/apartment-prices-in-poland"
DEFAULT_START_MONTH = "2023-08"
DEFAULT_END_MONTH = "2024-06"

SALES_FILE_TEMPLATE = "apartments_pl_{year}_{month}.csv"

USERNAME_ENV_KEY = "KAGGLE_USERNAME"
KEY_ENV_KEY = "KAGGLE_KEY"
TOKEN_ENV_KEY = "KAGGLE_API_TOKEN"
DATASET_ENV_KEY = "KAGGLE_DATASET"

_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")


class KaggleAuthError(RuntimeError):
    """Raised when no usable Kaggle credentials can be found."""


class KaggleDownloadError(RuntimeError):
    """Raised when the Kaggle CLI fails to download a dataset file."""


@dataclass(frozen=True)
class DownloadSummary:
    """Outcome of a single file within a download run."""

    file_name: str
    status: str
    rows: int
    size_mb: float


def load_project_env() -> None:
    """Load ``.env`` from the repository root; variables already set win."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
        logger.info("Loaded environment configuration from %s", env_path)


def describe_credentials() -> str:
    """Name the Kaggle credential source, checked in the order the CLI uses."""
    if os.environ.get(TOKEN_ENV_KEY):
        return f"{TOKEN_ENV_KEY} environment variable"
    if os.environ.get(USERNAME_ENV_KEY) and os.environ.get(KEY_ENV_KEY):
        return f"{USERNAME_ENV_KEY}/{KEY_ENV_KEY} environment variables"
    home = Path.home()
    if (home / ".kaggle" / "access_token").is_file():
        return "~/.kaggle/access_token file"
    if (home / ".kaggle" / "kaggle.json").is_file():
        return "~/.kaggle/kaggle.json file"
    raise KaggleAuthError(
        "No Kaggle credentials found. Copy `.env.example` to `.env` and set "
        f"{USERNAME_ENV_KEY} and {KEY_ENV_KEY} (create a token at "
        "https://www.kaggle.com/settings/api), or run `kaggle auth login`."
    )


def _parse_month(label: str) -> tuple[int, int]:
    match = _MONTH_RE.match(label)
    if not match or not 1 <= int(match.group(2)) <= 12:
        raise ValueError(f"Invalid month label {label!r}, expected YYYY-MM")
    return int(match.group(1)), int(match.group(2))


def month_range(start_month: str, end_month: str) -> list[tuple[int, int]]:
    """Generate the inclusive (year, month) pairs between two ``YYYY-MM`` labels."""
    start = _parse_month(start_month)
    end = _parse_month(end_month)
    if start > end:
        raise ValueError(f"Start month {start_month} is after end month {end_month}")
    months: list[tuple[int, int]] = []
    year, month = start
    while (year, month) <= end:
        months.append((year, month))
        month += 1
        if month > 12:
            year, month = year + 1, 1
    return months


def sales_file_names(start_month: str, end_month: str) -> list[str]:
    """Return the dataset file names of the monthly sale snapshots."""
    names: list[str] = []
    for year, month in month_range(start_month, end_month):
        names.append(SALES_FILE_TEMPLATE.format(year=year, month=f"{month:02d}"))
    return names


def run_kaggle_download(dataset: str, file_name: str, destination: Path) -> None:
    """Download a single dataset file with the Kaggle CLI."""
    command = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-f",
        file_name,
        "-p",
        str(destination),
        "--unzip",
        "-q",
    ]
    logger.info("Running: %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        raise KaggleDownloadError(
            f"Kaggle CLI failed for {file_name} "
            f"(exit code {result.returncode}): {details}"
        )


def count_csv_rows(path: Path) -> int:
    """Count the data rows of a CSV file, excluding the header line."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        line_count = sum(1 for _ in handle)
    return max(line_count - 1, 0)


def download_sales_files(
    dataset: str,
    start_month: str,
    end_month: str,
    raw_dir: Path,
) -> list[DownloadSummary]:
    """Download the monthly sale files, skipping those already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[DownloadSummary] = []
    for file_name in sales_file_names(start_month, end_month):
        target = raw_dir / file_name
        if target.is_file() and target.stat().st_size > 0:
            logger.info("Skipping %s (already present)", file_name)
            status = "skipped"
        else:
            run_kaggle_download(dataset, file_name, raw_dir)
            if not target.is_file():
                raise KaggleDownloadError(f"Expected file {target} was not created")
            status = "downloaded"
        summaries.append(
            DownloadSummary(
                file_name=file_name,
                status=status,
                rows=count_csv_rows(target),
                size_mb=round(target.stat().st_size / 1_000_000, 2),
            )
        )
    return summaries


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser for the download entry point."""
    parser = argparse.ArgumentParser(
        prog="flatvalue.data.download",
        description="Download monthly apartment sale offers from Kaggle to data/raw.",
    )
    parser.add_argument(
        "--dataset",
        default=os.environ.get(DATASET_ENV_KEY, DEFAULT_DATASET),
        help="Kaggle dataset ref (default: %(default)s; override: KAGGLE_DATASET).",
    )
    parser.add_argument(
        "--start-month",
        default=DEFAULT_START_MONTH,
        help="First month to download, YYYY-MM (default: %(default)s).",
    )
    parser.add_argument(
        "--end-month",
        default=DEFAULT_END_MONTH,
        help="Last month to download, YYYY-MM (default: %(default)s).",
    )
    parser.add_argument(
        "--raw-dir",
        default=str(PROJECT_ROOT / "data" / "raw"),
        help="Target directory for the raw CSV files (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the download routine."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    load_project_env()
    args = build_parser().parse_args(argv)

    try:
        auth_source = describe_credentials()
    except KaggleAuthError as exc:
        logger.error("%s", exc)
        return 2

    logger.info("Kaggle credentials: %s", auth_source)
    logger.info(
        "Dataset: %s (months %s..%s)", args.dataset, args.start_month, args.end_month
    )

    try:
        summaries = download_sales_files(
            args.dataset,
            args.start_month,
            args.end_month,
            Path(args.raw_dir),
        )
    except (KaggleDownloadError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    total_rows = sum(item.rows for item in summaries)
    for item in summaries:
        logger.info(
            "%-28s %-12s %8d rows  %8.2f MB",
            item.file_name,
            item.status,
            item.rows,
            item.size_mb,
        )
    logger.info("Done: %d files, %d rows in total.", len(summaries), total_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
