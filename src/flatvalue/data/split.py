"""Split the processed data into monthly batches and compute the data version (T08).

Writes ``data/batches/YYYY-MM.parquet`` plus ``manifest.json`` with the row count
and SHA-256 of every batch. The data version of a model is a hash of the
batches in its training window, so the same files always give the same version.
"""

import argparse
import hashlib
import json
import logging
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from flatvalue.data.features import DEFAULT_TRAIN_CONFIG, load_training_window

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "features.parquet"

DEFAULT_BATCHES_DIR = PROJECT_ROOT / "data" / "batches"

DEFAULT_INCOMING_DIR = PROJECT_ROOT / "data" / "incoming"

MANIFEST_NAME = "manifest.json"

MONTH_COLUMN = "month"

# Short enough to read in MLflow and the API response, long enough to be unique.
DATA_VERSION_LENGTH = 12


@dataclass(frozen=True)
class BatchInfo:
    """One monthly batch file listed in the manifest."""

    file: str
    rows: int
    sha256: str


@dataclass(frozen=True)
class Manifest:
    """Row counts and hashes of all monthly batches, keyed by ``YYYY-MM``."""

    batches: dict[str, BatchInfo]

    @property
    def total_rows(self) -> int:
        """Number of rows in all batches together."""
        return sum(batch.rows for batch in self.batches.values())

    def months(self, start: str, end: str) -> list[str]:
        """Return the batch months between ``start`` and ``end``, inclusive."""
        selected = sorted(month for month in self.batches if start <= month <= end)
        if not selected:
            raise ValueError(f"no batches between {start} and {end}")
        return selected

    def save(self, path: Path) -> None:
        """Write the manifest as JSON."""
        payload = {
            "total_rows": self.total_rows,
            "batches": {month: asdict(info) for month, info in self.batches.items()},
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        """Read a manifest written by :meth:`save`."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            batches={
                month: BatchInfo(**info) for month, info in payload["batches"].items()
            }
        )


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_batches(frame: pd.DataFrame, out_dir: Path) -> Manifest:
    """Write one parquet file per month and the manifest that lists them."""
    if MONTH_COLUMN not in frame.columns:
        raise ValueError(f"input has no {MONTH_COLUMN!r} column")
    if frame[MONTH_COLUMN].isna().any():
        raise ValueError(f"rows with a missing {MONTH_COLUMN!r} cannot be batched")
    if frame.empty:
        raise ValueError("no rows to split into batches")

    out_dir.mkdir(parents=True, exist_ok=True)
    batches = {}
    for month, batch in frame.groupby(MONTH_COLUMN, sort=True, observed=True):
        path = out_dir / f"{month}.parquet"
        batch.reset_index(drop=True).to_parquet(path, index=False)
        batches[str(month)] = BatchInfo(path.name, len(batch), file_sha256(path))
    manifest = Manifest(batches)
    manifest.save(out_dir / MANIFEST_NAME)
    return manifest


def data_version(manifest: Manifest, months: list[str]) -> str:
    """Hash the given batches into one short data version string."""
    missing = sorted(set(months) - set(manifest.batches))
    if missing:
        raise ValueError(f"months not in the manifest: {missing}")
    lines = "".join(
        f"{month}:{manifest.batches[month].sha256}\n" for month in sorted(months)
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()[:DATA_VERSION_LENGTH]


def load_batches(batches_dir: Path, months: list[str]) -> pd.DataFrame:
    """Read the given batches, checking each file against the manifest hash."""
    manifest = Manifest.load(batches_dir / MANIFEST_NAME)
    frames = []
    for month in months:
        if month not in manifest.batches:
            raise ValueError(f"batch {month} is not in the manifest")
        info = manifest.batches[month]
        path = batches_dir / info.file
        if file_sha256(path) != info.sha256:
            raise ValueError(f"{path} does not match its manifest hash")
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def training_data_version(
    batches_dir: Path = DEFAULT_BATCHES_DIR,
    train_config: Path = DEFAULT_TRAIN_CONFIG,
) -> str:
    """Return the data version of the training window in ``configs/train.yaml``."""
    manifest = Manifest.load(batches_dir / MANIFEST_NAME)
    start, end = load_training_window(train_config)
    return data_version(manifest, manifest.months(start, end))


def simulate_new_batch(
    month: str,
    batches_dir: Path = DEFAULT_BATCHES_DIR,
    incoming_dir: Path = DEFAULT_INCOMING_DIR,
) -> Path:
    """Copy one monthly batch to ``data/incoming/`` as if it had just arrived."""
    manifest = Manifest.load(batches_dir / MANIFEST_NAME)
    if month not in manifest.batches:
        raise ValueError(f"batch {month} is not in the manifest")
    incoming_dir.mkdir(parents=True, exist_ok=True)
    target = incoming_dir / manifest.batches[month].file
    shutil.copyfile(batches_dir / manifest.batches[month].file, target)
    return target


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser for the batching entry point."""
    parser = argparse.ArgumentParser(
        prog="flatvalue.data.split",
        description="Split features.parquet into monthly batches, "
        "or release one batch to data/incoming/.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Processed parquet from T07 (default: %(default)s).",
    )
    parser.add_argument(
        "--batches-dir",
        default=str(DEFAULT_BATCHES_DIR),
        help="Directory for the batches and manifest (default: %(default)s).",
    )
    parser.add_argument(
        "--train-config",
        default=str(DEFAULT_TRAIN_CONFIG),
        help="Yaml with the training window (default: %(default)s).",
    )
    parser.add_argument(
        "--release",
        metavar="YYYY-MM",
        help="Instead of splitting, copy this batch to --incoming-dir.",
    )
    parser.add_argument(
        "--incoming-dir",
        default=str(DEFAULT_INCOMING_DIR),
        help="Where --release puts the batch (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the batching routine."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    batches_dir = Path(args.batches_dir)
    try:
        if args.release:
            target = simulate_new_batch(
                args.release, batches_dir, Path(args.incoming_dir)
            )
            logger.info("released batch %s to %s", args.release, target)
            return 0
        manifest = write_batches(pd.read_parquet(args.input), batches_dir)
        version = training_data_version(batches_dir, Path(args.train_config))
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    logger.info(
        "wrote %d batches (%d rows) to %s",
        len(manifest.batches),
        manifest.total_rows,
        batches_dir,
    )
    logger.info("training data version: %s", version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
