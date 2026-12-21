"""Append-only log of every ``/predict`` call (T17).

Each JSONL line ties one prediction to its model and data versions, so any
answer can be audited or replayed later. The file lives on a volume and its
path comes from ``FLATVALUE_PREDICTION_LOG`` (empty value disables logging).
"""

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from flatvalue.app.api.model_loader import Prediction
from flatvalue.app.api.schemas import ApartmentFeatures

logger = logging.getLogger(__name__)

LOG_ENV = "FLATVALUE_PREDICTION_LOG"

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DEFAULT_LOG_PATH = PROJECT_ROOT / "data" / "predictions.jsonl"


@dataclass(frozen=True)
class PredictionRecord:
    """One logged prediction: input, answer and the versions behind it."""

    request_id: str
    timestamp: str
    input: dict[str, Any]
    price_pln: float
    model_version: str
    data_version: str


class JsonlPredictionLog:
    """Append-only JSONL file; one line per prediction."""

    def __init__(self, path: Path) -> None:
        """Store the log file location."""
        self._path = path

    def log(
        self, request_id: str, features: ApartmentFeatures, prediction: Prediction
    ) -> None:
        """Append one record; a broken log must not kill a prediction."""
        record = PredictionRecord(
            request_id=request_id,
            timestamp=datetime.now(UTC).isoformat(),
            input=features.model_dump(),
            price_pln=prediction.price_pln,
            model_version=prediction.model_version,
            data_version=prediction.data_version,
        )
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(record)) + "\n")
        except OSError:
            logger.warning("cannot write the prediction log to %s", self._path)

    def read_all(self) -> list[PredictionRecord]:
        """All records, oldest first (inspection and test helper)."""
        if not self._path.exists():
            return []
        lines = self._path.read_text(encoding="utf-8").splitlines()
        return [PredictionRecord(**json.loads(line)) for line in lines if line.strip()]


def get_prediction_log() -> JsonlPredictionLog | None:
    """Log chosen by ``FLATVALUE_PREDICTION_LOG``.

    Returns:
        JsonlPredictionLog | None: the default ``data/predictions.jsonl`` when
        the variable is unset, the given path when set, and ``None`` when the
        variable is set to an empty value (logging disabled).
    """
    raw = os.environ.get(LOG_ENV)
    if raw is None:
        return JsonlPredictionLog(DEFAULT_LOG_PATH)
    path = raw.strip()
    if not path:
        return None
    return JsonlPredictionLog(Path(path))
