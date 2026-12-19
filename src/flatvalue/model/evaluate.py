"""Time-based evaluation metrics (MAE, MAPE) shared by all models.

Models are always scored on a month later than their training window.
The baseline (T10) uses :func:`regression_metrics`; T11 builds on it.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

WINDOW_KEYS = ("train_start", "train_end", "eval_month")


@dataclass(frozen=True)
class TimeWindow:
    """Training months (inclusive range) and the later month used for scoring."""

    train_start: str
    train_end: str
    eval_month: str

    def __post_init__(self) -> None:
        """Reject windows that would score a model on its own training data."""
        if not self.train_start <= self.train_end < self.eval_month:
            raise ValueError(
                "expected train_start <= train_end < eval_month, got "
                f"{self.train_start}, {self.train_end}, {self.eval_month}"
            )


def load_window(path: Path) -> TimeWindow:
    """Read ``window`` from ``configs/train.yaml``."""
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    window = config.get("window", {})
    missing = [key for key in WINDOW_KEYS if key not in window]
    if missing:
        raise ValueError(f"{path} is missing window keys: {missing}")
    return TimeWindow(*(str(window[key]) for key in WINDOW_KEYS))


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return MAE and RMSE in PLN, MAPE as a fraction (0.12 = 12%) and R2."""
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }
