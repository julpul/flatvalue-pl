from pathlib import Path

import pytest

from flatvalue.model import evaluate


def test_metrics_values() -> None:
    metrics = evaluate.regression_metrics([100.0, 200.0], [110.0, 180.0])
    assert metrics["mae"] == pytest.approx(15.0)
    assert metrics["mape"] == pytest.approx((0.1 + 0.1) / 2)
    assert metrics["rmse"] == pytest.approx(((100 + 400) / 2) ** 0.5)
    assert set(metrics) == {"mae", "mape", "rmse", "r2"}


def test_perfect_prediction() -> None:
    metrics = evaluate.regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["mae"] == 0
    assert metrics["r2"] == 1


def test_metrics_reject_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        evaluate.regression_metrics([1.0, 2.0], [1.0])


def test_metrics_reject_empty() -> None:
    with pytest.raises(ValueError):
        evaluate.regression_metrics([], [])


def write_window(path: Path, **window: str) -> Path:
    lines = "".join(f'  {key}: "{value}"\n' for key, value in window.items())
    path.write_text(f"window:\n{lines}", encoding="utf-8")
    return path


def test_load_window(tmp_path: Path) -> None:
    path = write_window(
        tmp_path / "train.yaml",
        train_start="2023-08",
        train_end="2023-12",
        eval_month="2024-01",
    )
    assert evaluate.load_window(path) == evaluate.TimeWindow(
        "2023-08", "2023-12", "2024-01"
    )


def test_load_window_requires_eval_month(tmp_path: Path) -> None:
    path = write_window(tmp_path / "train.yaml", train_start="2023-08", train_end="x")
    with pytest.raises(ValueError, match="eval_month"):
        evaluate.load_window(path)


def test_eval_month_must_follow_training() -> None:
    with pytest.raises(ValueError, match="train_end < eval_month"):
        evaluate.TimeWindow("2023-08", "2024-01", "2023-12")


def test_project_window_is_valid() -> None:
    config = Path(__file__).resolve().parents[1] / "configs" / "train.yaml"
    window = evaluate.load_window(config)
    assert window.train_end < window.eval_month
