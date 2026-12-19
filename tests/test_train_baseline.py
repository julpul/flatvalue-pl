from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from flatvalue.data import contract, split
from flatvalue.model import train_baseline
from flatvalue.model.evaluate import TimeWindow

PROJECT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "automl.yaml"


def processed_frame(months: list[str], rows_per_month: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = len(months) * rows_per_month
    cities = [city.value for city in contract.City]
    area = rng.uniform(25, 120, n)
    frame = pd.DataFrame(
        {
            "month": pd.array(np.repeat(months, rows_per_month), dtype="string"),
            "city": pd.Categorical(rng.choice(cities[:3], n), categories=cities),
            "square_meters": area,
            "rooms": rng.integers(1, 5, n),
            "floor": rng.integers(0, 10, n),
            "floor_count": rng.integers(10, 12, n),
            "building_age": rng.integers(0, 80, n),
            "centre_distance": rng.uniform(0, 10, n),
            **{name: rng.uniform(0, 3, n) for name in contract.POI_DISTANCES},
            **{name: rng.integers(0, 2, n).astype(bool) for name in contract.AMENITIES},
            "price": area * 12_000 + rng.normal(0, 20_000, n),
        }
    )
    return frame


@pytest.fixture
def batches_dir(tmp_path: Path) -> Path:
    out = tmp_path / "batches"
    split.write_batches(processed_frame(["2023-11", "2023-12", "2024-01"]), out)
    return out


def small_config(**changes: object) -> train_baseline.AutoMLConfig:
    config = train_baseline.AutoMLConfig(
        seed=42,
        sort_metric="MAE",
        models=("dummy", "lr"),
        fold_strategy="timeseries",
        folds=2,
        experiment="test",
        run_name="baseline",
    )
    return replace(config, **changes)


def test_project_config_loads() -> None:
    config = train_baseline.load_config(PROJECT_CONFIG)
    assert len(config.models) >= train_baseline.MIN_MODELS
    assert config.sort_metric == "MAE"
    assert config.fold_strategy == "timeseries"
    assert config.run_name == "baseline"


def test_config_needs_enough_models(tmp_path: Path) -> None:
    payload = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    payload["models"] = ["lr", "rf"]
    path = tmp_path / "automl.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="need >= 10"):
        train_baseline.load_config(path)


def test_config_reports_missing_keys(tmp_path: Path) -> None:
    path = tmp_path / "automl.yaml"
    path.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fold_strategy"):
        train_baseline.load_config(path)


def test_model_frame_drops_month_and_sorts() -> None:
    frame = processed_frame(["2023-12", "2023-11"], rows_per_month=3)
    result = train_baseline.to_model_frame(frame)
    assert list(result.columns) == [*contract.FEATURE_COLUMNS, "price"]
    assert "month" not in result.columns
    expected = frame.sort_values("month", kind="stable")["price"].to_numpy()
    assert np.array_equal(result["price"].to_numpy(), expected)


def test_load_frames_uses_window(batches_dir: Path) -> None:
    window = TimeWindow("2023-08", "2023-12", "2024-01")
    train, evaluation, version = train_baseline.load_frames(batches_dir, window)
    assert len(train) == 80
    assert len(evaluation) == 40
    manifest = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    assert version == split.data_version(manifest, ["2023-11", "2023-12"])


def test_load_frames_unknown_eval_month(batches_dir: Path) -> None:
    window = TimeWindow("2023-08", "2023-12", "2024-05")
    with pytest.raises(ValueError, match="2024-05"):
        train_baseline.load_frames(batches_dir, window)


def test_main_reports_missing_batches(tmp_path: Path) -> None:
    code = train_baseline.main(["--batches-dir", str(tmp_path / "missing")])
    assert code == 2


def test_comparison_and_mlflow_logging(
    batches_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pycaret")
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    window = TimeWindow("2023-08", "2023-12", "2024-01")
    train, evaluation, version = train_baseline.load_frames(batches_dir, window)
    config = small_config()

    result = train_baseline.run_comparison(train, evaluation, config)
    assert set(result.comparison.index) == {"dummy", "lr"}
    assert result.best_model_name == "lr"
    assert result.eval_metrics["mae"] > 0

    run_id = train_baseline.log_to_mlflow(
        result, config, window, version, (len(train), len(evaluation))
    )
    run = mlflow.get_run(run_id)
    assert run.info.run_name == "baseline"
    assert run.data.tags["data_version"] == version
    assert run.data.params["eval_month"] == "2024-01"
    assert run.data.metrics["eval_mae"] == pytest.approx(result.eval_metrics["mae"])
    artifacts = {item.path for item in mlflow.MlflowClient().list_artifacts(run_id)}
    assert {"comparison.csv", "comparison.json", "model"} <= artifacts
