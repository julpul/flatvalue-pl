"""Train the AutoML baseline (PyCaret) and log the comparison to MLflow (T10).

PyCaret ranks the models from ``configs/automl.yaml`` with time-ordered
cross-validation on the training months, then the best one is scored on the
later evaluation month from ``configs/train.yaml``. Its MAE and MAPE are the
bar the target model (T11) has to beat. Needs the ``automl`` extra.
"""

import argparse
import logging
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from flatvalue.data import contract, split
from flatvalue.data.download import load_project_env
from flatvalue.data.features import DEFAULT_TRAIN_CONFIG
from flatvalue.model.evaluate import TimeWindow, load_window, regression_metrics

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "automl.yaml"

REQUIRED_KEYS = ("seed", "sort_metric", "models", "fold_strategy", "folds", "mlflow")

# Least you need to call it an AutoML comparison (T10 acceptance criteria).
MIN_MODELS = 10


@dataclass(frozen=True)
class AutoMLConfig:
    """Settings of the PyCaret comparison, read from ``configs/automl.yaml``."""

    seed: int
    sort_metric: str
    models: tuple[str, ...]
    fold_strategy: str
    folds: int
    experiment: str
    run_name: str


@dataclass(frozen=True)
class BaselineResult:
    """Outcome of one comparison: the ranking and the best model's scores."""

    comparison: pd.DataFrame
    best_model_name: str
    eval_metrics: dict[str, float]
    experiment: Any
    best_model: Any


def load_config(path: Path) -> AutoMLConfig:
    """Read and check ``configs/automl.yaml``."""
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"{path} is missing keys: {missing}")
    models = tuple(config["models"])
    if len(models) < MIN_MODELS:
        raise ValueError(f"{path} lists {len(models)} models, need >= {MIN_MODELS}")
    return AutoMLConfig(
        seed=int(config["seed"]),
        sort_metric=str(config["sort_metric"]),
        models=models,
        fold_strategy=str(config["fold_strategy"]),
        folds=int(config["folds"]),
        experiment=str(config["mlflow"]["experiment"]),
        run_name=str(config["mlflow"]["run_name"]),
    )


def load_frames(
    batches_dir: Path, window: TimeWindow
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return the training rows, the evaluation rows and the data version."""
    manifest = split.Manifest.load(batches_dir / split.MANIFEST_NAME)
    train_months = manifest.months(window.train_start, window.train_end)
    train = split.load_batches(batches_dir, train_months)
    evaluation = split.load_batches(batches_dir, [window.eval_month])
    version = split.data_version(manifest, train_months)
    return to_model_frame(train), to_model_frame(evaluation), version


def to_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the contract features and the target, oldest month first."""
    ordered = frame.sort_values("month", kind="stable")
    columns = [*contract.FEATURE_COLUMNS, contract.TARGET_COLUMN]
    return ordered[columns].reset_index(drop=True)


def run_comparison(
    train: pd.DataFrame, evaluation: pd.DataFrame, config: AutoMLConfig
) -> BaselineResult:
    """Rank the configured models with PyCaret and score the best one."""
    # Imported here: PyCaret is an optional extra and slow to import.
    from pycaret.regression import (  # pylint: disable=import-outside-toplevel
        RegressionExperiment,
    )

    experiment = RegressionExperiment()
    experiment.setup(
        data=train,
        test_data=evaluation,
        target=contract.TARGET_COLUMN,
        categorical_features=["city"],
        fold_strategy=config.fold_strategy,
        fold=config.folds,
        # Keep month order: no shuffling before the split or inside the folds.
        data_split_shuffle=False,
        fold_shuffle=False,
        index=False,
        session_id=config.seed,
        log_experiment=False,
        html=False,
        verbose=False,
    )
    best = experiment.compare_models(
        include=list(config.models), sort=config.sort_metric, verbose=False
    )
    comparison = experiment.pull().copy()
    scored = experiment.predict_model(best, verbose=False)
    eval_metrics = regression_metrics(
        scored[contract.TARGET_COLUMN], scored["prediction_label"]
    )
    return BaselineResult(
        comparison=comparison,
        best_model_name=str(comparison.index[0]),
        eval_metrics=eval_metrics,
        experiment=experiment,
        best_model=best,
    )


def log_to_mlflow(
    result: BaselineResult,
    config: AutoMLConfig,
    window: TimeWindow,
    data_version: str,
    sizes: tuple[int, int],
) -> str:
    """Log the comparison table, scores and the best pipeline; return the run id."""
    import mlflow  # pylint: disable=import-outside-toplevel

    mlflow.set_experiment(config.experiment)
    with mlflow.start_run(run_name=config.run_name) as run:
        mlflow.set_tags(
            {
                "model_role": "baseline",
                "data_version": data_version,
                "best_model": result.best_model_name,
            }
        )
        mlflow.log_params(
            {
                "train_start": window.train_start,
                "train_end": window.train_end,
                "eval_month": window.eval_month,
                "n_train": sizes[0],
                "n_eval": sizes[1],
                "data_version": data_version,
                "models": ",".join(config.models),
                "fold_strategy": config.fold_strategy,
                "folds": config.folds,
                "sort_metric": config.sort_metric,
                "seed": config.seed,
            }
        )
        mlflow.log_metrics({f"eval_{k}": v for k, v in result.eval_metrics.items()})
        cv_best = result.comparison.iloc[0]
        mlflow.log_metrics({"cv_mae": cv_best["MAE"], "cv_mape": cv_best["MAPE"]})
        table = result.comparison.reset_index(names="model_id")
        mlflow.log_table(table, artifact_file="comparison.json")
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "comparison.csv"
            table.to_csv(csv_path, index=False)
            mlflow.log_artifact(str(csv_path))
            model_path = Path(tmp) / "baseline_pipeline"
            result.experiment.save_model(
                result.best_model, str(model_path), verbose=False
            )
            mlflow.log_artifact(f"{model_path}.pkl", artifact_path="model")
        return run.info.run_id


def format_table(result: BaselineResult) -> str:
    """Render the comparison for the console (MSE only goes to MLflow)."""
    return result.comparison.drop(columns=["MSE"], errors="ignore").to_string(
        float_format=lambda value: (
            f"{value:,.0f}" if abs(value) >= 100 else f"{value:.4f}"
        )
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser for the baseline entry point."""
    parser = argparse.ArgumentParser(
        prog="flatvalue.model.train_baseline",
        description="Compare regression models with PyCaret and log to MLflow.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="AutoML yaml (default: %(default)s).",
    )
    parser.add_argument(
        "--train-config",
        default=str(DEFAULT_TRAIN_CONFIG),
        help="Yaml with the time window (default: %(default)s).",
    )
    parser.add_argument(
        "--batches-dir",
        default=str(split.DEFAULT_BATCHES_DIR),
        help="Monthly batches from T08 (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the baseline comparison."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    load_project_env()
    try:
        config = load_config(Path(args.config))
        window = load_window(Path(args.train_config))
        train, evaluation, version = load_frames(Path(args.batches_dir), window)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    logger.info(
        "train %s..%s: %d rows, eval %s: %d rows, data version %s",
        window.train_start,
        window.train_end,
        len(train),
        window.eval_month,
        len(evaluation),
        version,
    )
    with warnings.catch_warnings():
        # Convergence and deprecation noise from the linear models and PyCaret.
        warnings.simplefilter("ignore")
        result = run_comparison(train, evaluation, config)
    logger.info("comparison (cv on training months):\n%s", format_table(result))
    run_id = log_to_mlflow(
        result, config, window, version, (len(train), len(evaluation))
    )
    metrics = result.eval_metrics
    logger.info(
        "best %s on %s: MAE %.0f PLN, MAPE %.2f%% (mlflow run %s)",
        result.best_model_name,
        window.eval_month,
        metrics["mae"],
        100 * metrics["mape"],
        run_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
