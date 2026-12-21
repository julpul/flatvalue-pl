"""Model loading behind one interface: stub loader and MLflow loader (T12).

The API layer holds no ML logic: it asks the loader picked by
``FLATVALUE_MODEL_LOADER`` (default ``stub``) for a prediction. The stub
returns a fixed price, so the whole stack runs before any model is trained;
``MlflowModelLoader`` reads a Model Registry alias (default ``champion``,
promoted by T14) and featurizes the request with the same ``build_features``
used in training (T07).
"""

import os
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from flatvalue.app.api.schemas import ApartmentFeatures, ModelInfo
from flatvalue.data import contract
from flatvalue.data.features import PROCESSED_TO_RAW, ImputationStats, build_features

LOADER_ENV = "FLATVALUE_MODEL_LOADER"

MODEL_NAME_ENV = "FLATVALUE_MODEL_NAME"

ALIAS_ENV = "FLATVALUE_MODEL_ALIAS"

STATS_ENV = "FLATVALUE_IMPUTATION_STATS"

# Tag on the MLflow run that trained the model; written by the training tasks.
DATA_VERSION_TAG = "data_version"

STUB_PRICE_PLN = 750_000.0

PROJECT_ROOT = Path(__file__).resolve().parents[4]

DEFAULT_STATS_PATH = PROJECT_ROOT / "data" / "processed" / "imputation.json"

AMENITY_RAW_COLUMNS = frozenset(raw for _, raw in contract.AMENITIES.values())


@dataclass(frozen=True)
class Prediction:
    """Price answer plus the model and data versions that produced it."""

    price_pln: float
    model_version: str
    data_version: str
    base_price_pln: float | None = None
    contributions: tuple[tuple[str, float], ...] = ()


class ModelLoader(Protocol):
    """One way to answer ``/predict``; implementations own all ML details."""

    def model_info(self) -> ModelInfo:
        """Identity of the served model."""
        ...

    def is_ready(self) -> bool:
        """Whether the loader can answer predictions right now."""
        ...

    def predict(self, features: ApartmentFeatures) -> Prediction:
        """Price one apartment request."""
        ...


class StubModelLoader:
    """Constant-price loader, so the stack runs before any model is trained."""

    def model_info(self) -> ModelInfo:
        """Identity of the placeholder."""
        return ModelInfo(
            model_name="flatvalue",
            model_version="stub",
            alias="stub",
            data_version="stub",
            metrics={},
        )

    def is_ready(self) -> bool:
        """The stub is always ready."""
        return True

    def predict(self, features: ApartmentFeatures) -> Prediction:
        """Return the fixed stub price, ignoring the request."""
        _ = features  # pylint: disable=unused-variable
        return Prediction(
            price_pln=STUB_PRICE_PLN, model_version="stub", data_version="stub"
        )


@dataclass(frozen=True)
class MlflowSettings:
    """Connection settings of :class:`MlflowModelLoader`."""

    tracking_uri: str
    model_name: str
    alias: str
    stats_path: Path


class MlflowModelLoader:
    """Loader reading a model version by alias from the MLflow Model Registry.

    The model, its run metadata and the imputation medians are loaded lazily
    and cached, so only the first request pays the download cost.
    """

    def __init__(self, settings: MlflowSettings) -> None:
        """Store the connection settings; nothing touches the network yet."""
        self._settings = settings
        self._model: Any | None = None
        self._info: ModelInfo | None = None
        self._medians: ImputationStats | None = None
        self._explainer: Any | None = None
        self._shap_failed = False

    def _load(self) -> None:
        """Fetch the model and its run metadata on first use."""
        if self._model is not None:
            return
        # mlflow is heavy; the stub path must start without it.
        import mlflow  # pylint: disable=import-outside-toplevel
        from mlflow.tracking import (  # pylint: disable=import-outside-toplevel
            MlflowClient,
        )

        mlflow.set_tracking_uri(self._settings.tracking_uri)
        client = MlflowClient()
        version = client.get_model_version_by_alias(
            self._settings.model_name, self._settings.alias
        )
        run = client.get_run(version.run_id)
        self._model = mlflow.pyfunc.load_model(
            f"models:/{self._settings.model_name}/{version.version}"
        )
        self._info = ModelInfo(
            model_name=self._settings.model_name,
            model_version=version.version,
            alias=self._settings.alias,
            data_version=run.data.tags.get(DATA_VERSION_TAG, "unknown"),
            metrics=dict(run.data.metrics),
        )

    def _stats(self) -> ImputationStats:
        """Medians learned by the training pipeline (T07), loaded once."""
        if self._medians is None:
            self._medians = ImputationStats.load(self._settings.stats_path)
        return self._medians

    def _tree_candidates(self) -> list[Any]:
        """Unwrap the pyfunc layer down to the raw tree model, if possible."""
        model = self._model
        impl = getattr(model, "_model_impl", None)
        inner = getattr(impl, "_model", None) if impl is not None else None
        return [
            candidate for candidate in (model, impl, inner) if candidate is not None
        ]

    def _shap(self) -> Any:
        """Explainer for the loaded model, or ``None`` when unsupported.

        T11 logs a plain LightGBM regressor, but the exact flavor wrapper is
        its decision, so every unwrap level is tried once and the failure is
        remembered: predictions keep working without contributions.
        """
        if self._shap_failed:
            return None
        if self._explainer is None:
            from flatvalue.model.explain import (  # pylint: disable=import-outside-toplevel
                build_explainer,
            )

            for candidate in self._tree_candidates():
                try:
                    self._explainer = build_explainer(candidate)
                except Exception:  # pylint: disable=broad-exception-caught
                    continue
                break
            else:
                self._shap_failed = True
                return None
        return self._explainer

    def model_info(self) -> ModelInfo:
        """Identity of the loaded model version."""
        self._load()
        assert self._info is not None
        return self._info

    def is_ready(self) -> bool:
        """False when the registry or the model files cannot be reached."""
        try:
            self._load()
        except Exception:  # pylint: disable=broad-exception-caught
            return False
        return True

    def predict(self, features: ApartmentFeatures) -> Prediction:
        """Featurize the request with the training transform, then predict.

        SHAP contributions ride along when the model is a supported tree
        model; otherwise the answer keeps its price and versions only (T15).
        """
        self._load()
        frame = build_features(request_frame(features), self._stats())
        assert self._info is not None
        # The model sees exactly the contract feature columns; `month` and
        # `price` are metadata and target, never inputs.
        model_frame = frame[list(contract.FEATURE_COLUMNS)]
        price = float(self._model.predict(model_frame)[0])
        base: float | None = None
        contributions: tuple[tuple[str, float], ...] = ()
        explainer = self._shap()
        if explainer is not None:
            from flatvalue.model.explain import (  # pylint: disable=import-outside-toplevel
                explain_with,
            )

            explanation = explain_with(explainer, model_frame)
            base = explanation.base_price_pln
            contributions = tuple(explanation.contributions)
        return Prediction(
            price_pln=price,
            model_version=self._info.model_version,
            data_version=self._info.data_version,
            base_price_pln=base,
            contributions=contributions,
        )


def request_frame(features: ApartmentFeatures) -> pd.DataFrame:
    """Turn one API request into a raw-style row for ``build_features``.

    Column names follow the raw files (``PROCESSED_TO_RAW``), so the request
    goes through exactly the same transform as the training batches. The
    month is today: ``build_features`` derives ``building_age`` from the offer
    month, and an API request is always scored "now".
    """
    row: dict[str, Any] = {
        "month": date.today().strftime("%Y-%m"),
        "buildYear": features.build_year,
    }
    for processed, raw in PROCESSED_TO_RAW.items():
        if raw == contract.TARGET_COLUMN:
            continue
        value = getattr(features, processed)
        if raw in AMENITY_RAW_COLUMNS:
            value = "yes" if value else "no"
        row[raw] = value
    return pd.DataFrame([row])


@lru_cache(maxsize=8)
def _build_loader(
    name: str, tracking_uri: str, model_name: str, alias: str, stats_path: str
) -> ModelLoader:
    """Create the loader for one exact configuration (cached)."""
    if name == "stub":
        return StubModelLoader()
    return MlflowModelLoader(
        MlflowSettings(
            tracking_uri=tracking_uri,
            model_name=model_name,
            alias=alias,
            stats_path=Path(stats_path),
        )
    )


def get_loader() -> ModelLoader:
    """Loader chosen by ``FLATVALUE_MODEL_LOADER``; ``stub`` is the default."""
    name = os.environ.get(LOADER_ENV, "stub").strip().lower()
    if name not in ("stub", "mlflow"):
        raise ValueError(f"{LOADER_ENV} must be 'stub' or 'mlflow', got {name!r}")
    return _build_loader(
        name,
        os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        os.environ.get(MODEL_NAME_ENV, "flatvalue"),
        os.environ.get(ALIAS_ENV, "champion"),
        os.environ.get(STATS_ENV, str(DEFAULT_STATS_PATH)),
    )
