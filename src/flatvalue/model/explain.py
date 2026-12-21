"""SHAP explanations: per-feature contribution in PLN for one prediction (T15).

``TreeExplainer`` runs on the LightGBM model behind the API loader; the base
value plus all contributions equals the prediction exactly, which the tests
check within 1 PLN. The module has no API-layer imports, so the training
pipeline can reuse it.
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd
import shap


@dataclass(frozen=True)
class ShapExplanation:
    """Base value plus per-feature contributions, sorted by absolute size."""

    base_price_pln: float
    contributions: list[tuple[str, float]]


def build_explainer(model: Any) -> shap.TreeExplainer:
    """Create a ``TreeExplainer`` for a fitted tree model.

    Args:
        model: tree model the caller predicts with, e.g. LightGBM.

    Returns:
        shap.TreeExplainer: explainer bound to that model.

    Raises:
        Exception: if ``model`` is not a supported tree model.
    """
    return shap.TreeExplainer(model)


def explain_with(explainer: shap.TreeExplainer, frame: pd.DataFrame) -> ShapExplanation:
    """Explain the first row of ``frame`` with a prebuilt explainer.

    Args:
        explainer: explainer from :func:`build_explainer`, cached by callers
            that answer many requests with one model.
        frame: one-row feature frame in the training encoding.

    Returns:
        ShapExplanation: base value and ``(feature, contribution_pln)`` pairs
        sorted by the absolute contribution, largest first.
    """
    values = explainer.shap_values(frame)[0]
    base = float(explainer.expected_value)
    pairs = sorted(
        zip(
            (str(column) for column in frame.columns),
            (float(value) for value in values),
            strict=False,
        ),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )
    return ShapExplanation(base_price_pln=base, contributions=pairs)


def explain(model: Any, frame: pd.DataFrame) -> ShapExplanation:
    """Convenience wrapper: build the explainer and explain one row."""
    return explain_with(build_explainer(model), frame)
