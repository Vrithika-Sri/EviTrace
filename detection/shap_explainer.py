"""Post-hoc SHAP explainability for the primary XGBoost fraud detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier


@dataclass
class ShapExplanationResult:
    """Holds global feature importance and per-transaction local SHAP contributions."""

    global_importance: pd.DataFrame
    shap_values_matrix: np.ndarray
    base_value: float
    feature_names: List[str]


def compute_shap_explanations(
    xgb_model: XGBClassifier,
    X_explain: np.ndarray,
    feature_names: List[str],
    max_samples: int = 500,
) -> ShapExplanationResult:
    """Compute post-hoc SHAP explanations on X_explain (e.g. X_test).

    SHAP is strictly post-hoc explanation of XGBoost predictions, never an independent detector.
    """
    if len(X_explain) > max_samples:
        X_sub = X_explain[:max_samples]
    else:
        X_sub = X_explain

    explainer = shap.TreeExplainer(xgb_model)
    raw_shap = explainer.shap_values(X_sub)

    if isinstance(raw_shap, list):
        # Binary classifier returning [neg_class, pos_class]
        shap_matrix = np.asarray(raw_shap[1], dtype=float)
    elif getattr(raw_shap, "ndim", 2) == 3:
        shap_matrix = np.asarray(raw_shap[:, :, 1], dtype=float)
    else:
        shap_matrix = np.asarray(raw_shap, dtype=float)

    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        base_val = float(ev[-1])
    else:
        base_val = float(ev)

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    global_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.round(mean_abs, 6),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    return ShapExplanationResult(
        global_importance=global_df,
        shap_values_matrix=shap_matrix,
        base_value=base_val,
        feature_names=feature_names,
    )


def explain_single_transaction(
    xgb_model: XGBClassifier,
    x_row: np.ndarray,
    feature_names: List[str],
    top_k: int = 8,
    explainer: shap.TreeExplainer | None = None,
) -> List[Dict]:
    """Compute local SHAP feature contributions for a single transaction row."""
    x_2d = np.asarray(x_row, dtype=np.float32).reshape(1, -1)
    if explainer is None:
        explainer = shap.TreeExplainer(xgb_model)
    raw_shap = explainer.shap_values(x_2d)

    if isinstance(raw_shap, list):
        vals = np.asarray(raw_shap[1], dtype=float).ravel()
    elif getattr(raw_shap, "ndim", 2) == 3:
        vals = np.asarray(raw_shap[0, :, 1], dtype=float).ravel()
    else:
        vals = np.asarray(raw_shap, dtype=float).ravel()

    rows = []
    for fname, sval, fval in zip(feature_names, vals, x_2d.ravel()):
        rows.append(
            {
                "feature": fname,
                "shap_value": round(float(sval), 6),
                "abs_shap": round(abs(float(sval)), 6),
                "scaled_feature_value": round(float(fval), 4),
                "direction": "increases_risk" if sval > 0 else "decreases_risk",
            }
        )
    rows.sort(key=lambda r: r["abs_shap"], reverse=True)
    return rows[:top_k]
