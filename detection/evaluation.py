"""Evaluation metrics for fraud detection classifiers and flagged transaction selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ModelEvaluationResult:
    model_name: str
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    accuracy: float
    confusion_matrix: List[List[int]]
    fpr: List[float]
    tpr: List[float]
    threshold: float
    flagged_count: int


def evaluate_classifier(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> ModelEvaluationResult:
    """Compute Precision, Recall, F1, ROC-AUC, Accuracy, Confusion Matrix, and ROC curve."""
    y_pred = (y_prob >= threshold).astype(int)
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    if len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fpr_list = [float(x) for x in fpr]
        tpr_list = [float(x) for x in tpr]
    else:
        roc_auc = float("nan")
        fpr_list = [0.0, 1.0]
        tpr_list = [0.0, 1.0]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return ModelEvaluationResult(
        model_name=model_name,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        roc_auc=round(roc_auc, 4) if not np.isnan(roc_auc) else float("nan"),
        accuracy=round(acc, 4),
        confusion_matrix=cm,
        fpr=fpr_list,
        tpr=tpr_list,
        threshold=float(threshold),
        flagged_count=int(y_pred.sum()),
    )


def build_comparison_table(
    lr_eval: ModelEvaluationResult, xgb_eval: ModelEvaluationResult
) -> pd.DataFrame:
    """Return Table IV formatted comparison DataFrame."""
    return pd.DataFrame(
        [
            {
                "Model": lr_eval.model_name,
                "Precision": lr_eval.precision,
                "Recall": lr_eval.recall,
                "F1-score": lr_eval.f1_score,
                "ROC-AUC": lr_eval.roc_auc,
                "Accuracy": lr_eval.accuracy,
                "Flagged Count": lr_eval.flagged_count,
            },
            {
                "Model": xgb_eval.model_name,
                "Precision": xgb_eval.precision,
                "Recall": xgb_eval.recall,
                "F1-score": xgb_eval.f1_score,
                "ROC-AUC": xgb_eval.roc_auc,
                "Accuracy": xgb_eval.accuracy,
                "Flagged Count": xgb_eval.flagged_count,
            },
        ]
    )


def select_flagged_transactions(
    df_test_unlabeled: pd.DataFrame,
    xgb_probs: np.ndarray,
    tx_id_col: str,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Select transactions exceeding the fraud probability threshold without exposing labels.

    Returns a DataFrame sorted by descending fraud probability, containing ONLY
    unlabeled transaction features, test_row_pos, and fraud_probability.
    """
    flagged_mask = xgb_probs >= threshold
    flagged = df_test_unlabeled.loc[flagged_mask].copy()
    flagged["test_row_pos"] = np.where(flagged_mask)[0]
    flagged["fraud_probability"] = np.round(xgb_probs[flagged_mask], 6)
    flagged["tx_id"] = flagged[tx_id_col].astype(str)
    flagged = flagged.sort_values("fraud_probability", ascending=False).reset_index(drop=True)
    return flagged
