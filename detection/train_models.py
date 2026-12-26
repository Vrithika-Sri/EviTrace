"""Model training for Logistic Regression and XGBoost on identical splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from config import RANDOM_SEED
from detection.preprocessing import PreparedDataset


@dataclass
class TrainedModels:
    """Container for trained detection classifiers and prediction probabilities."""

    logistic_regression: LogisticRegression
    xgboost_model: XGBClassifier
    lr_probs: np.ndarray
    xgb_probs: np.ndarray
    random_seed: int


def train_detection_models(
    prepared: PreparedDataset,
    random_seed: int = RANDOM_SEED,
    xgb_n_estimators: int = 150,
    xgb_max_depth: int = 5,
    xgb_learning_rate: float = 0.08,
) -> TrainedModels:
    """Train Logistic Regression and XGBoost on the exact same preprocessed train/test split."""
    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=random_seed,
        solver="lbfgs",
    )
    lr.fit(prepared.X_train, prepared.y_train)
    lr_probs = lr.predict_proba(prepared.X_test)[:, 1]

    xgb = XGBClassifier(
        n_estimators=xgb_n_estimators,
        max_depth=xgb_max_depth,
        learning_rate=xgb_learning_rate,
        scale_pos_weight=prepared.scale_pos_weight,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=random_seed,
        n_jobs=-1,
    )
    xgb.fit(prepared.X_train, prepared.y_train)
    xgb_probs = xgb.predict_proba(prepared.X_test)[:, 1]

    return TrainedModels(
        logistic_regression=lr,
        xgboost_model=xgb,
        lr_probs=lr_probs,
        xgb_probs=xgb_probs,
        random_seed=random_seed,
    )
