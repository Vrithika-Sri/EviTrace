"""Automated tests for dataset detection, preprocessing, model training, metrics, and SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd

from detection.dataset_manager import (
    detect_schema,
    generate_synthetic_demo_dataset,
    get_dataset_summary,
)
from detection.evaluation import evaluate_classifier, select_flagged_transactions
from detection.preprocessing import preprocess_dataset
from detection.shap_explainer import compute_shap_explanations, explain_single_transaction
from detection.train_models import train_detection_models


def test_schema_detection_ieee_and_paysim():
    df_paysim = pd.DataFrame(
        {
            "step": [1, 2, 3, 4],
            "type": ["TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER"],
            "amount": [100.0, 200.0, 50.0, 500.0],
            "nameOrig": ["C1", "C2", "C3", "C4"],
            "oldbalanceOrg": [500.0, 300.0, 100.0, 600.0],
            "newbalanceOrig": [400.0, 100.0, 50.0, 100.0],
            "nameDest": ["C2", "C5", "M1", "C6"],
            "oldbalanceDest": [0.0, 0.0, 0.0, 0.0],
            "newbalanceDest": [100.0, 200.0, 50.0, 500.0],
            "isFraud": [0, 1, 0, 1],
            "isFlaggedFraud": [0, 0, 0, 0],
        }
    )
    sp = detect_schema(df_paysim)
    assert sp.dataset_type == "paysim"
    assert sp.target_col == "isFraud"
    assert "isFlaggedFraud" in sp.leaky_cols

    df_ieee = pd.DataFrame(
        {
            "TransactionID": [101, 102, 103],
            "isFraud": [0, 1, 0],
            "TransactionDT": [86400, 86500, 86600],
            "TransactionAmt": [45.0, 900.0, 12.0],
            "card1": [1000, 1001, 1002],
        }
    )
    si = detect_schema(df_ieee)
    assert si.dataset_type == "ieee_cis"
    assert si.tx_id_col == "TransactionID"


def test_preprocessing_leakage_prevention_and_reproducibility():
    df, schema = generate_synthetic_demo_dataset(n_rows=600, seed=42)
    summary = get_dataset_summary(df, schema)
    assert summary["dataset_source"] == "synthetic_demonstration"
    assert summary["total_records"] == len(df)

    prep1 = preprocess_dataset(df, schema, test_size=0.25, random_seed=42)
    prep2 = preprocess_dataset(df, schema, test_size=0.25, random_seed=42)

    assert prep1.split_strategy == "time_aware"
    assert schema.target_col not in prep1.df_test_unlabeled.columns
    assert schema.target_col not in prep1.feature_names
    assert np.array_equal(prep1.X_train, prep2.X_train)
    assert np.array_equal(prep1.y_test, prep2.y_test)


def test_detection_metrics_exact_calculation():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.9, 0.7, 0.8, 0.2, 0.3, 0.1])
    # At threshold 0.5: preds = [1, 1, 1, 0, 0, 0] -> TP=2, FP=1, FN=1, TN=2
    res = evaluate_classifier("TestModel", y_true, y_prob, threshold=0.5)
    assert abs(res.precision - (2 / 3)) < 1e-3
    assert abs(res.recall - (2 / 3)) < 1e-3
    assert abs(res.f1_score - (2 / 3)) < 1e-3
    assert res.flagged_count == 3
    assert 0.5 <= res.roc_auc <= 1.0


def test_train_models_shap_and_flagged_selection():
    df, schema = generate_synthetic_demo_dataset(n_rows=800, seed=42)
    prep = preprocess_dataset(df, schema, test_size=0.25, random_seed=42)
    trained = train_detection_models(prep, random_seed=42, xgb_n_estimators=40, xgb_max_depth=4)

    lr_eval = evaluate_classifier("Logistic Regression", prep.y_test, trained.lr_probs, threshold=0.5)
    xgb_eval = evaluate_classifier("XGBoost", prep.y_test, trained.xgb_probs, threshold=0.5)
    assert lr_eval.roc_auc > 0.5
    assert xgb_eval.roc_auc > 0.6

    shap_res = compute_shap_explanations(trained.xgboost_model, prep.X_test, prep.feature_names, max_samples=50)
    assert len(shap_res.global_importance) == len(prep.feature_names)

    flagged = select_flagged_transactions(prep.df_test_unlabeled, trained.xgb_probs, schema.tx_id_col, threshold=0.5)
    assert schema.target_col not in flagged.columns
    assert len(flagged) == xgb_eval.flagged_count

    if not flagged.empty:
        pos = int(flagged.iloc[0]["test_row_pos"])
        local_shap = explain_single_transaction(trained.xgboost_model, prep.X_test[pos], prep.feature_names, top_k=5)
        assert len(local_shap) == 5
