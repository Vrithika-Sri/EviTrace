"""Targeted tests for PaySim dataset compatibility and improvements."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.graph_analysis_agent import run_graph_analysis_agent
from agents.pattern_matching_agent import run_pattern_matching_agent
from agents.planner_agent import run_planner_agent
from agents.retriever_agent import run_retriever_agent
from detection.dataset_manager import detect_schema, ensure_transaction_id, load_csv_from_path
from detection.preprocessing import preprocess_dataset
from investigation.evidence_manager import EvidenceManager
from investigation.schemas import GraphAnalysisResult, InvestigationPlan


def _make_paysim_sample(n_rows: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = np.linspace(1, 700, n_rows, dtype=int)
    types = rng.choice(["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"], size=n_rows)
    orig = [f"C{100 + (i % 60)}" for i in range(n_rows)]
    dest = [f"C{200 + (i % 60)}" for i in range(n_rows)]
    amt = np.round(rng.uniform(500.0, 200000.0, size=n_rows), 2)
    old_o = amt + np.round(rng.uniform(0.0, 50000.0, size=n_rows), 2)
    new_o = np.maximum(0.0, old_o - amt)
    old_d = np.round(rng.uniform(0.0, 20000.0, size=n_rows), 2)
    new_d = old_d + amt
    is_fraud = np.zeros(n_rows, dtype=int)
    # Place fraud evenly across early, middle, and late steps (~10%)
    fraud_idx = np.arange(5, n_rows, 10)
    is_fraud[fraud_idx] = 1
    is_flagged = np.zeros(n_rows, dtype=int)
    return pd.DataFrame(
        {
            "step": steps,
            "type": types,
            "amount": amt,
            "nameOrig": orig,
            "oldbalanceOrg": old_o,
            "newbalanceOrig": new_o,
            "nameDest": dest,
            "oldbalanceDest": old_d,
            "newbalanceDest": new_d,
            "isFraud": is_fraud,
            "isFlaggedFraud": is_flagged,
        }
    )


def test_paysim_schema_recognition_and_local_loader(tmp_path):
    df = _make_paysim_sample(60)
    csv_path = tmp_path / "paysim_mini.csv"
    df.to_csv(csv_path, index=False)

    loaded_df, schema = load_csv_from_path(str(csv_path))
    assert schema.dataset_type == "paysim"
    assert schema.dataset_source == "real_uploaded"
    assert schema.target_col == "isFraud"
    assert schema.timestamp_col == "step"
    assert schema.orig_account_col == "nameOrig"
    assert schema.dest_account_col == "nameDest"
    assert schema.tx_id_col == "generated_tx_id"
    assert "isFlaggedFraud" in schema.leaky_cols
    assert len(loaded_df) == 60

    with pytest.raises(FileNotFoundError):
        load_csv_from_path(str(tmp_path / "does_not_exist.csv"))

    bad_csv = tmp_path / "bad.txt"
    bad_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv_from_path(str(bad_csv))


def test_representative_temporal_sampling_preserves_range_and_prevalence():
    df = _make_paysim_sample(n_rows=500, seed=42)
    schema = detect_schema(df)
    df, schema = ensure_transaction_id(df, schema)
    orig_fraud_rate = df["isFraud"].mean()

    prep = preprocess_dataset(
        df=df,
        schema=schema,
        test_size=0.25,
        random_seed=42,
        max_rows_for_speed=200,
    )
    assert prep.original_row_count == 500
    assert prep.sampled_row_count == 200
    assert prep.sampling_strategy == "time_bucketed_stratified"
    assert prep.split_strategy == "time_aware"
    assert prep.time_range is not None
    # Covers late steps instead of truncating at earliest rows
    assert prep.time_range["sampled_max"] > 600
    assert prep.time_range["sampled_min"] < 50
    # Strict chronological train/test separation
    assert prep.time_range["train_max"] <= prep.time_range["test_min"]
    # Fraud rate closely preserved
    sampled_rate = (prep.y_train.sum() + prep.y_test.sum()) / 200.0
    assert abs(sampled_rate - orig_fraud_rate) < 0.02


def test_graph_time_window_filter_applied_before_120_limit():
    # Create 150 early-step transactions for C_HUB at step=1..5, plus 2 late-step edges at step=500..501
    rows = []
    for i in range(150):
        rows.append(
            {
                "tx_id": f"EARLY_{i}",
                "step": 1 + (i % 5),
                "type": "TRANSFER",
                "amount": 100.0,
                "nameOrig": "C_HUB",
                "nameDest": f"C_EARLY_{i}",
                "oldbalanceOrg": 500.0,
                "newbalanceOrig": 400.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 100.0,
                "isFraud": 0,
            }
        )
    rows.append(
        {
            "tx_id": "LATE_1",
            "step": 500,
            "type": "TRANSFER",
            "amount": 15000.0,
            "nameOrig": "C_HUB",
            "nameDest": "C_MULE",
            "oldbalanceOrg": 15000.0,
            "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0,
            "newbalanceDest": 15000.0,
            "isFraud": 1,
        }
    )
    rows.append(
        {
            "tx_id": "LATE_2",
            "step": 501,
            "type": "CASH_OUT",
            "amount": 14500.0,
            "nameOrig": "C_MULE",
            "nameDest": "C_EXIT",
            "oldbalanceOrg": 14500.0,
            "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0,
            "newbalanceDest": 14500.0,
            "isFraud": 1,
        }
    )
    df = pd.DataFrame(rows)
    schema = detect_schema(df)
    schema.tx_id_col = "tx_id"
    df_unlabeled = df.drop(columns=["isFraud"])

    tx_row = df_unlabeled.loc[df_unlabeled["tx_id"] == "LATE_1"].iloc[0].to_dict()
    em = EvidenceManager("CASE-LATE")
    plan = run_planner_agent("CASE-LATE", tx_row, 0.95, [], schema, em, retrieval_time_window=10, use_llm=False)
    ret_recs, ret_df = run_retriever_agent(plan, tx_row, df_unlabeled, schema, em)
    graph_res = run_graph_analysis_agent(plan, tx_row, ret_df, df_unlabeled, schema, em)

    assert graph_res.graph_available is True
    assert "C_MULE" in graph_res.connected_accounts
    assert "C_EXIT" in graph_res.connected_accounts
    assert graph_res.rapid_pass_through_detected is True


def test_missing_ato_telemetry_and_configurable_structuring_thresholds():
    # PaySim schema: has oldbalanceOrg & amount, NO device_id or ip_address
    df = _make_paysim_sample(20)
    schema = detect_schema(df)
    df, schema = ensure_transaction_id(df, schema)

    tx_row = {
        schema.tx_id_col: "TX_PS_1",
        "step": 50,
        "type": "CASH_OUT",
        "amount": 50000.0,
        "nameOrig": "C100",
        "oldbalanceOrg": 50000.0,  # 100% balance drain, but NO device/IP!
        "newbalanceOrig": 0.0,
        "nameDest": "C200",
    }
    retrieved_df = pd.DataFrame(
        [
            {schema.tx_id_col: "TX_PS_2", "step": 50, "amount": 48000.0, "nameOrig": "C100", "nameDest": "C201"},
            {schema.tx_id_col: "TX_PS_3", "step": 51, "amount": 49000.0, "nameOrig": "C100", "nameDest": "C202"},
        ]
    )
    em = EvidenceManager("CASE-PS")
    em.add_evidence("TX_PS_1", "FlaggedTransaction", "transactional", "Flagged TX_PS_1 amount=50000.0", {"amount": 50000.0})
    gr = GraphAnalysisResult(graph_available=True, graph_limited=False, node_count=4, edge_count=3)
    plan = InvestigationPlan(case_id="CASE-PS", tx_id="TX_PS_1")

    # Default structuring bounds (7500-10000): high-value 48k-50k PaySim transfers are NOT_MATCHED,
    # and ATO must return UNAVAILABLE rather than matching solely on 100% balance drain!
    pm_default = run_pattern_matching_agent(plan, tx_row, [], retrieved_df, gr, schema, em)
    by_name = {p.typology_name: p for p in pm_default}
    assert by_name["Structuring / Smurfing"].match_status == "NOT_MATCHED"
    assert by_name["Account Takeover Indicators"].match_status == "UNAVAILABLE"
    assert "device and ip telemetry" in by_name["Account Takeover Indicators"].explanation.lower()

    # Configurable structuring bounds (45000-55000): now matches 3 transfers
    pm_custom = run_pattern_matching_agent(
        plan,
        tx_row,
        [],
        retrieved_df,
        gr,
        schema,
        em,
        structuring_lower=45000.0,
        structuring_upper=55000.0,
        structuring_min_count=3,
    )
    by_name_c = {p.typology_name: p for p in pm_custom}
    assert by_name_c["Structuring / Smurfing"].match_status == "MATCHED"
