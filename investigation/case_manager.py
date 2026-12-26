"""Batch Case Manager for running investigations over a sample of flagged transactions."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import pandas as pd

from config import (
    DEFAULT_ATO_DRAIN_THRESHOLD,
    DEFAULT_STRUCTURING_LOWER,
    DEFAULT_STRUCTURING_MIN_COUNT,
    DEFAULT_STRUCTURING_UPPER,
    MAX_CRITIC_REVISIONS,
)
from detection.dataset_manager import DatasetSchema
from detection.preprocessing import PreparedDataset
from detection.shap_explainer import explain_single_transaction
from detection.train_models import TrainedModels
from investigation.orchestrator import investigate_transaction
from investigation.schemas import CaseResult
import shap


def run_batch_investigations(
    flagged_df: pd.DataFrame,
    prepared: PreparedDataset,
    trained: TrainedModels,
    schema: DatasetSchema,
    sample_size: int = 30,
    critic_enabled: bool = True,
    max_revisions: int = MAX_CRITIC_REVISIONS,
    retrieval_time_window: int = 10,
    use_llm: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    structuring_lower: float = DEFAULT_STRUCTURING_LOWER,
    structuring_upper: float = DEFAULT_STRUCTURING_UPPER,
    structuring_min_count: int = DEFAULT_STRUCTURING_MIN_COUNT,
    ato_drain_threshold: float = DEFAULT_ATO_DRAIN_THRESHOLD,
) -> List[CaseResult]:
    """Run the multi-agent investigation pipeline on top-N flagged transactions.

    Uses ONLY unlabeled reference data (never exposes target_col).
    """
    if flagged_df.empty:
        return []

    target_n = min(int(sample_size), len(flagged_df))
    selected = flagged_df.head(target_n)

    # Unlabeled full reference dataset for historical retrieval & graph neighborhood
    df_ref_unlabeled = prepared.df_full.drop(columns=[schema.target_col], errors="ignore")
    for lc in schema.leaky_cols:
        if lc in df_ref_unlabeled.columns:
            df_ref_unlabeled = df_ref_unlabeled.drop(columns=[lc])

    tree_explainer = shap.TreeExplainer(trained.xgboost_model)
    results: List[CaseResult] = []
    for idx, (_, row) in enumerate(selected.iterrows(), start=1):
        case_id = f"CASE-{idx:03d}"
        test_pos = int(row["test_row_pos"])
        prob = float(row["fraud_probability"])
        shap_local = explain_single_transaction(
            xgb_model=trained.xgboost_model,
            x_row=prepared.X_test[test_pos],
            feature_names=prepared.feature_names,
            top_k=8,
            explainer=tree_explainer,
        )
        tx_dict = row.drop(labels=["test_row_pos", "fraud_probability", "tx_id"], errors="ignore").to_dict()
        # Ensure tx_id is present under schema.tx_id_col
        if schema.tx_id_col:
            tx_dict[schema.tx_id_col] = row["tx_id"]

        case_res = investigate_transaction(
            case_id=case_id,
            tx_row=tx_dict,
            fraud_probability=prob,
            shap_contributions=shap_local,
            df_reference_unlabeled=df_ref_unlabeled,
            schema=schema,
            critic_enabled=critic_enabled,
            max_revisions=max_revisions,
            retrieval_time_window=retrieval_time_window,
            use_llm=use_llm,
            structuring_lower=structuring_lower,
            structuring_upper=structuring_upper,
            structuring_min_count=structuring_min_count,
            ato_drain_threshold=ato_drain_threshold,
        )
        results.append(case_res)
        if progress_callback:
            progress_callback(idx, target_n)

    return results


def summarize_investigation_batch(cases: List[CaseResult]) -> Dict[str, Any]:
    """Compute Table V aggregate statistics over investigated cases."""
    total = len(cases)
    with_retrieved = sum(
        1
        for c in cases
        if any(e.source_agent == "RetrieverAgent" for e in c.evidence_records)
    )
    with_graph_rels = sum(
        1
        for c in cases
        if c.graph_result.graph_available and c.graph_result.edge_count > 1
    )
    with_matched_patterns = sum(
        1
        for c in cases
        if any(p.match_status == "MATCHED" for p in c.pattern_results)
    )
    reports_generated = sum(
        1 for c in cases if c.error is None and len(c.final_report.sections) == 13
    )
    return {
        "total_investigation_cases": total,
        "cases_with_retrieved_evidence": with_retrieved,
        "cases_with_identified_account_relationships": with_graph_rels,
        "cases_with_matched_fraud_patterns": with_matched_patterns,
        "successfully_generated_reports": reports_generated,
    }
