"""Critic Agent Ablation Study (Experiment 3) and Hallucination Comparison (Experiment 4)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
import pandas as pd

from config import (
    DEFAULT_ATO_DRAIN_THRESHOLD,
    DEFAULT_IQS_WEIGHTS,
    DEFAULT_STRUCTURING_LOWER,
    DEFAULT_STRUCTURING_MIN_COUNT,
    DEFAULT_STRUCTURING_UPPER,
    MAX_CRITIC_REVISIONS,
)
from detection.dataset_manager import DatasetSchema
from detection.preprocessing import PreparedDataset
from detection.train_models import TrainedModels
from evaluation.iqs_calculator import evaluate_iqs_batch, validate_iqs_weights
from investigation.case_manager import run_batch_investigations
from investigation.schemas import CaseResult


def aggregate_ablation_results(
    cases_without_critic: List[CaseResult],
    cases_with_critic: List[CaseResult],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compare Configuration A (Without Critic) vs Configuration B (With Critic) on identical cases."""
    w = validate_iqs_weights(weights or DEFAULT_IQS_WEIGHTS)
    eval_no = evaluate_iqs_batch(cases_without_critic, weights=w)
    eval_yes = evaluate_iqs_batch(cases_with_critic, weights=w)

    s_no = eval_no["summary"]
    s_yes = eval_yes["summary"]

    if not s_no or not s_yes:
        return {"error": "Empty case set for ablation comparison."}

    # Table VI: Critic Agent Ablation Study
    diff_lc = round(s_yes["avg_lc"] - s_no["avg_lc"], 4)
    diff_hr_pp = round(s_yes["avg_hr_pct"] - s_no["avg_hr_pct"], 4)
    diff_iqs = round(s_yes["avg_iqs"] - s_no["avg_iqs"], 4)
    diff_unsup = s_yes["total_unsupported_claims"] - s_no["total_unsupported_claims"]

    ablation_table = pd.DataFrame(
        [
            {
                "Metric": "Logical Consistency (0-1)",
                "Without Critic": s_no["avg_lc"],
                "With Critic": s_yes["avg_lc"],
                "Absolute Difference": diff_lc,
            },
            {
                "Metric": "Hallucination Rate (%)",
                "Without Critic": s_no["avg_hr_pct"],
                "With Critic": s_yes["avg_hr_pct"],
                "Absolute Difference": diff_hr_pp,
            },
            {
                "Metric": "Overall IQS (0-1)",
                "Without Critic": s_no["avg_iqs"],
                "With Critic": s_yes["avg_iqs"],
                "Absolute Difference": diff_iqs,
            },
            {
                "Metric": "Unsupported Claims (count)",
                "Without Critic": s_no["total_unsupported_claims"],
                "With Critic": s_yes["total_unsupported_claims"],
                "Absolute Difference": diff_unsup,
            },
            {
                "Metric": "Reports Requiring Revision (count)",
                "Without Critic": s_no["reports_requiring_revision"],
                "With Critic": s_yes["reports_requiring_revision"],
                "Absolute Difference": s_yes["reports_requiring_revision"] - s_no["reports_requiring_revision"],
            },
        ]
    )

    # Table VII: Hallucination Rate Comparison
    hr_overall_no = (
        round(s_no["total_unsupported_claims"] / s_no["total_claims"] * 100.0, 4)
        if s_no["total_claims"] > 0
        else 0.0
    )
    hr_overall_yes = (
        round(s_yes["total_unsupported_claims"] / s_yes["total_claims"] * 100.0, 4)
        if s_yes["total_claims"] > 0
        else 0.0
    )
    hallucination_table = pd.DataFrame(
        [
            {
                "Configuration": "Without Critic (Config A)",
                "Unsupported Claims": s_no["total_unsupported_claims"],
                "Total Claims": s_no["total_claims"],
                "Aggregate Hallucination Rate (%)": hr_overall_no,
                "Mean Case Hallucination Rate (%)": s_no["avg_hr_pct"],
            },
            {
                "Configuration": "With Critic (Config B)",
                "Unsupported Claims": s_yes["total_unsupported_claims"],
                "Total Claims": s_yes["total_claims"],
                "Aggregate Hallucination Rate (%)": hr_overall_yes,
                "Mean Case Hallucination Rate (%)": s_yes["avg_hr_pct"],
            },
        ]
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "weights": w,
        "without_critic_eval": eval_no,
        "with_critic_eval": eval_yes,
        "ablation_table": ablation_table,
        "hallucination_table": hallucination_table,
        "absolute_pp_difference_aggregate": round(hr_overall_yes - hr_overall_no, 4),
        "absolute_pp_difference_mean_case": diff_hr_pp,
    }


def run_critic_ablation_study(
    flagged_df: pd.DataFrame,
    prepared: PreparedDataset,
    trained: TrainedModels,
    schema: DatasetSchema,
    sample_size: int = 30,
    max_revisions: int = MAX_CRITIC_REVISIONS,
    retrieval_time_window: int = 10,
    use_llm: bool = True,
    weights: Optional[Dict[str, float]] = None,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    structuring_lower: float = DEFAULT_STRUCTURING_LOWER,
    structuring_upper: float = DEFAULT_STRUCTURING_UPPER,
    structuring_min_count: int = DEFAULT_STRUCTURING_MIN_COUNT,
    ato_drain_threshold: float = DEFAULT_ATO_DRAIN_THRESHOLD,
) -> Dict[str, Any]:
    """Execute Configuration A (Without Critic) and Configuration B (With Critic) on identical cases."""
    cases_no_critic = run_batch_investigations(
        flagged_df=flagged_df,
        prepared=prepared,
        trained=trained,
        schema=schema,
        sample_size=sample_size,
        critic_enabled=False,
        max_revisions=0,
        retrieval_time_window=retrieval_time_window,
        use_llm=use_llm,
        progress_callback=(
            (lambda i, n: progress_callback("Config A (Without Critic)", i, n))
            if progress_callback
            else None
        ),
        structuring_lower=structuring_lower,
        structuring_upper=structuring_upper,
        structuring_min_count=structuring_min_count,
        ato_drain_threshold=ato_drain_threshold,
    )

    cases_with_critic = run_batch_investigations(
        flagged_df=flagged_df,
        prepared=prepared,
        trained=trained,
        schema=schema,
        sample_size=sample_size,
        critic_enabled=True,
        max_revisions=max_revisions,
        retrieval_time_window=retrieval_time_window,
        use_llm=use_llm,
        progress_callback=(
            (lambda i, n: progress_callback("Config B (With Critic)", i, n))
            if progress_callback
            else None
        ),
        structuring_lower=structuring_lower,
        structuring_upper=structuring_upper,
        structuring_min_count=structuring_min_count,
        ato_drain_threshold=ato_drain_threshold,
    )

    agg = aggregate_ablation_results(
        cases_without_critic=cases_no_critic,
        cases_with_critic=cases_with_critic,
        weights=weights,
    )
    agg["cases_without_critic"] = cases_no_critic
    agg["cases_with_critic"] = cases_with_critic
    return agg
