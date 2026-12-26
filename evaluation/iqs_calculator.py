"""Investigation Quality Score (IQS) calculation and batch aggregation (Experiment 5)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import pandas as pd

from config import DEFAULT_IQS_WEIGHTS
from evaluation.investigation_metrics import evaluate_case_metrics
from investigation.schemas import CaseResult


def validate_iqs_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Ensure the 4 IQS weights exist, are non-negative, and sum to 1.0."""
    required = ["w1_ec", "w2_lc", "w3_hr", "w4_rc"]
    for k in required:
        if k not in weights:
            raise ValueError(f"Missing IQS weight key: {k}")
        if weights[k] < 0.0 or weights[k] > 1.0:
            raise ValueError(f"IQS weight {k}={weights[k]} must be in [0, 1].")
    total = sum(float(weights[k]) for k in required)
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"IQS weights must sum to 1.0 (got {total:.6f}).")
    return {k: float(weights[k]) for k in required}


def compute_iqs_score(
    ec: float,
    lc: float,
    hr_norm: float,
    rc: float,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Calculate IQS = w1*EC + w2*LC + w3*(1 - HR) + w4*RC with all inputs in [0, 1]."""
    w = validate_iqs_weights(weights or DEFAULT_IQS_WEIGHTS)
    for name, val in [("EC", ec), ("LC", lc), ("HR", hr_norm), ("RC", rc)]:
        if val < 0.0 or val > 1.0:
            raise ValueError(f"Normalized metric {name}={val} must be in [0, 1].")

    iqs = (
        w["w1_ec"] * ec
        + w["w2_lc"] * lc
        + w["w3_hr"] * (1.0 - hr_norm)
        + w["w4_rc"] * rc
    )
    return round(float(iqs), 4)


def evaluate_iqs_batch(
    cases: List[CaseResult],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute per-case and aggregate IQS metrics across a list of CaseResult objects."""
    w = validate_iqs_weights(weights or DEFAULT_IQS_WEIGHTS)
    rows: List[Dict[str, Any]] = []
    claim_rows: List[Dict[str, Any]] = []

    for c in cases:
        m = evaluate_case_metrics(c)
        iqs = compute_iqs_score(
            ec=m["ec"],
            lc=m["lc"],
            hr_norm=m["hr_norm"],
            rc=m["rc"],
            weights=w,
        )
        m["iqs"] = iqs
        rows.append(m)
        for clm in m["claims"]:
            claim_rows.append(
                {
                    "case_id": c.case_id,
                    "tx_id": c.tx_id,
                    "critic_enabled": c.critic_enabled,
                    **clm,
                }
            )

    if not rows:
        return {
            "weights": w,
            "case_metrics_df": pd.DataFrame(),
            "claims_df": pd.DataFrame(),
            "summary": {},
        }

    df_cases = pd.DataFrame(
        [
            {
                "Case ID": r["case_id"],
                "Transaction ID": r["tx_id"],
                "EC": r["ec"],
                "LC": r["lc"],
                "HR (%)": r["hr_pct"],
                "1 - HR": r["one_minus_hr"],
                "RC": r["rc"],
                "IQS": r["iqs"],
                "Total Claims": r["total_claims"],
                "Unsupported Claims": r["unsupported_claims"],
                "Contradictory Claims": r["contradictory_claims"],
                "Missing EV ID Claims": r["missing_evidence_id_claims"],
                "Existing-but-Unsupported Claims": r["existing_but_unsupported_claims"],
                "Uncited Claims": r["uncited_factual_claims"],
                "Requires Revision": r["requires_revision"],
                "Revision Count": r["revision_count"],
                "Reasoning Mode": r["reasoning_mode"],
            }
            for r in rows
        ]
    )

    summary = {
        "n_cases": len(rows),
        "avg_ec": round(float(df_cases["EC"].mean()), 4),
        "avg_lc": round(float(df_cases["LC"].mean()), 4),
        "avg_hr_pct": round(float(df_cases["HR (%)"].mean()), 4),
        "avg_one_minus_hr": round(float(df_cases["1 - HR"].mean()), 4),
        "avg_rc": round(float(df_cases["RC"].mean()), 4),
        "avg_iqs": round(float(df_cases["IQS"].mean()), 4),
        "std_iqs": round(float(df_cases["IQS"].std(ddof=0)), 4),
        "total_claims": int(df_cases["Total Claims"].sum()),
        "total_unsupported_claims": int(df_cases["Unsupported Claims"].sum()),
        "reports_requiring_revision": int(df_cases["Requires Revision"].sum()),
    }

    return {
        "weights": w,
        "case_metrics": rows,
        "case_metrics_df": df_cases,
        "claims_df": pd.DataFrame(claim_rows),
        "summary": summary,
    }
