"""Human evaluation storage and agreement/correlation analysis (Experiment 5)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from config import DEFAULT_IQS_WEIGHTS, OUTPUT_RESULTS_DIR
from evaluation.iqs_calculator import compute_iqs_score

HUMAN_EVAL_FILE = OUTPUT_RESULTS_DIR / "human_evaluations.json"


def load_human_evaluations(path: Path = HUMAN_EVAL_FILE) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_human_evaluation(
    case_id: str,
    tx_id: str,
    reviewer_id: str,
    evidence_relevance: float,
    logical_consistency: float,
    factual_support: float,
    report_completeness: float,
    automated_iqs: float,
    notes: str = "",
    weights: Dict[str, float] | None = None,
    path: Path = HUMAN_EVAL_FILE,
) -> Dict[str, Any]:
    """Store a human reviewer's 0-1 normalized ratings separately from automated scores."""
    human_iqs = compute_iqs_score(
        ec=float(evidence_relevance),
        lc=float(logical_consistency),
        hr_norm=float(1.0 - float(factual_support)),
        rc=float(report_completeness),
        weights=weights or DEFAULT_IQS_WEIGHTS,
    )
    entry = {
        "case_id": case_id,
        "tx_id": tx_id,
        "reviewer_id": reviewer_id or "anonymous_reviewer",
        "evidence_relevance": round(float(evidence_relevance), 4),
        "logical_consistency": round(float(logical_consistency), 4),
        "factual_support": round(float(factual_support), 4),
        "report_completeness": round(float(report_completeness), 4),
        "human_iqs": human_iqs,
        "automated_iqs": round(float(automated_iqs), 4),
        "notes": notes,
        "evaluation_source": "human_evaluation",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    records = load_human_evaluations(path)
    # Replace prior review by same reviewer for same case, or append
    records = [
        r
        for r in records
        if not (r.get("case_id") == case_id and r.get("reviewer_id") == entry["reviewer_id"])
    ]
    records.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return entry


def compute_human_agreement(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate agreement/correlation between human IQS and automated IQS when n >= 3."""
    n = len(records)
    if n == 0:
        return {"n": 0, "status": "No human evaluations recorded yet."}
    df = pd.DataFrame(records)
    mae = float((df["human_iqs"] - df["automated_iqs"]).abs().mean())
    if n < 3 or df["human_iqs"].nunique() < 2 or df["automated_iqs"].nunique() < 2:
        return {
            "n": n,
            "mae": round(mae, 4),
            "pearson_r": None,
            "spearman_rho": None,
            "status": "Need >= 3 varied human evaluations to compute reliable correlation.",
        }
    pr, pp = pearsonr(df["human_iqs"], df["automated_iqs"])
    sr, sp = spearmanr(df["human_iqs"], df["automated_iqs"])
    return {
        "n": n,
        "mae": round(mae, 4),
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 4),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": round(float(sp), 4),
        "status": "Computed",
    }
