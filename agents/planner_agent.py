"""Planner Agent: creates structured investigation plan based on transaction and schema."""

from __future__ import annotations

from typing import Any, Dict, List
from detection.dataset_manager import DatasetSchema
from investigation.evidence_manager import EvidenceManager
from investigation.schemas import InvestigationPlan
from agents.llm_client import get_reasoning_mode


ALL_TYPOLOGIES = [
    "Structuring / Smurfing",
    "Mule Account Layering",
    "Rapid Pass-through",
    "Account Takeover Indicators",
]


def run_planner_agent(
    case_id: str,
    tx_row: Dict[str, Any],
    fraud_probability: float,
    shap_contributions: List[Dict[str, Any]],
    schema: DatasetSchema,
    evidence_manager: EvidenceManager,
    retrieval_time_window: int = 10,
    use_llm: bool = True,
) -> InvestigationPlan:
    """Analyze the flagged transaction & schema to produce a structured InvestigationPlan.

    Also registers baseline flagged transaction details and SHAP explanations as traceable
    EvidenceRecord entries so downstream claims can cite them with valid Evidence IDs.
    """
    tx_id = str(tx_row.get(schema.tx_id_col or "tx_id", tx_row.get("tx_id", "UNKNOWN")))
    ts_val = tx_row.get(schema.timestamp_col) if schema.timestamp_col else None
    ts_str = str(ts_val) if ts_val is not None else None

    # Register Flagged Transaction core record
    amt_val = tx_row.get(schema.amount_col) if schema.amount_col else None
    tx_type_val = tx_row.get(schema.tx_type_col) if schema.tx_type_col else None
    orig_val = tx_row.get(schema.orig_account_col) if schema.orig_account_col else None
    dest_val = tx_row.get(schema.dest_account_col) if schema.dest_account_col else None

    safe_tx_details = {
        k: v
        for k, v in tx_row.items()
        if k != schema.target_col and k not in schema.leaky_cols
    }
    safe_tx_details["fraud_probability"] = round(float(fraud_probability), 6)

    evidence_manager.add_evidence(
        tx_id=tx_id,
        source_agent="FlaggedTransaction",
        category="transactional",
        timestamp=ts_str,
        summary=(
            f"Flagged transaction {tx_id} scored fraud_probability={fraud_probability:.4f}"
            + (f", amount={amt_val}" if amt_val is not None else "")
            + (f", type={tx_type_val}" if tx_type_val is not None else "")
            + (f", origin={orig_val}" if orig_val is not None else "")
            + (f", destination={dest_val}" if dest_val is not None else "")
        ),
        details=safe_tx_details,
    )

    if shap_contributions:
        top_feats = [
            f"{c['feature']} ({c['shap_value']:+.4f}, {c['direction']})"
            for c in shap_contributions[:5]
        ]
        evidence_manager.add_evidence(
            tx_id=tx_id,
            source_agent="SHAPExplainer",
            category="behavioural",
            timestamp=ts_str,
            summary="Post-hoc XGBoost SHAP top contributors: " + "; ".join(top_feats),
            details={"top_shap_contributions": shap_contributions[:8]},
        )

    has_retrieval_keys = any(
        col is not None and col in tx_row and tx_row.get(col) is not None
        for col in [
            schema.orig_account_col,
            schema.dest_account_col,
            schema.device_col,
            schema.card_col,
            schema.email_col,
            schema.ip_col,
        ]
    )

    has_graph_keys = bool(
        schema.orig_account_col
        and schema.dest_account_col
        and tx_row.get(schema.orig_account_col) is not None
        and tx_row.get(schema.dest_account_col) is not None
    )

    graph_reason = None
    if not has_graph_keys:
        graph_reason = (
            "Dataset schema lacks both origin and destination account identifiers "
            "needed to construct an account relationship graph."
        )

    tasks: List[str] = ["Inspect flagged transaction attributes and SHAP feature contributions"]
    if has_retrieval_keys:
        tasks.append(
            f"Retrieve historical and related entity transactions within window={retrieval_time_window}"
        )
    else:
        tasks.append("Record retrieval limitation due to missing entity/account identifiers")

    if has_graph_keys:
        tasks.append("Construct NetworkX transaction graph and analyze multi-hop/circular/pass-through flows")
    else:
        tasks.append("Report graph analysis limitation due to missing origin/destination account fields")

    tasks.append("Evaluate rule-based fraud typologies (Structuring, Layering, Rapid Pass-through, ATO)")

    return InvestigationPlan(
        case_id=case_id,
        tx_id=tx_id,
        requires_retrieval=has_retrieval_keys,
        requires_graph_analysis=has_graph_keys,
        graph_unavailable_reason=graph_reason,
        typologies_to_examine=list(ALL_TYPOLOGIES),
        retrieval_time_window=retrieval_time_window,
        investigation_tasks=tasks,
        reasoning_mode=get_reasoning_mode(use_llm=use_llm),
    )
