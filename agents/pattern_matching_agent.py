"""Pattern Matching Agent: transparent rule-based fraud typology indicators."""

from __future__ import annotations

from typing import Any, Dict, List
import pandas as pd

from config import (
    DEFAULT_ATO_DRAIN_THRESHOLD,
    DEFAULT_STRUCTURING_LOWER,
    DEFAULT_STRUCTURING_MIN_COUNT,
    DEFAULT_STRUCTURING_UPPER,
)
from detection.dataset_manager import DatasetSchema
from investigation.evidence_manager import EvidenceManager
from investigation.schemas import (
    EvidenceRecord,
    GraphAnalysisResult,
    InvestigationPlan,
    PatternMatchResult,
)


def run_pattern_matching_agent(
    plan: InvestigationPlan,
    tx_row: Dict[str, Any],
    retrieved_records: List[EvidenceRecord],
    retrieved_df: pd.DataFrame,
    graph_result: GraphAnalysisResult,
    schema: DatasetSchema,
    evidence_manager: EvidenceManager,
    structuring_lower: float = DEFAULT_STRUCTURING_LOWER,
    structuring_upper: float = DEFAULT_STRUCTURING_UPPER,
    structuring_min_count: int = DEFAULT_STRUCTURING_MIN_COUNT,
    ato_drain_threshold: float = DEFAULT_ATO_DRAIN_THRESHOLD,
) -> List[PatternMatchResult]:
    """Evaluate transparent, configurable rules for 4 fraud typologies.

    - Structuring thresholds are configurable (default 7,500-10,000, min_count=3)
      and reflect only sub-threshold splitting; non-structuring fraud (e.g. high-value
      PaySim transfers) is expected to show NOT_MATCHED here.
    - Account Takeover requires device or IP telemetry in addition to balance behavior;
      when device/IP columns are unavailable, ATO returns UNAVAILABLE rather than
      claiming confirmed ATO from balance drain alone.
    - Never fabricates matches or declares definitive fraud solely from typology match.
    """
    results: List[PatternMatchResult] = []
    amt_col = schema.amount_col
    orig_col = schema.orig_account_col
    dest_col = schema.dest_account_col

    flagged_ev_ids = [
        e.evidence_id for e in evidence_manager.by_agent("FlaggedTransaction")
    ]
    retriever_ev_ids = [e.evidence_id for e in retrieved_records]

    # Combine flagged tx + retrieved_df for count/amount checks
    combined_rows = [tx_row]
    if not retrieved_df.empty:
        combined_rows.extend(retrieved_df.to_dict(orient="records"))
    combined_df = pd.DataFrame(combined_rows)

    # ------------------------------------------------------------------
    # 1. Structuring / Smurfing
    # ------------------------------------------------------------------
    if not amt_col or amt_col not in combined_df.columns or not orig_col:
        results.append(
            PatternMatchResult(
                typology_name="Structuring / Smurfing",
                match_status="UNAVAILABLE",
                explanation="Required amount or origin account column is unavailable in dataset.",
            )
        )
    else:
        orig_val = tx_row.get(orig_col)
        same_orig = (
            combined_df[combined_df[orig_col].astype(str) == str(orig_val)]
            if orig_val is not None and orig_col in combined_df.columns
            else pd.DataFrame()
        )
        amts = pd.to_numeric(same_orig[amt_col], errors="coerce").dropna() if not same_orig.empty else pd.Series([], dtype=float)
        near_thresh = amts[(amts >= structuring_lower) & (amts < structuring_upper)]
        if len(near_thresh) >= structuring_min_count:
            supporting_ids = list(
                dict.fromkeys(
                    flagged_ev_ids
                    + [
                        e.evidence_id
                        for e in retrieved_records
                        if e.details.get(orig_col) == orig_val
                    ]
                )
            )
            ev = evidence_manager.add_evidence(
                tx_id=plan.tx_id,
                source_agent="PatternMatchingAgent",
                category="behavioural",
                summary=(
                    f"Structuring / Smurfing indicator: {len(near_thresh)} transactions from {orig_val} "
                    f"between {structuring_lower:.0f} and {structuring_upper:.0f} within retrieval window."
                ),
                details={
                    "typology": "Structuring / Smurfing",
                    "near_threshold_count": int(len(near_thresh)),
                    "structuring_lower": structuring_lower,
                    "structuring_upper": structuring_upper,
                    "amounts": [round(float(x), 2) for x in near_thresh.tolist()],
                },
            )
            supporting_ids.append(ev.evidence_id)
            results.append(
                PatternMatchResult(
                    typology_name="Structuring / Smurfing",
                    match_status="MATCHED",
                    matching_indicators=[
                        f"{len(near_thresh)} near-threshold transactions ({structuring_lower:.0f}-{structuring_upper:.0f}) by origin {orig_val}"
                    ],
                    supporting_evidence_ids=supporting_ids,
                    explanation=(
                        f"Observed {len(near_thresh)} transactions just below {structuring_upper:.0f}; "
                        "suggests potential threshold-avoidance structuring requiring manual verification."
                    ),
                )
            )
        else:
            results.append(
                PatternMatchResult(
                    typology_name="Structuring / Smurfing",
                    match_status="NOT_MATCHED",
                    supporting_evidence_ids=flagged_ev_ids,
                    explanation=(
                        f"No near-threshold structuring cluster observed for origin {orig_val} "
                        "(non-structuring fraud typologies such as high-value transfers may still apply)."
                    ),
                )
            )

    # ------------------------------------------------------------------
    # 2. Mule Account Layering
    # ------------------------------------------------------------------
    if not graph_result.graph_available:
        results.append(
            PatternMatchResult(
                typology_name="Mule Account Layering",
                match_status="UNAVAILABLE",
                explanation="Account relationship graph unavailable; cannot evaluate multi-hop layering.",
            )
        )
    else:
        layer_indicators = []
        if graph_result.multi_hop_paths_count >= 1:
            layer_indicators.append(
                f"{graph_result.multi_hop_paths_count} multi-hop money flow path(s) detected"
            )
        if graph_result.dest_in_degree and graph_result.dest_in_degree >= 2 and graph_result.dest_out_degree and graph_result.dest_out_degree >= 1:
            layer_indicators.append(
                f"Destination {graph_result.dest_account} exhibits intermediary fan-in={graph_result.dest_in_degree}, out={graph_result.dest_out_degree}"
            )
        if graph_result.circular_patterns:
            layer_indicators.append(
                f"{len(graph_result.circular_patterns)} circular account flow cycle(s) observed"
            )

        if layer_indicators:
            supporting_ids = list(dict.fromkeys(graph_result.evidence_ids + retriever_ev_ids[:5]))
            ev = evidence_manager.add_evidence(
                tx_id=plan.tx_id,
                source_agent="PatternMatchingAgent",
                category="relational",
                summary="Mule Account Layering indicator: " + "; ".join(layer_indicators),
                details={"typology": "Mule Account Layering", "indicators": layer_indicators},
            )
            supporting_ids.append(ev.evidence_id)
            results.append(
                PatternMatchResult(
                    typology_name="Mule Account Layering",
                    match_status="MATCHED",
                    matching_indicators=layer_indicators,
                    supporting_evidence_ids=supporting_ids,
                    explanation=(
                        "Multi-hop or intermediary account topology consistent with layering behavior; "
                        "warrants analyst review rather than automatic fraud attribution."
                    ),
                )
            )
        else:
            results.append(
                PatternMatchResult(
                    typology_name="Mule Account Layering",
                    match_status="NOT_MATCHED",
                    supporting_evidence_ids=graph_result.evidence_ids,
                    explanation="No multi-hop paths, circular flows, or intermediary fan-in/out layering observed.",
                )
            )

    # ------------------------------------------------------------------
    # 3. Rapid Pass-through
    # ------------------------------------------------------------------
    if not graph_result.graph_available:
        results.append(
            PatternMatchResult(
                typology_name="Rapid Pass-through",
                match_status="UNAVAILABLE",
                explanation="Account relationship graph unavailable; cannot evaluate pass-through velocity.",
            )
        )
    elif graph_result.rapid_pass_through_detected:
        supporting_ids = list(dict.fromkeys(graph_result.evidence_ids))
        ev = evidence_manager.add_evidence(
            tx_id=plan.tx_id,
            source_agent="PatternMatchingAgent",
            category="behavioural",
            summary="Rapid Pass-through indicator: " + "; ".join(graph_result.rapid_pass_through_details),
            details={
                "typology": "Rapid Pass-through",
                "details": graph_result.rapid_pass_through_details,
            },
        )
        supporting_ids.append(ev.evidence_id)
        results.append(
            PatternMatchResult(
                typology_name="Rapid Pass-through",
                match_status="MATCHED",
                matching_indicators=graph_result.rapid_pass_through_details,
                supporting_evidence_ids=supporting_ids,
                explanation="Inbound funds appear to be forwarded rapidly across connected accounts in the graph window.",
            )
        )
    else:
        results.append(
            PatternMatchResult(
                typology_name="Rapid Pass-through",
                match_status="NOT_MATCHED",
                supporting_evidence_ids=graph_result.evidence_ids,
                explanation="No rapid inbound-to-outbound pass-through behavior detected in the graph window.",
            )
        )

    # ------------------------------------------------------------------
    # 4. Account Takeover (ATO) Indicators
    # ------------------------------------------------------------------
    has_balance_fields = bool(
        schema.orig_old_bal_col
        and schema.amount_col
        and tx_row.get(schema.orig_old_bal_col) is not None
        and tx_row.get(schema.amount_col) is not None
    )
    has_device_or_ip = bool(
        (schema.device_col and tx_row.get(schema.device_col) is not None)
        or (schema.ip_col and tx_row.get(schema.ip_col) is not None)
    )

    if not has_device_or_ip:
        drain_note = ""
        if has_balance_fields:
            old_b = float(tx_row[schema.orig_old_bal_col])
            amt = float(tx_row[schema.amount_col])
            if old_b > 0 and (amt / old_b) >= ato_drain_threshold:
                drain_note = " Balance-drain behavior alone is insufficient to confirm ATO without device/IP telemetry."
        results.append(
            PatternMatchResult(
                typology_name="Account Takeover Indicators",
                match_status="UNAVAILABLE",
                supporting_evidence_ids=list(flagged_ev_ids) if has_balance_fields else [],
                explanation=(
                    "Device and IP telemetry required to evaluate Account Takeover indicators are unavailable in this dataset."
                    + drain_note
                ),
            )
        )
    else:
        ato_indicators: List[str] = []
        supporting_ids = list(flagged_ev_ids)

        if has_balance_fields:
            old_b = float(tx_row[schema.orig_old_bal_col])
            amt = float(tx_row[schema.amount_col])
            if old_b > 0:
                drain_ratio = amt / old_b
                if drain_ratio >= ato_drain_threshold:
                    ato_indicators.append(
                        f"High balance drain ratio ({drain_ratio:.2%}; amount={amt:.2f} vs old_balance={old_b:.2f})"
                    )

        if has_device_or_ip and not retrieved_df.empty and orig_col and orig_col in retrieved_df.columns:
            orig_val = tx_row.get(orig_col)
            hist_orig = retrieved_df[retrieved_df[orig_col].astype(str) == str(orig_val)]
            if not hist_orig.empty:
                if schema.device_col and schema.device_col in hist_orig.columns and tx_row.get(schema.device_col):
                    cur_dev = str(tx_row[schema.device_col])
                    prev_devs = set(hist_orig[schema.device_col].dropna().astype(str))
                    if prev_devs and cur_dev not in prev_devs:
                        ato_indicators.append(f"New/unseen device ({cur_dev}) relative to origin history")
                if schema.ip_col and schema.ip_col in hist_orig.columns and tx_row.get(schema.ip_col):
                    cur_ip = str(tx_row[schema.ip_col])
                    prev_ips = set(hist_orig[schema.ip_col].dropna().astype(str))
                    if prev_ips and cur_ip not in prev_ips:
                        ato_indicators.append(f"New/unseen IP ({cur_ip}) relative to origin history")

        # Also check explicit ANOM/ATO markers in device name if present in synthetic/real logs
        if schema.device_col and tx_row.get(schema.device_col) is not None:
            dev_s = str(tx_row[schema.device_col])
            if "ATO" in dev_s.upper() or "ANOM" in dev_s.upper():
                ato_indicators.append(f"Anomalous device identifier observed: {dev_s}")

        if ato_indicators:
            ev = evidence_manager.add_evidence(
                tx_id=plan.tx_id,
                source_agent="PatternMatchingAgent",
                category="behavioural",
                summary="Account Takeover indicator: " + "; ".join(ato_indicators),
                details={"typology": "Account Takeover Indicators", "indicators": ato_indicators},
            )
            supporting_ids.append(ev.evidence_id)
            results.append(
                PatternMatchResult(
                    typology_name="Account Takeover Indicators",
                    match_status="MATCHED",
                    matching_indicators=ato_indicators,
                    supporting_evidence_ids=list(dict.fromkeys(supporting_ids + retriever_ev_ids[:3])),
                    explanation=(
                        "Indicators consistent with potential account takeover (high balance depletion and/or "
                        "device/IP shift); requires customer/session verification."
                    ),
                )
            )
        else:
            results.append(
                PatternMatchResult(
                    typology_name="Account Takeover Indicators",
                    match_status="NOT_MATCHED",
                    supporting_evidence_ids=supporting_ids,
                    explanation="No high balance drain or device/IP anomaly detected.",
                )
            )

    return results
