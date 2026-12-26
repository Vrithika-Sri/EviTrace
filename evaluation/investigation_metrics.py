"""Explicit, documented evaluation rubrics for EC, LC, and RC (Experiment 2)."""

from __future__ import annotations

from typing import Any, Dict, List
from evaluation.hallucination_evaluator import evaluate_report_claims
from investigation.evidence_manager import EvidenceManager
from investigation.schemas import CaseResult, InvestigationReport

REQUIRED_SECTION_KEYS = [
    "case_id",
    "flagged_transaction_details",
    "fraud_probability",
    "shap_explanation",
    "investigation_plan",
    "retrieved_transactional_evidence",
    "graph_analysis_results",
    "identified_fraud_typologies",
    "evidence_references",
    "critic_findings",
    "final_investigation_summary",
    "confidence_level",
    "manual_review_recommendation",
]

NARRATIVE_SECTION_KEYS = {
    "flagged_transaction_details",
    "fraud_probability",
    "shap_explanation",
    "retrieved_transactional_evidence",
    "graph_analysis_results",
    "identified_fraud_typologies",
    "final_investigation_summary",
    "manual_review_recommendation",
}


def compute_evidence_coverage(
    report: InvestigationReport,
    evidence_manager: EvidenceManager,
) -> Dict[str, Any]:
    """Compute Evidence Coverage (EC) in [0, 1].

    Procedure:
    - Collect all valid Evidence IDs registered for the case.
    - Collect unique valid Evidence IDs cited in the substantive narrative sections
      (excluding the bulk Evidence References index section 9).
    - EC = |cited_in_narrative ∩ available| / |available|.
    """
    available_ids = set(evidence_manager.all_ids())
    if not available_ids:
        return {"ec": 0.0, "cited_count": 0, "available_count": 0}

    cited_narrative = set()
    for sec in report.sections:
        if sec.section_key in NARRATIVE_SECTION_KEYS:
            for eid in sec.cited_evidence_ids:
                if eid in available_ids:
                    cited_narrative.add(eid)

    ec = len(cited_narrative) / len(available_ids)
    return {
        "ec": round(float(ec), 4),
        "cited_count": len(cited_narrative),
        "available_count": len(available_ids),
    }


def compute_report_completeness(report: InvestigationReport) -> Dict[str, Any]:
    """Compute Report Completeness (RC) in [0, 1] using the 13-section checklist."""
    present_map = {sec.section_key: sec.content.strip() for sec in report.sections}
    satisfied: List[str] = []
    missing: List[str] = []
    for key in REQUIRED_SECTION_KEYS:
        val = present_map.get(key, "")
        if len(val) >= 8:
            satisfied.append(key)
        else:
            missing.append(key)
    rc = len(satisfied) / len(REQUIRED_SECTION_KEYS)
    return {
        "rc": round(float(rc), 4),
        "satisfied_sections": len(satisfied),
        "total_required_sections": len(REQUIRED_SECTION_KEYS),
        "missing_sections": missing,
    }


def compute_logical_consistency(
    case_result: CaseResult,
    hallucination_eval: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute Logical Consistency (LC) in [0, 1] using a 4-part explicit rubric.

    Rubric:
    1. No contradictory claims (weight 0.35): 1.0 if 0 contradictions, penalized by 0.5 per contradiction.
    2. Supported claim ratio (weight 0.25): supported_claims / total_claims.
    3. Confidence-Critic-Probability alignment (weight 0.20):
       - LOW_CONFIDENCE Critic outcome must yield LOW report confidence.
       - Flagged probability >= 0.5 must include manual review recommendation.
    4. Graph & Typology alignment (weight 0.20):
       - Verifies report does not claim graph constructed when unavailable, and mentions
         matched typologies accurately in summary when matched.
    """
    report = case_result.final_report
    total_claims = max(1, hallucination_eval["total_claims"])
    contradictory = hallucination_eval["contradictory_claims_count"]
    supported = hallucination_eval["supported_claims"]

    c1_no_contra = max(0.0, 1.0 - 0.5 * contradictory)
    c2_support_ratio = supported / total_claims

    # Criterion 3: Confidence & recommendation alignment
    c3 = 1.0
    if report.critic_findings and report.critic_findings.outcome == "LOW_CONFIDENCE":
        if report.confidence_level != "LOW":
            c3 -= 0.5
    if case_result.fraud_probability >= 0.5 and "review" not in report.manual_review_recommendation.lower():
        c3 -= 0.5
    c3 = max(0.0, c3)

    # Criterion 4: Graph & typology alignment
    c4 = 1.0
    matched_typologies = [p.typology_name for p in case_result.pattern_results if p.match_status == "MATCHED"]
    summary_low = report.final_investigation_summary.lower()
    if matched_typologies:
        if not any(t.lower().split("/")[0].strip() in summary_low for t in matched_typologies):
            c4 -= 0.5
    if not case_result.graph_result.graph_available:
        g_sec = next((s.content.lower() for s in report.sections if s.section_key == "graph_analysis_results"), "")
        if "unavailable" not in g_sec and "limited" not in g_sec:
            c4 -= 0.5
    c4 = max(0.0, c4)

    lc = 0.35 * c1_no_contra + 0.25 * c2_support_ratio + 0.20 * c3 + 0.20 * c4
    return {
        "lc": round(float(lc), 4),
        "subscores": {
            "no_contradictions": round(c1_no_contra, 4),
            "supported_claim_ratio": round(c2_support_ratio, 4),
            "confidence_alignment": round(c3, 4),
            "graph_typology_alignment": round(c4, 4),
        },
    }


def rebuild_evidence_manager(case_result: CaseResult) -> EvidenceManager:
    """Reconstruct an EvidenceManager from a serialized CaseResult's evidence_records."""
    em = EvidenceManager(case_id=case_result.case_id)
    em._records = {r.evidence_id: r for r in case_result.evidence_records}
    em._order = [r.evidence_id for r in case_result.evidence_records]
    em._counter = len(em._order)
    return em


def evaluate_case_metrics(case_result: CaseResult) -> Dict[str, Any]:
    """Compute all 4 investigation metrics (EC, LC, HR, RC) + claim details for a CaseResult."""
    em = rebuild_evidence_manager(case_result)
    report = case_result.final_report

    hr_eval = evaluate_report_claims(
        report=report,
        evidence_manager=em,
        graph_result=case_result.graph_result,
        pattern_results=case_result.pattern_results,
    )
    ec_res = compute_evidence_coverage(report=report, evidence_manager=em)
    rc_res = compute_report_completeness(report=report)
    lc_res = compute_logical_consistency(case_result=case_result, hallucination_eval=hr_eval)

    return {
        "case_id": case_result.case_id,
        "tx_id": case_result.tx_id,
        "critic_enabled": case_result.critic_enabled,
        "reasoning_mode": case_result.reasoning_mode,
        "ec": ec_res["ec"],
        "lc": lc_res["lc"],
        "hr_pct": hr_eval["hallucination_rate_pct"],
        "hr_norm": hr_eval["hallucination_rate_norm"],
        "one_minus_hr": round(1.0 - hr_eval["hallucination_rate_norm"], 4),
        "rc": rc_res["rc"],
        "total_claims": hr_eval["total_claims"],
        "supported_claims": hr_eval["supported_claims"],
        "unsupported_claims": hr_eval["total_hallucinated_or_unsupported"],
        "contradictory_claims": hr_eval["contradictory_claims_count"],
        "unverifiable_claims": hr_eval["unverifiable_claims_count"],
        "missing_evidence_id_claims": hr_eval["missing_evidence_id_claims"],
        "existing_but_unsupported_claims": hr_eval["existing_but_unsupported_claims"],
        "uncited_factual_claims": hr_eval["uncited_factual_claims"],
        "requires_revision": case_result.requires_revision,
        "revision_count": case_result.revision_count,
        "ec_details": ec_res,
        "lc_details": lc_res,
        "rc_details": rc_res,
        "claims": [c.model_dump() for c in hr_eval["claims"]],
    }
