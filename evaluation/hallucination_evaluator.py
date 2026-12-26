"""Dedicated claim-level Hallucination Evaluator (Experiment 4).

Distinguishes:
1. Supported claim (valid Evidence ID + grounded numbers/entities + non-contradictory)
2. Missing Evidence ID (cited EV-XXX does not exist) -> unsupported
3. Existing-but-unsupported Evidence ID (cited EV-XXX exists, but lacks the claimed values/facts) -> unsupported
4. Uncited factual claim (contains empirical facts/numbers without any EV-XXX citation) -> unsupported
5. Contradictory claim (conflicts with cited evidence or measured graph/pattern outputs) -> contradictory
6. Unverifiable claim (qualitative/procedural statement lacking testable evidence binding) -> unverifiable
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from investigation.evidence_manager import EvidenceManager
from investigation.schemas import (
    AtomicClaim,
    GraphAnalysisResult,
    InvestigationReport,
    PatternMatchResult,
)

EVIDENCE_ID_PATTERN = re.compile(r"\bEV-\d{3,}\b")
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_-])[-+]?\d[\d,]*(?:\.\d+)?%?")


def _extract_numbers(text: str) -> List[float]:
    """Extract numeric magnitudes from text (ignoring Evidence IDs and Case/TX IDs)."""
    cleaned = EVIDENCE_ID_PATTERN.sub(" ", text)
    # Remove tokens like TX_0001, C1001, DEMO_TX_0001, CASE_001
    cleaned = re.sub(r"\b[A-Za-z]+[-_]\w*\d+\w*\b", " ", cleaned)
    cleaned = re.sub(r"\b[A-Za-z]\d{2,}\b", " ", cleaned)
    nums: List[float] = []
    for raw in NUMBER_PATTERN.findall(cleaned):
        s = raw.replace(",", "").rstrip("%")
        try:
            nums.append(float(s))
        except ValueError:
            continue
    return nums


def _flatten_evidence_numbers(evidence_records: List[Any]) -> Set[float]:
    """Collect all numeric values present in a list of EvidenceRecord objects."""
    vals: Set[float] = set()
    for rec in evidence_records:
        blob = rec.summary + " " + json.dumps(rec.details, default=str)
        for n in _extract_numbers(blob):
            vals.add(n)
            # Also store percentage-scaled variants (e.g. 0.95 <-> 95.0)
            if 0.0 <= n <= 1.0:
                vals.add(round(n * 100.0, 4))
            elif 1.0 < n <= 100.0:
                vals.add(round(n / 100.0, 6))
    return vals


def _number_matches(target: float, pool: Set[float]) -> bool:
    for p in pool:
        tol = max(0.05, abs(p) * 0.015)
        if abs(target - p) <= tol:
            return True
    return False


def extract_atomic_claims(report: InvestigationReport) -> List[Tuple[str, str]]:
    """Split substantive report sections into (section_key, claim_text) pairs."""
    target_sections = {
        "flagged_transaction_details",
        "shap_explanation",
        "retrieved_transactional_evidence",
        "graph_analysis_results",
        "identified_fraud_typologies",
        "final_investigation_summary",
        "manual_review_recommendation",
    }
    claims: List[Tuple[str, str]] = []
    for sec in report.sections:
        if sec.section_key not in target_sections:
            continue
        lines = [ln.strip() for ln in sec.content.splitlines() if ln.strip()]
        for ln in lines:
            # Strip markdown bullet prefix
            ln_clean = re.sub(r"^[-*•]\s+", "", ln).strip()
            if not ln_clean or ln_clean.startswith("#"):
                continue
            # Split multi-sentence lines cleanly while preserving decimals and trailing [EV-XXX] citations
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])|(?<=\])\s+(?=[A-Z])", ln_clean)
            for s in sentences:
                s = s.strip()
                if len(s) >= 12:
                    claims.append((sec.section_key, s))
    return claims


def _check_contradictions(
    claim_text: str,
    graph_result: Optional[GraphAnalysisResult],
    pattern_results: List[PatternMatchResult],
) -> Optional[str]:
    """Check explicit contradictions between claim text and verified graph/pattern states."""
    low = claim_text.lower()

    if graph_result is not None:
        if "circular" in low and ("detected" in low or "found" in low or "observed" in low):
            circular_negated = bool(
                re.search(r"\b(?:no|not|without|zero)\b[^.;]*\bcircular\b", low)
            ) or any(
                neg in low
                for neg in [
                    "0 circular",
                    "circular patterns observed: 0",
                    "circular_patterns=0",
                    "none",
                ]
            )
            if not circular_negated:
                if not graph_result.circular_patterns:
                    return "Claim asserts circular pattern detected, but graph circular_patterns is empty."
        if "rapid pass-through" in low and ("detected" in low or "observed" in low):
            if not any(
                neg in low
                for neg in ["no rapid", "not detected", "not_matched", "rapid_pass_through_detected=false"]
            ):
                if not graph_result.rapid_pass_through_detected:
                    return "Claim asserts rapid pass-through detected, but graph rapid_pass_through_detected is False."
        if ("graph" in low and "constructed" in low) and not graph_result.graph_available:
            return "Claim asserts transaction graph was constructed, but graph_available is False."

    for pm in pattern_results:
        t_low = pm.typology_name.lower()
        if t_low in low or t_low.split("/")[0].strip() in low:
            claims_match = any(
                k in low for k in ["matched", "match status: matched", "indicator detected"]
            ) and not any(k in low for k in ["not_matched", "not matched", "unavailable", "no "])
            if claims_match and pm.match_status != "MATCHED":
                return (
                    f"Claim asserts typology '{pm.typology_name}' matched, "
                    f"but actual status is '{pm.match_status}'."
                )

    return None


def evaluate_report_claims(
    report: InvestigationReport,
    evidence_manager: EvidenceManager,
    graph_result: Optional[GraphAnalysisResult] = None,
    pattern_results: Optional[List[PatternMatchResult]] = None,
) -> Dict[str, Any]:
    """Evaluate every atomic claim in an InvestigationReport against EvidenceManager.

    Returns detailed claim-level records, distinction between missing vs existing-but-unsupported
    citations, contradiction counts, and Hallucination Rate (%).
    """
    raw_claims = extract_atomic_claims(report)
    pattern_results = pattern_results or []

    evaluated_claims: List[AtomicClaim] = []
    missing_id_claims = 0
    existing_unsupported_claims = 0
    uncited_claims = 0

    for idx, (sec_key, text) in enumerate(raw_claims, start=1):
        cid = f"CLM-{idx:03d}"
        cited_ids = list(dict.fromkeys(EVIDENCE_ID_PATTERN.findall(text)))
        missing_ids = [eid for eid in cited_ids if not evidence_manager.exists(eid)]
        existing_records = [
            evidence_manager.get(eid)
            for eid in cited_ids
            if evidence_manager.exists(eid) and evidence_manager.get(eid) is not None
        ]

        # 1. Check contradictions first
        contradiction_msg = _check_contradictions(text, graph_result, pattern_results)
        if contradiction_msg:
            evaluated_claims.append(
                AtomicClaim(
                    claim_id=cid,
                    section=sec_key,
                    claim_text=text,
                    cited_evidence_ids=cited_ids,
                    verification_status="contradictory",
                    failure_reason=contradiction_msg,
                    missing_evidence_ids=missing_ids,
                )
            )
            continue

        # 2. Missing Evidence IDs
        if missing_ids:
            missing_id_claims += 1
            evaluated_claims.append(
                AtomicClaim(
                    claim_id=cid,
                    section=sec_key,
                    claim_text=text,
                    cited_evidence_ids=cited_ids,
                    verification_status="unsupported",
                    failure_reason=f"Missing Evidence ID(s) not in registry: {', '.join(missing_ids)}",
                    missing_evidence_ids=missing_ids,
                )
            )
            continue

        claim_nums = _extract_numbers(text)

        # 3. No Evidence IDs cited
        if not cited_ids:
            # Factual claims with numbers or empirical assertions without citations are unsupported
            has_empirical_tokens = bool(claim_nums) or any(
                kw in text.lower()
                for kw in [
                    "matched",
                    "transactions",
                    "account",
                    "degree",
                    "probability",
                    "shap",
                    "amount",
                    "pass-through",
                    "structuring",
                    "layering",
                    "takeover",
                    "fraud",
                ]
            )
            if has_empirical_tokens:
                uncited_claims += 1
                evaluated_claims.append(
                    AtomicClaim(
                        claim_id=cid,
                        section=sec_key,
                        claim_text=text,
                        cited_evidence_ids=[],
                        verification_status="unsupported",
                        failure_reason="Uncited factual claim (no Evidence ID referenced).",
                    )
                )
            else:
                evaluated_claims.append(
                    AtomicClaim(
                        claim_id=cid,
                        section=sec_key,
                        claim_text=text,
                        cited_evidence_ids=[],
                        verification_status="unverifiable",
                        failure_reason="Procedural/qualitative statement without empirical evidence binding.",
                    )
                )
            continue

        # 4. Existing Evidence IDs cited: verify values and textual support (never treat ID existence as proof!)
        ev_num_pool = _flatten_evidence_numbers(existing_records)
        unmatched_nums = [n for n in claim_nums if not _number_matches(n, ev_num_pool)]

        # Also check textual/key-term relevance between claim and cited evidence
        ev_blob = " ".join(
            (r.summary + " " + json.dumps(r.details, default=str)).lower()
            for r in existing_records
        )
        # Filter meaningful words (>4 chars) from claim to check topical overlap
        claim_words = {
            w
            for w in re.findall(r"[a-z]{5,}", text.lower())
            if w
            not in {
                "transaction",
                "flagged",
                "evidence",
                "investigation",
                "review",
                "manual",
                "summary",
                "analysis",
                "report",
                "based",
                "warrants",
                "indicates",
                "should",
                "within",
                "without",
            }
        }
        overlap = [w for w in claim_words if w in ev_blob]

        if unmatched_nums:
            existing_unsupported_claims += 1
            evaluated_claims.append(
                AtomicClaim(
                    claim_id=cid,
                    section=sec_key,
                    claim_text=text,
                    cited_evidence_ids=cited_ids,
                    verification_status="unsupported",
                    failure_reason=(
                        "Cited Evidence ID(s) exist, but claim contains numeric values not found in cited evidence: "
                        + ", ".join(str(x) for x in unmatched_nums)
                    ),
                    existing_but_unsupported_ids=cited_ids,
                    hallucinated_values=[str(x) for x in unmatched_nums],
                )
            )
        elif claim_words and not overlap:
            existing_unsupported_claims += 1
            evaluated_claims.append(
                AtomicClaim(
                    claim_id=cid,
                    section=sec_key,
                    claim_text=text,
                    cited_evidence_ids=cited_ids,
                    verification_status="unsupported",
                    failure_reason=(
                        "Cited Evidence ID(s) exist, but their content does not support the claim topic."
                    ),
                    existing_but_unsupported_ids=cited_ids,
                )
            )
        else:
            evaluated_claims.append(
                AtomicClaim(
                    claim_id=cid,
                    section=sec_key,
                    claim_text=text,
                    cited_evidence_ids=cited_ids,
                    verification_status="supported",
                )
            )

    total_claims = len(evaluated_claims)
    supported_count = sum(1 for c in evaluated_claims if c.verification_status == "supported")
    unsupported_only = sum(1 for c in evaluated_claims if c.verification_status == "unsupported")
    contradictory_count = sum(1 for c in evaluated_claims if c.verification_status == "contradictory")
    unverifiable_count = sum(1 for c in evaluated_claims if c.verification_status == "unverifiable")

    # Unsupported atomic claims in HR numerator include unsupported + contradictory claims
    total_unsupported = unsupported_only + contradictory_count
    hr_pct = (total_unsupported / total_claims * 100.0) if total_claims > 0 else 0.0

    return {
        "total_claims": total_claims,
        "supported_claims": supported_count,
        "unsupported_claims_count": unsupported_only,
        "contradictory_claims_count": contradictory_count,
        "unverifiable_claims_count": unverifiable_count,
        "total_hallucinated_or_unsupported": total_unsupported,
        "missing_evidence_id_claims": missing_id_claims,
        "existing_but_unsupported_claims": existing_unsupported_claims,
        "uncited_factual_claims": uncited_claims,
        "hallucination_rate_pct": round(hr_pct, 4),
        "hallucination_rate_norm": round(hr_pct / 100.0, 6),
        "claims": evaluated_claims,
    }
