"""Critic Agent: verifies draft investigation claims against registered evidence."""

from __future__ import annotations

from typing import List, Optional
from agents.llm_client import call_optional_llm, get_reasoning_mode
from evaluation.hallucination_evaluator import evaluate_report_claims
from investigation.evidence_manager import EvidenceManager
from investigation.schemas import (
    CriticVerification,
    GraphAnalysisResult,
    InvestigationReport,
    PatternMatchResult,
)


def run_critic_agent(
    report: InvestigationReport,
    evidence_manager: EvidenceManager,
    graph_result: Optional[GraphAnalysisResult],
    pattern_results: List[PatternMatchResult],
    revision_round: int,
    max_revisions: int = 2,
    use_llm: bool = True,
) -> CriticVerification:
    """Inspect atomic claims in report against EvidenceManager and assign Critic decision.

    Never silently converts unsupported claims into supported claims.
    Distinguishes valid evidence references, existing-but-unsupporting references,
    missing Evidence IDs, and contradictory claims.
    """
    eval_res = evaluate_report_claims(
        report=report,
        evidence_manager=evidence_manager,
        graph_result=graph_result,
        pattern_results=pattern_results,
    )

    claims = eval_res["claims"]
    unsupported = [
        c for c in claims if c.verification_status in ("unsupported", "contradictory")
    ]
    unverifiable = [c for c in claims if c.verification_status == "unverifiable"]

    feedback: List[str] = []
    for uc in unsupported:
        feedback.append(
            f"[{uc.claim_id} in {uc.section}] {uc.verification_status.upper()}: "
            f"{uc.failure_reason} | Text: \"{uc.claim_text}\""
        )

    # Optional LLM secondary sanity note (cannot override deterministic rejection!)
    reasoning_mode = get_reasoning_mode(use_llm=use_llm)
    if reasoning_mode == "llm_assisted" and unsupported:
        llm_note = call_optional_llm(
            system_prompt=(
                "You are a strict fraud audit Critic Agent. Summarize how to fix the listed "
                "unsupported claims using ONLY the existing Evidence IDs. Do not invent facts."
            ),
            user_prompt="\n".join(feedback[:8]),
            use_llm=True,
        )
        if llm_note:
            feedback.append(f"LLM Reviewer Guidance: {llm_note}")

    if not unsupported and len(unverifiable) == 0:
        outcome = "APPROVED"
    elif not unsupported and len(unverifiable) > 0:
        outcome = "APPROVED"
    elif revision_round < max_revisions:
        outcome = "REQUEST_REVISION"
    else:
        outcome = "LOW_CONFIDENCE"

    return CriticVerification(
        revision_round=revision_round,
        outcome=outcome,  # type: ignore[arg-type]
        total_claims=eval_res["total_claims"],
        supported_claims=eval_res["supported_claims"],
        unsupported_claims_count=eval_res["unsupported_claims_count"],
        contradictory_claims_count=eval_res["contradictory_claims_count"],
        unverifiable_claims_count=eval_res["unverifiable_claims_count"],
        hallucination_rate_pct=eval_res["hallucination_rate_pct"],
        claims=claims,
        unsupported_claims=unsupported,
        feedback=feedback,
        reasoning_mode=reasoning_mode,
    )
