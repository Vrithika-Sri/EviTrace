"""LangGraph orchestrator for the multi-agent fraud investigation pipeline."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict
import pandas as pd
from langgraph.graph import END, StateGraph

from agents.critic_agent import run_critic_agent
from agents.graph_analysis_agent import run_graph_analysis_agent
from agents.llm_client import get_reasoning_mode
from agents.pattern_matching_agent import run_pattern_matching_agent
from agents.planner_agent import run_planner_agent
from agents.report_generation_agent import run_report_generation_agent
from agents.retriever_agent import run_retriever_agent
from config import (
    DEFAULT_ATO_DRAIN_THRESHOLD,
    DEFAULT_STRUCTURING_LOWER,
    DEFAULT_STRUCTURING_MIN_COUNT,
    DEFAULT_STRUCTURING_UPPER,
    MAX_CRITIC_REVISIONS,
)
from detection.dataset_manager import DatasetSchema
from investigation.evidence_manager import EvidenceManager
from investigation.schemas import (
    CaseResult,
    CriticVerification,
    EvidenceRecord,
    GraphAnalysisResult,
    InvestigationPlan,
    InvestigationReport,
    PatternMatchResult,
)


class GraphState(TypedDict, total=False):
    case_id: str
    tx_row: Dict[str, Any]
    fraud_probability: float
    shap_contributions: List[Dict[str, Any]]
    df_reference_unlabeled: pd.DataFrame
    schema: DatasetSchema
    evidence_manager: EvidenceManager
    retrieval_time_window: int
    critic_enabled: bool
    max_revisions: int
    use_llm: bool
    structuring_lower: float
    structuring_upper: float
    structuring_min_count: int
    ato_drain_threshold: float

    plan: InvestigationPlan
    retrieved_records: List[EvidenceRecord]
    retrieved_df: pd.DataFrame
    graph_result: GraphAnalysisResult
    pattern_results: List[PatternMatchResult]

    original_draft_report: Optional[InvestigationReport]
    current_report: InvestigationReport
    critic_history: List[CriticVerification]
    latest_critic: Optional[CriticVerification]
    revision_count: int


def _planner_node(state: GraphState) -> Dict[str, Any]:
    plan = run_planner_agent(
        case_id=state["case_id"],
        tx_row=state["tx_row"],
        fraud_probability=state["fraud_probability"],
        shap_contributions=state["shap_contributions"],
        schema=state["schema"],
        evidence_manager=state["evidence_manager"],
        retrieval_time_window=state.get("retrieval_time_window", 10),
        use_llm=state.get("use_llm", True),
    )
    return {"plan": plan}


def _retriever_node(state: GraphState) -> Dict[str, Any]:
    records, ret_df = run_retriever_agent(
        plan=state["plan"],
        tx_row=state["tx_row"],
        df_reference_unlabeled=state["df_reference_unlabeled"],
        schema=state["schema"],
        evidence_manager=state["evidence_manager"],
    )
    return {"retrieved_records": records, "retrieved_df": ret_df}


def _graph_node(state: GraphState) -> Dict[str, Any]:
    graph_res = run_graph_analysis_agent(
        plan=state["plan"],
        tx_row=state["tx_row"],
        retrieved_df=state["retrieved_df"],
        df_reference_unlabeled=state["df_reference_unlabeled"],
        schema=state["schema"],
        evidence_manager=state["evidence_manager"],
    )
    return {"graph_result": graph_res}


def _pattern_node(state: GraphState) -> Dict[str, Any]:
    patterns = run_pattern_matching_agent(
        plan=state["plan"],
        tx_row=state["tx_row"],
        retrieved_records=state["retrieved_records"],
        retrieved_df=state["retrieved_df"],
        graph_result=state["graph_result"],
        schema=state["schema"],
        evidence_manager=state["evidence_manager"],
        structuring_lower=state.get("structuring_lower", DEFAULT_STRUCTURING_LOWER),
        structuring_upper=state.get("structuring_upper", DEFAULT_STRUCTURING_UPPER),
        structuring_min_count=state.get("structuring_min_count", DEFAULT_STRUCTURING_MIN_COUNT),
        ato_drain_threshold=state.get("ato_drain_threshold", DEFAULT_ATO_DRAIN_THRESHOLD),
    )
    return {"pattern_results": patterns}


def _report_node(state: GraphState) -> Dict[str, Any]:
    is_revision = state.get("original_draft_report") is not None
    report = run_report_generation_agent(
        case_id=state["case_id"],
        tx_row=state["tx_row"],
        fraud_probability=state["fraud_probability"],
        shap_contributions=state["shap_contributions"],
        plan=state["plan"],
        evidence_manager=state["evidence_manager"],
        retrieved_records=state["retrieved_records"],
        graph_result=state["graph_result"],
        pattern_results=state["pattern_results"],
        schema=state["schema"],
        critic_feedback=state.get("latest_critic"),
        critic_enabled=state.get("critic_enabled", True),
        is_revision=is_revision,
        use_llm=state.get("use_llm", True),
    )
    orig = state.get("original_draft_report") or report
    return {"original_draft_report": orig, "current_report": report}


def _critic_node(state: GraphState) -> Dict[str, Any]:
    rev_round = state.get("revision_count", 0)
    verification = run_critic_agent(
        report=state["current_report"],
        evidence_manager=state["evidence_manager"],
        graph_result=state["graph_result"],
        pattern_results=state["pattern_results"],
        revision_round=rev_round,
        max_revisions=state.get("max_revisions", MAX_CRITIC_REVISIONS),
        use_llm=state.get("use_llm", True),
    )
    history = list(state.get("critic_history", []))
    history.append(verification)

    # Attach latest critic findings onto current report snapshot
    updated_report = state["current_report"].model_copy(deep=True)
    updated_report.critic_findings = verification
    for sec in updated_report.sections:
        if sec.section_key == "critic_findings":
            sec.content = (
                f"Critic outcome: {verification.outcome} (round {verification.revision_round}, "
                f"supported={verification.supported_claims}/{verification.total_claims}, "
                f"HR={verification.hallucination_rate_pct:.2f}%)."
            )

    if verification.outcome == "LOW_CONFIDENCE":
        updated_report.confidence_level = "LOW"
        for sec in updated_report.sections:
            if sec.section_key == "confidence_level":
                sec.content = "Confidence Level: LOW"
        lim_msg = (
            f"Maximum revision limit ({state.get('max_revisions', MAX_CRITIC_REVISIONS)}) reached "
            f"with {verification.unsupported_claims_count} unsupported claim(s) remaining."
        )
        if lim_msg not in updated_report.limitations:
            updated_report.limitations.append(lim_msg)

    next_rev = rev_round + 1 if verification.outcome == "REQUEST_REVISION" else rev_round
    return {
        "critic_history": history,
        "latest_critic": verification,
        "current_report": updated_report,
        "revision_count": next_rev,
    }


def _route_after_report(state: GraphState) -> str:
    if state.get("critic_enabled", True):
        return "critic"
    return END


def _route_after_critic(state: GraphState) -> str:
    latest = state.get("latest_critic")
    if latest and latest.outcome == "REQUEST_REVISION":
        return "report"
    return END


def build_investigation_graph():
    """Compile the LangGraph StateGraph for multi-agent fraud investigation."""
    workflow = StateGraph(GraphState)
    workflow.add_node("planner", _planner_node)
    workflow.add_node("retriever", _retriever_node)
    workflow.add_node("graph_analysis", _graph_node)
    workflow.add_node("pattern_matching", _pattern_node)
    workflow.add_node("report_generation", _report_node)
    workflow.add_node("critic", _critic_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "retriever")
    workflow.add_edge("retriever", "graph_analysis")
    workflow.add_edge("graph_analysis", "pattern_matching")
    workflow.add_edge("pattern_matching", "report_generation")

    workflow.add_conditional_edges(
        "report_generation",
        _route_after_report,
        {"critic": "critic", END: END},
    )
    workflow.add_conditional_edges(
        "critic",
        _route_after_critic,
        {"report": "report_generation", END: END},
    )
    return workflow.compile()


_COMPILED_GRAPH = build_investigation_graph()


def investigate_transaction(
    case_id: str,
    tx_row: Dict[str, Any],
    fraud_probability: float,
    shap_contributions: List[Dict[str, Any]],
    df_reference_unlabeled: pd.DataFrame,
    schema: DatasetSchema,
    critic_enabled: bool = True,
    max_revisions: int = MAX_CRITIC_REVISIONS,
    retrieval_time_window: int = 10,
    use_llm: bool = True,
    structuring_lower: float = DEFAULT_STRUCTURING_LOWER,
    structuring_upper: float = DEFAULT_STRUCTURING_UPPER,
    structuring_min_count: int = DEFAULT_STRUCTURING_MIN_COUNT,
    ato_drain_threshold: float = DEFAULT_ATO_DRAIN_THRESHOLD,
) -> CaseResult:
    """Execute the full multi-agent investigation on a single flagged transaction."""
    # Ensure target column is stripped from df_reference_unlabeled and tx_row
    clean_tx_row = {
        k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
        for k, v in tx_row.items()
        if k != schema.target_col and k not in schema.leaky_cols
    }
    clean_ref = df_reference_unlabeled
    if schema.target_col in clean_ref.columns:
        clean_ref = clean_ref.drop(columns=[schema.target_col])

    ev_manager = EvidenceManager(case_id=case_id)
    init_state: GraphState = {
        "case_id": case_id,
        "tx_row": clean_tx_row,
        "fraud_probability": float(fraud_probability),
        "shap_contributions": shap_contributions,
        "df_reference_unlabeled": clean_ref,
        "schema": schema,
        "evidence_manager": ev_manager,
        "retrieval_time_window": retrieval_time_window,
        "critic_enabled": critic_enabled,
        "max_revisions": max_revisions,
        "use_llm": use_llm,
        "structuring_lower": float(structuring_lower),
        "structuring_upper": float(structuring_upper),
        "structuring_min_count": int(structuring_min_count),
        "ato_drain_threshold": float(ato_drain_threshold),
        "critic_history": [],
        "revision_count": 0,
    }

    final_state = _COMPILED_GRAPH.invoke(init_state)
    critic_history: List[CriticVerification] = final_state.get("critic_history", [])
    requires_rev = any(c.outcome == "REQUEST_REVISION" for c in critic_history)

    return CaseResult(
        case_id=case_id,
        tx_id=final_state["plan"].tx_id,
        fraud_probability=float(fraud_probability),
        critic_enabled=critic_enabled,
        reasoning_mode=get_reasoning_mode(use_llm=use_llm),
        plan=final_state["plan"],
        evidence_records=ev_manager.all_records(),
        graph_result=final_state["graph_result"],
        pattern_results=final_state["pattern_results"],
        original_draft_report=final_state.get("original_draft_report"),
        final_report=final_state["current_report"],
        critic_history=critic_history,
        revision_count=int(final_state.get("revision_count", 0)),
        requires_revision=requires_rev,
    )
