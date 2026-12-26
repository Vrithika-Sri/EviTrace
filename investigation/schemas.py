"""Structured Pydantic models for the multi-agent fraud investigation pipeline."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class InvestigationPlan(BaseModel):
    case_id: str
    tx_id: str
    requires_retrieval: bool = True
    requires_graph_analysis: bool = True
    graph_unavailable_reason: Optional[str] = None
    typologies_to_examine: List[str] = Field(default_factory=list)
    retrieval_time_window: int = 10
    investigation_tasks: List[str] = Field(default_factory=list)
    reasoning_mode: str = "deterministic_rule_based"


class EvidenceRecord(BaseModel):
    evidence_id: str
    tx_id: str
    source_agent: Literal[
        "FlaggedTransaction",
        "SHAPExplainer",
        "RetrieverAgent",
        "GraphAnalysisAgent",
        "PatternMatchingAgent",
    ]
    category: Literal["transactional", "relational", "behavioural"]
    timestamp: Optional[str] = None
    summary: str
    details: Dict[str, Any] = Field(default_factory=dict)


class GraphAnalysisResult(BaseModel):
    graph_available: bool
    graph_limited: bool
    limitation_reason: Optional[str] = None
    node_count: int = 0
    edge_count: int = 0
    connected_accounts: List[str] = Field(default_factory=list)
    origin_account: Optional[str] = None
    dest_account: Optional[str] = None
    origin_in_degree: Optional[int] = None
    origin_out_degree: Optional[int] = None
    dest_in_degree: Optional[int] = None
    dest_out_degree: Optional[int] = None
    money_flow_paths: List[List[str]] = Field(default_factory=list)
    multi_hop_paths_count: int = 0
    circular_patterns: List[List[str]] = Field(default_factory=list)
    rapid_pass_through_detected: bool = False
    rapid_pass_through_details: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    edges_sample: List[Dict[str, Any]] = Field(default_factory=list)


class PatternMatchResult(BaseModel):
    typology_name: str
    match_status: Literal["MATCHED", "NOT_MATCHED", "UNAVAILABLE"]
    matching_indicators: List[str] = Field(default_factory=list)
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    explanation: str


class AtomicClaim(BaseModel):
    claim_id: str
    section: str
    claim_text: str
    cited_evidence_ids: List[str] = Field(default_factory=list)
    verification_status: Literal[
        "supported",
        "unsupported",
        "contradictory",
        "unverifiable",
    ] = "unverifiable"
    failure_reason: Optional[str] = None
    missing_evidence_ids: List[str] = Field(default_factory=list)
    existing_but_unsupported_ids: List[str] = Field(default_factory=list)
    hallucinated_values: List[str] = Field(default_factory=list)


class CriticVerification(BaseModel):
    revision_round: int
    outcome: Literal["APPROVED", "REQUEST_REVISION", "LOW_CONFIDENCE"]
    total_claims: int
    supported_claims: int
    unsupported_claims_count: int
    contradictory_claims_count: int
    unverifiable_claims_count: int
    hallucination_rate_pct: float
    claims: List[AtomicClaim] = Field(default_factory=list)
    unsupported_claims: List[AtomicClaim] = Field(default_factory=list)
    feedback: List[str] = Field(default_factory=list)
    reasoning_mode: str = "deterministic_rule_based"


class ReportSection(BaseModel):
    section_key: str
    section_title: str
    content: str
    cited_evidence_ids: List[str] = Field(default_factory=list)


class InvestigationReport(BaseModel):
    case_id: str
    tx_id: str
    fraud_probability: float
    flagged_transaction_details: Dict[str, Any] = Field(default_factory=dict)
    shap_explanation: List[Dict[str, Any]] = Field(default_factory=list)
    investigation_plan: Optional[InvestigationPlan] = None
    retrieved_transactional_evidence: List[EvidenceRecord] = Field(default_factory=list)
    graph_analysis_results: Optional[GraphAnalysisResult] = None
    identified_fraud_typologies: List[PatternMatchResult] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    critic_findings: Optional[CriticVerification] = None
    final_investigation_summary: str = ""
    confidence_level: Literal["HIGH", "MEDIUM", "LOW"] = "MEDIUM"
    manual_review_recommendation: str = ""
    sections: List[ReportSection] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    reasoning_mode: str = "deterministic_rule_based"
    critic_enabled: bool = True
    generation_timestamp: str = ""


class CaseResult(BaseModel):
    case_id: str
    tx_id: str
    fraud_probability: float
    critic_enabled: bool
    reasoning_mode: str
    plan: InvestigationPlan
    evidence_records: List[EvidenceRecord] = Field(default_factory=list)
    graph_result: GraphAnalysisResult
    pattern_results: List[PatternMatchResult] = Field(default_factory=list)
    original_draft_report: Optional[InvestigationReport] = None
    final_report: InvestigationReport
    critic_history: List[CriticVerification] = Field(default_factory=list)
    revision_count: int = 0
    requires_revision: bool = False
    error: Optional[str] = None
