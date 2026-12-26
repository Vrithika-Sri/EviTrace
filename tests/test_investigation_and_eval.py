"""Automated tests for Multi-Agent Investigation, Evidence IDs, Critic, HR, IQS, Ablation, and Exports."""

from __future__ import annotations

import json
import pytest
import pandas as pd

from agents.critic_agent import run_critic_agent
from detection.dataset_manager import detect_schema, ensure_transaction_id, generate_synthetic_demo_dataset
from detection.evaluation import select_flagged_transactions
from detection.preprocessing import preprocess_dataset
from detection.shap_explainer import explain_single_transaction
from detection.train_models import train_detection_models
from evaluation.ablation import aggregate_ablation_results, run_critic_ablation_study
from evaluation.hallucination_evaluator import evaluate_report_claims
from evaluation.iqs_calculator import compute_iqs_score, validate_iqs_weights
from investigation.evidence_manager import EvidenceManager
from investigation.orchestrator import investigate_transaction
from investigation.report_generator import export_case_to_json_str, export_case_to_pdf_bytes
from investigation.schemas import InvestigationReport, ReportSection


def test_iqs_formula_and_weight_validation():
    w = {"w1_ec": 0.25, "w2_lc": 0.25, "w3_hr": 0.30, "w4_rc": 0.20}
    score = compute_iqs_score(ec=0.8, lc=0.9, hr_norm=0.1, rc=1.0, weights=w)
    # 0.25*0.8 + 0.25*0.9 + 0.30*0.9 + 0.20*1.0 = 0.2 + 0.225 + 0.27 + 0.2 = 0.895
    assert abs(score - 0.895) < 1e-4

    with pytest.raises(ValueError):
        validate_iqs_weights({"w1_ec": 0.5, "w2_lc": 0.5, "w3_hr": 0.5, "w4_rc": 0.0})


def test_evidence_id_uniqueness_and_claim_verification():
    em = EvidenceManager(case_id="CASE-TEST")
    ev1 = em.add_evidence(
        tx_id="TX_1",
        source_agent="FlaggedTransaction",
        category="transactional",
        summary="Flagged transaction TX_1 scored fraud_probability=0.9120, amount=9500.0, origin=C1001, destination=C1002",
        details={"amount": 9500.0, "fraud_probability": 0.912},
    )
    ev2 = em.add_evidence(
        tx_id="TX_1",
        source_agent="GraphAnalysisAgent",
        category="relational",
        summary="Transaction graph constructed with 3 accounts and 2 directed edges. multi_hop_paths=1, circular_patterns=0.",
        details={"node_count": 3, "edge_count": 2, "multi_hop_paths": 1, "circular_patterns": []},
    )
    assert ev1.evidence_id == "EV-001"
    assert ev2.evidence_id == "EV-002"

    # Build synthetic report testing:
    # 1) supported claim
    # 2) missing Evidence ID (EV-999)
    # 3) existing Evidence ID (EV-001) with hallucinated value (999999.0)
    # 4) uncited empirical claim
    report = InvestigationReport(
        case_id="CASE-TEST",
        tx_id="TX_1",
        fraud_probability=0.912,
        sections=[
            ReportSection(
                section_key="flagged_transaction_details",
                section_title="2. Flagged Transaction Details",
                content=(
                    "Transaction TX_1 has amount=9500.0 and fraud_probability=0.9120. [EV-001]\n"
                    "Transaction TX_1 also had secret fee 999999.0. [EV-001]\n"
                    "Ghost claim cites nonexistent evidence. [EV-999]\n"
                    "Account C1001 transferred 50000 across 12 accounts without citation."
                ),
            )
        ],
    )

    ev_res = evaluate_report_claims(report, em)
    assert ev_res["total_claims"] == 4
    assert ev_res["supported_claims"] == 1
    assert ev_res["missing_evidence_id_claims"] == 1
    assert ev_res["existing_but_unsupported_claims"] == 1
    assert ev_res["uncited_factual_claims"] == 1
    assert abs(ev_res["hallucination_rate_pct"] - 75.0) < 1e-3

    critic = run_critic_agent(report, em, graph_result=None, pattern_results=[], revision_round=0, max_revisions=2, use_llm=False)
    assert critic.outcome == "REQUEST_REVISION"
    assert len(critic.unsupported_claims) == 3

    critic_maxed = run_critic_agent(report, em, graph_result=None, pattern_results=[], revision_round=2, max_revisions=2, use_llm=False)
    assert critic_maxed.outcome == "LOW_CONFIDENCE"


def test_missing_account_columns_graceful_limitation():
    # Dataset without origin/destination account columns
    df = pd.DataFrame(
        {
            "tx_id": [f"T{i}" for i in range(40)],
            "amount": [100.0 + i * 50 for i in range(40)],
            "isFraud": [0] * 32 + [1] * 8,
        }
    )
    schema = detect_schema(df)
    df, schema = ensure_transaction_id(df, schema)
    tx_row = {"tx_id": "T39", "amount": 2050.0}
    res = investigate_transaction(
        case_id="CASE-LIM",
        tx_row=tx_row,
        fraud_probability=0.88,
        shap_contributions=[{"feature": "amount", "shap_value": 0.45, "direction": "increases_risk"}],
        df_reference_unlabeled=df.drop(columns=["isFraud"]),
        schema=schema,
        critic_enabled=True,
        use_llm=False,
    )
    assert res.graph_result.graph_available is False
    assert res.graph_result.graph_limited is True
    assert any(p.match_status == "UNAVAILABLE" for p in res.pattern_results)
    assert len(res.final_report.sections) == 13


def test_end_to_end_pipeline_ablation_and_exports():
    df, schema = generate_synthetic_demo_dataset(n_rows=700, seed=42)
    prep = preprocess_dataset(df, schema, test_size=0.25, random_seed=42)
    trained = train_detection_models(prep, random_seed=42, xgb_n_estimators=40, xgb_max_depth=4)
    flagged = select_flagged_transactions(prep.df_test_unlabeled, trained.xgb_probs, schema.tx_id_col, threshold=0.5)
    assert len(flagged) >= 5

    ab = run_critic_ablation_study(
        flagged_df=flagged,
        prepared=prep,
        trained=trained,
        schema=schema,
        sample_size=5,
        max_revisions=2,
        use_llm=False,
    )
    assert len(ab["cases_without_critic"]) == 5
    assert len(ab["cases_with_critic"]) == 5
    assert not ab["ablation_table"].empty
    assert not ab["hallucination_table"].empty

    # Verify Critic reduced or equalized HR (never silently fabricated)
    hr_no = ab["without_critic_eval"]["summary"]["avg_hr_pct"]
    hr_yes = ab["with_critic_eval"]["summary"]["avg_hr_pct"]
    assert hr_yes <= hr_no

    # Verify JSON and PDF exports on first case
    case0 = ab["cases_with_critic"][0]
    json_str = export_case_to_json_str(case0)
    parsed = json.loads(json_str)
    assert parsed["case_id"] == case0.case_id

    pdf_bytes = export_case_to_pdf_bytes(case0)
    assert pdf_bytes[:4] == b"%PDF"


def test_overflow_retrieved_evidence_and_rapid_passthrough_citations():
    from agents.pattern_matching_agent import run_pattern_matching_agent
    from agents.report_generation_agent import run_report_generation_agent
    from investigation.schemas import GraphAnalysisResult, InvestigationPlan

    df_dummy = pd.DataFrame(
        {
            "tx_id": ["TX1"],
            "amount": [5000.0],
            "nameOrig": ["C1042"],
            "nameDest": ["C1043"],
            "step": [10],
            "type": ["TRANSFER"],
            "isFraud": [0],
        }
    )
    schema = detect_schema(df_dummy)
    schema.tx_id_col = "tx_id"
    em = EvidenceManager("CASE-OVF")
    em.add_evidence(
        "TX1",
        "FlaggedTransaction",
        "transactional",
        "Flagged transaction TX1 scored fraud_probability=0.9500, amount=5000.0, origin=C1042, destination=C1043",
        {"amount": 5000.0, "fraud_probability": 0.95},
    )
    retrieved = []
    for i in range(15):
        retrieved.append(
            em.add_evidence(
                f"REL_{i}",
                "RetrieverAgent",
                "transactional",
                f"Related transaction REL_{i} (origin_account=C1042): C1042 -> C1043, amount=100.0",
                {"amount": 100.0},
            )
        )
    ev_gs = em.add_evidence(
        "TX1",
        "GraphAnalysisAgent",
        "relational",
        "Transaction graph constructed with 4 accounts and 3 directed edges. Origin C1042 (in_degree=1, out_degree=2); Destination C1043 (in_degree=1, out_degree=1); multi_hop_paths=1, circular_patterns=0.",
        {"node_count": 4, "edge_count": 3, "rapid_pass_through_detected": True},
    )
    ev_rp = em.add_evidence(
        "TX1",
        "GraphAnalysisAgent",
        "behavioural",
        "Rapid pass-through flow observed in graph: Account C1042 received 1119.80 and forwarded 24834.97 (2217.8% pass-through ratio). Account C1043 received 5000.00 and forwarded 4800.00 (96.0% pass-through ratio).",
        {
            "rapid_pass_through_details": [
                "Account C1042 received 1119.80 and forwarded 24834.97 (2217.8% pass-through ratio).",
                "Account C1043 received 5000.00 and forwarded 4800.00 (96.0% pass-through ratio).",
            ]
        },
    )
    gr = GraphAnalysisResult(
        graph_available=True,
        graph_limited=False,
        node_count=4,
        edge_count=3,
        origin_account="C1042",
        dest_account="C1043",
        origin_in_degree=1,
        origin_out_degree=2,
        dest_in_degree=1,
        dest_out_degree=1,
        multi_hop_paths_count=1,
        rapid_pass_through_detected=True,
        rapid_pass_through_details=[
            "Account C1042 received 1119.80 and forwarded 24834.97 (2217.8% pass-through ratio).",
            "Account C1043 received 5000.00 and forwarded 4800.00 (96.0% pass-through ratio).",
        ],
        evidence_ids=[ev_gs.evidence_id, ev_rp.evidence_id],
    )
    plan = InvestigationPlan(
        case_id="CASE-OVF",
        tx_id="TX1",
        typologies_to_examine=["Rapid Pass-through"],
        investigation_tasks=["Check"],
    )
    pm = run_pattern_matching_agent(
        plan,
        {"tx_id": "TX1", "amount": 5000.0, "nameOrig": "C1042", "nameDest": "C1043"},
        retrieved,
        pd.DataFrame(),
        gr,
        schema,
        em,
    )
    rep = run_report_generation_agent(
        "CASE-OVF",
        {"tx_id": "TX1", "amount": 5000.0, "nameOrig": "C1042", "nameDest": "C1043"},
        0.95,
        [],
        plan,
        em,
        retrieved,
        gr,
        pm,
        schema,
        is_revision=True,
        use_llm=False,
    )
    ev_res = evaluate_report_claims(rep, em, gr, pm)
    ovf_claims = [c for c in ev_res["claims"] if c.section == "retrieved_transactional_evidence"]
    assert all(c.verification_status == "supported" for c in ovf_claims)
    graph_claims = [c for c in ev_res["claims"] if c.section == "graph_analysis_results"]
    assert all(c.verification_status == "supported" for c in graph_claims)
    rapid_pat_claims = [
        c
        for c in ev_res["claims"]
        if c.section == "identified_fraud_typologies" and "Rapid Pass-through" in c.claim_text
    ]
    assert len(rapid_pat_claims) == 1
    assert rapid_pat_claims[0].verification_status == "supported"
    assert "70%" not in rapid_pat_claims[0].claim_text


def test_negated_vs_positive_circular_contradiction_check():
    from investigation.schemas import GraphAnalysisResult, PatternMatchResult

    em = EvidenceManager("CASE-NEG")
    ev1 = em.add_evidence(
        "TX1",
        "GraphAnalysisAgent",
        "relational",
        "Transaction graph constructed with 4 accounts and 3 directed edges; multi_hop_paths=0, circular_patterns=0.",
        {"node_count": 4, "edge_count": 3, "multi_hop_paths_count": 0, "circular_patterns": []},
    )
    gr = GraphAnalysisResult(
        graph_available=True,
        graph_limited=False,
        node_count=4,
        edge_count=3,
        multi_hop_paths_count=0,
        circular_patterns=[],
    )
    pm_list = [
        PatternMatchResult(
            typology_name="Mule Account Layering",
            match_status="NOT_MATCHED",
            supporting_evidence_ids=[ev1.evidence_id],
            explanation="No multi-hop paths, circular flows, or intermediary fan-in/out layering observed.",
        )
    ]
    report_neg = InvestigationReport(
        case_id="CASE-NEG",
        tx_id="TX1",
        fraud_probability=0.8,
        sections=[
            ReportSection(
                section_key="identified_fraud_typologies",
                section_title="8. Identified Fraud Typologies",
                content=(
                    f"Mule Account Layering (status: NOT_MATCHED): No multi-hop paths, circular flows, "
                    f"or intermediary fan-in/out layering observed. [{ev1.evidence_id}]"
                ),
            )
        ],
    )
    res_neg = evaluate_report_claims(report_neg, em, gr, pm_list)
    assert res_neg["contradictory_claims_count"] == 0
    assert res_neg["supported_claims"] == 1

    report_pos = InvestigationReport(
        case_id="CASE-NEG",
        tx_id="TX1",
        fraud_probability=0.8,
        sections=[
            ReportSection(
                section_key="graph_analysis_results",
                section_title="7. Graph Analysis Results",
                content=f"Circular flows were observed in the graph. [{ev1.evidence_id}]",
            )
        ],
    )
    res_pos = evaluate_report_claims(report_pos, em, gr, pm_list)
    assert res_pos["contradictory_claims_count"] == 1
