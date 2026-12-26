"""Page 6: Experiment 6 — Complete End-to-End Case Study & JSON/PDF Export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.state_helpers import build_plotly_transaction_graph, render_provenance_banner
from evaluation.iqs_calculator import compute_iqs_score
from evaluation.investigation_metrics import evaluate_case_metrics
from investigation.report_generator import export_case_to_json_str, export_case_to_pdf_bytes


def render_case_study_page() -> None:
    st.header("6. End-to-End Case Study (Experiment 6)")
    render_provenance_banner()

    cases = st.session_state.get("investigated_cases", [])
    if not cases:
        st.warning("Please run multi-agent investigations on Page 3 first.")
        return

    options = [f"{c.case_id} | TX: {c.tx_id} | P(fraud)={c.fraud_probability:.4f}" for c in cases]
    idx = st.selectbox("Select Flagged Transaction Case", range(len(cases)), format_func=lambda i: options[i])
    case = cases[idx]

    metrics = evaluate_case_metrics(case)
    iqs = compute_iqs_score(
        ec=metrics["ec"],
        lc=metrics["lc"],
        hr_norm=metrics["hr_norm"],
        rc=metrics["rc"],
        weights=st.session_state["iqs_weights"],
    )
    metrics["iqs"] = iqs

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Transaction ID", case.tx_id)
    m2.metric("Fraud Probability", f"{case.fraud_probability:.4f}")
    m3.metric("IQS", f"{iqs:.4f}")
    m4.metric("EC / LC", f"{metrics['ec']:.2f} / {metrics['lc']:.2f}")
    m5.metric("HR (%)", f"{metrics['hr_pct']:.2f}%")
    m6.metric("Revisions", f"{case.revision_count}")

    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        json_str = export_case_to_json_str(case, iqs_metrics=metrics)
        st.download_button(
            "Export Full Case Study (JSON)",
            data=json_str,
            file_name=f"{case.case_id}_{case.tx_id}_case_study.json",
            mime="application/json",
        )
    with col_exp2:
        pdf_bytes = export_case_to_pdf_bytes(case, iqs_metrics=metrics)
        st.download_button(
            "Export Investigation Report (PDF)",
            data=pdf_bytes,
            file_name=f"{case.case_id}_{case.tx_id}_report.pdf",
            mime="application/pdf",
        )

    st.subheader("1–3. Transaction Details & SHAP Explanation")
    c_tx, c_shap = st.columns(2)
    with c_tx:
        st.json(case.final_report.flagged_transaction_details)
    with c_shap:
        st.dataframe(pd.DataFrame(case.final_report.shap_explanation), use_container_width=True)

    st.subheader("4–6. Planner Output, Retriever Output & Evidence Registry")
    st.json(case.plan.model_dump())
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Evidence ID": e.evidence_id,
                    "TX ID": e.tx_id,
                    "Source Agent": e.source_agent,
                    "Category": e.category,
                    "Timestamp": e.timestamp,
                    "Summary": e.summary,
                }
                for e in case.evidence_records
            ]
        ),
        use_container_width=True,
    )

    st.subheader("7–8. Graph Visualization & Pattern Matching")
    st.plotly_chart(build_plotly_transaction_graph(case.graph_result), use_container_width=True)
    st.dataframe(pd.DataFrame([p.model_dump() for p in case.pattern_results]), use_container_width=True)

    st.subheader("9–11. Critic Agent Verification & Revision History")
    for ch in case.critic_history:
        with st.expander(
            f"Revision Round {ch.revision_round} — Outcome: {ch.outcome} | HR: {ch.hallucination_rate_pct:.2f}%",
            expanded=True,
        ):
            st.dataframe(pd.DataFrame([c.model_dump() for c in ch.claims]), use_container_width=True)

    st.subheader("12. Final 13-Section Investigation Report")
    for sec in case.final_report.sections:
        st.markdown(f"**{sec.section_title}**")
        st.write(sec.content)
