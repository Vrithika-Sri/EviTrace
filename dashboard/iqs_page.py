"""Page 5: Experiment 5 — Investigation Quality Score (IQS) & Human Evaluation."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.state_helpers import render_provenance_banner
from evaluation.human_evaluation import (
    compute_human_agreement,
    load_human_evaluations,
    save_human_evaluation,
)
from evaluation.iqs_calculator import evaluate_iqs_batch, validate_iqs_weights


def render_iqs_page() -> None:
    st.header("5. Investigation Quality Score (IQS) Evaluation (Experiment 5)")
    render_provenance_banner()

    cases = st.session_state.get("investigated_cases", [])
    if not cases:
        st.warning("Please run multi-agent investigations on Page 3 (or Ablation on Page 4) first.")
        return

    st.subheader("IQS Formula & Configurable Weights")
    st.latex(r"IQS = w_1 \cdot EC + w_2 \cdot LC + w_3 \cdot (1 - HR) + w_4 \cdot RC")

    w_cur = st.session_state["iqs_weights"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        w1 = st.number_input("w1 (Evidence Coverage)", min_value=0.0, max_value=1.0, value=float(w_cur["w1_ec"]), step=0.05)
    with c2:
        w2 = st.number_input("w2 (Logical Consistency)", min_value=0.0, max_value=1.0, value=float(w_cur["w2_lc"]), step=0.05)
    with c3:
        w3 = st.number_input("w3 (1 - Hallucination Rate)", min_value=0.0, max_value=1.0, value=float(w_cur["w3_hr"]), step=0.05)
    with c4:
        w4 = st.number_input("w4 (Report Completeness)", min_value=0.0, max_value=1.0, value=float(w_cur["w4_rc"]), step=0.05)

    new_w = {"w1_ec": w1, "w2_lc": w2, "w3_hr": w3, "w4_rc": w4}
    try:
        validated_w = validate_iqs_weights(new_w)
        st.session_state["iqs_weights"] = validated_w
    except ValueError as exc:
        st.error(str(exc))
        return

    iqs_res = evaluate_iqs_batch(cases, weights=validated_w)
    st.session_state["iqs_eval_result"] = iqs_res
    summary = iqs_res["summary"]
    df_cases = iqs_res["case_metrics_df"]

    st.subheader("Table VIII: Automated IQS Summary (Mean Across Evaluated Cases)")
    summary_table = pd.DataFrame(
        [
            {
                "Evaluated Cases": summary["n_cases"],
                "Mean EC": summary["avg_ec"],
                "Mean LC": summary["avg_lc"],
                "Mean (1 - HR)": summary["avg_one_minus_hr"],
                "Mean RC": summary["avg_rc"],
                "Mean Overall IQS": summary["avg_iqs"],
                "Std IQS": summary["std_iqs"],
            }
        ]
    )
    st.dataframe(summary_table, use_container_width=True, hide_index=True)

    col_hist, col_comp = st.columns(2)
    with col_hist:
        fig_hist = px.histogram(df_cases, x="IQS", nbins=15, title="IQS Score Distribution Across Cases")
        fig_hist.update_xaxes(range=[0, 1.05])
        st.plotly_chart(fig_hist, use_container_width=True)
    with col_comp:
        comp_means = pd.DataFrame(
            {
                "Component": ["EC", "LC", "1 - HR", "RC", "Overall IQS"],
                "Score": [
                    summary["avg_ec"],
                    summary["avg_lc"],
                    summary["avg_one_minus_hr"],
                    summary["avg_rc"],
                    summary["avg_iqs"],
                ],
            }
        )
        fig_comp = px.bar(comp_means, x="Component", y="Score", text_auto=".3f", title="Average Component Scores")
        fig_comp.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig_comp, use_container_width=True)

    st.subheader("Per-Case Automated IQS Breakdown")
    st.dataframe(df_cases, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Optional Human Evaluation & Reviewer Calibration")
    st.caption(
        "Human evaluation scores are stored separately from automated IQS. "
        "Note: High IQS reflects report quality, NOT whether the underlying transaction is definitively fraudulent."
    )

    case_choices = [f"{c.case_id} ({c.tx_id})" for c in cases]
    sel_i = st.selectbox("Select Case for Human Review", range(len(cases)), format_func=lambda i: case_choices[i])
    sel_case = cases[sel_i]
    auto_row = df_cases[df_cases["Case ID"] == sel_case.case_id].iloc[0]

    with st.expander("Preview Final Investigation Report for Selected Case"):
        for sec in sel_case.final_report.sections:
            st.markdown(f"**{sec.section_title}**")
            st.write(sec.content)

    with st.form("human_eval_form"):
        r1, r2, r3, r4, r5 = st.columns(5)
        with r1:
            rev_id = st.text_input("Reviewer ID", value="reviewer_1")
        with r2:
            h_ec = st.slider("Evidence Relevance (0-1)", 0.0, 1.0, float(auto_row["EC"]), 0.05)
        with r3:
            h_lc = st.slider("Logical Consistency (0-1)", 0.0, 1.0, float(auto_row["LC"]), 0.05)
        with r4:
            h_fs = st.slider("Factual Support (0-1)", 0.0, 1.0, float(auto_row["1 - HR"]), 0.05)
        with r5:
            h_rc = st.slider("Report Completeness (0-1)", 0.0, 1.0, float(auto_row["RC"]), 0.05)
        notes = st.text_input("Reviewer Notes (optional)", value="")
        submitted = st.form_submit_button("Save Human Evaluation")
        if submitted:
            save_human_evaluation(
                case_id=sel_case.case_id,
                tx_id=sel_case.tx_id,
                reviewer_id=rev_id,
                evidence_relevance=h_ec,
                logical_consistency=h_lc,
                factual_support=h_fs,
                report_completeness=h_rc,
                automated_iqs=float(auto_row["IQS"]),
                notes=notes,
                weights=validated_w,
            )
            st.success(f"Saved human review for {sel_case.case_id}.")

    human_records = load_human_evaluations()
    if human_records:
        st.markdown("**Recorded Human Evaluations (Stored Separately)**")
        st.dataframe(pd.DataFrame(human_records), use_container_width=True)
        agree = compute_human_agreement(human_records)
        st.json(agree)
