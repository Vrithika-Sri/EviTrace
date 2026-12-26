"""Page 7: Research Paper Tables (Tables IV–VIII) & Full Reproducible Exports."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import pandas as pd
import streamlit as st

from config import OUTPUT_RESULTS_DIR
from dashboard.state_helpers import render_provenance_banner
from evaluation.human_evaluation import load_human_evaluations
from investigation.case_manager import summarize_investigation_batch


def render_results_page() -> None:
    st.header("7. Research Results & Paper Tables Export")
    render_provenance_banner()

    schema = st.session_state.get("schema")
    prepared = st.session_state.get("prepared")
    comp_df = st.session_state.get("comparison_df")
    cases = st.session_state.get("investigated_cases", [])
    iqs_res = st.session_state.get("iqs_eval_result")
    ab = st.session_state.get("ablation_result")

    if schema is None or prepared is None:
        st.warning("No dataset or experiments have been executed yet.")
        return

    st.info(
        f"**Provenance Metadata** — Data Source: `{schema.dataset_source}` (`{st.session_state.get('dataset_name')}`) | "
        f"Split Strategy: `{prepared.split_strategy}` | Seed: `{prepared.random_seed}` | "
        f"Fraud Threshold: `{st.session_state['fraud_threshold']}`"
    )

    # ------------------------------------------------------------------
    # Table IV
    # ------------------------------------------------------------------
    st.subheader("Table IV: Fraud Detection Model Comparison")
    if comp_df is not None:
        table_iv = comp_df[["Model", "Precision", "Recall", "F1-score", "ROC-AUC"]]
        st.dataframe(table_iv, use_container_width=True, hide_index=True)
    else:
        table_iv = pd.DataFrame()
        st.warning("N/A — Run Page 2 (Fraud Detection) to generate Table IV.")

    # ------------------------------------------------------------------
    # Table V
    # ------------------------------------------------------------------
    st.subheader("Table V: Multi-Agent Investigation Results")
    if cases:
        t5_dict = summarize_investigation_batch(cases)
        table_v = pd.DataFrame([t5_dict])
        st.dataframe(table_v, use_container_width=True, hide_index=True)
    else:
        t5_dict = {}
        table_v = pd.DataFrame()
        st.warning("N/A — Run Page 3 (Multi-Agent Investigation) to generate Table V.")

    # ------------------------------------------------------------------
    # Table VI & Table VII
    # ------------------------------------------------------------------
    st.subheader("Table VI: Critic Agent Ablation Study")
    if ab and "ablation_table" in ab:
        table_vi = ab["ablation_table"]
        st.dataframe(table_vi, use_container_width=True, hide_index=True)
    else:
        table_vi = pd.DataFrame()
        st.warning("N/A — Run Page 4 (Critic Agent Ablation) to generate Table VI.")

    st.subheader("Table VII: Hallucination Rate Comparison")
    if ab and "hallucination_table" in ab:
        table_vii = ab["hallucination_table"]
        st.dataframe(table_vii, use_container_width=True, hide_index=True)
    else:
        table_vii = pd.DataFrame()
        st.warning("N/A — Run Page 4 (Critic Agent Ablation) to generate Table VII.")

    # ------------------------------------------------------------------
    # Table VIII
    # ------------------------------------------------------------------
    st.subheader("Table VIII: IQS Evaluation")
    if iqs_res and iqs_res.get("summary"):
        s = iqs_res["summary"]
        table_viii = pd.DataFrame(
            [
                {
                    "Evaluated Cases": s["n_cases"],
                    "Evidence Coverage (EC)": s["avg_ec"],
                    "Logical Consistency (LC)": s["avg_lc"],
                    "1 - Hallucination Rate (1 - HR)": s["avg_one_minus_hr"],
                    "Report Completeness (RC)": s["avg_rc"],
                    "Overall IQS": s["avg_iqs"],
                    "Weights": json.dumps(iqs_res["weights"]),
                }
            ]
        )
        st.dataframe(table_viii, use_container_width=True, hide_index=True)
    else:
        table_viii = pd.DataFrame()
        st.warning("N/A — Run Page 3 or Page 5 to generate Table VIII.")

    # ------------------------------------------------------------------
    # Reproducible Full Export (JSON + CSV bundle)
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Export All Research Results (Reproducible Bundle)")

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    full_payload = {
        "export_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "dataset_name": st.session_state.get("dataset_name"),
            "dataset_source": schema.dataset_source,
            "dataset_type": schema.dataset_type,
            "original_row_count": prepared.original_row_count,
            "sampled_row_count": prepared.sampled_row_count,
            "sampling_strategy": prepared.sampling_strategy,
            "time_range": prepared.time_range,
            "split_strategy": prepared.split_strategy,
            "random_seed": prepared.random_seed,
            "fraud_threshold": st.session_state["fraud_threshold"],
            "iqs_weights": st.session_state["iqs_weights"],
            "max_critic_revisions": st.session_state["max_revisions"],
            "retrieval_time_window": st.session_state["retrieval_window"],
            "structuring_thresholds": {
                "lower": st.session_state.get("structuring_lower"),
                "upper": st.session_state.get("structuring_upper"),
                "min_count": st.session_state.get("structuring_min_count"),
            },
            "reasoning_mode": cases[0].reasoning_mode if cases else "N/A",
        },
        "table_iv_detection": table_iv.to_dict(orient="records") if not table_iv.empty else [],
        "table_v_investigation": t5_dict,
        "table_vi_ablation": table_vi.to_dict(orient="records") if not table_vi.empty else [],
        "table_vii_hallucination": table_vii.to_dict(orient="records") if not table_vii.empty else [],
        "table_viii_iqs": table_viii.to_dict(orient="records") if not table_viii.empty else [],
        "case_level_iqs": (
            iqs_res["case_metrics_df"].to_dict(orient="records")
            if iqs_res and not iqs_res["case_metrics_df"].empty
            else []
        ),
        "claim_level_evaluations": (
            iqs_res["claims_df"].to_dict(orient="records")
            if iqs_res and not iqs_res["claims_df"].empty
            else []
        ),
        "ablation_claims_without_critic": (
            ab["without_critic_eval"]["claims_df"].to_dict(orient="records")
            if ab and not ab["without_critic_eval"]["claims_df"].empty
            else []
        ),
        "ablation_claims_with_critic": (
            ab["with_critic_eval"]["claims_df"].to_dict(orient="records")
            if ab and not ab["with_critic_eval"]["claims_df"].empty
            else []
        ),
        "human_evaluations": load_human_evaluations(),
    }

    full_json_str = json.dumps(full_payload, indent=2, default=str)

    # Combined CSV summary of all tables
    csv_sections = []
    for label, df_tbl in [
        ("Table IV: Detection", table_iv),
        ("Table V: Multi-Agent Investigation", table_v),
        ("Table VI: Critic Ablation", table_vi),
        ("Table VII: Hallucination Comparison", table_vii),
        ("Table VIII: IQS Evaluation", table_viii),
    ]:
        if not df_tbl.empty:
            tmp = df_tbl.copy()
            tmp.insert(0, "Table", label)
            tmp.insert(1, "DataSource", schema.dataset_source)
            csv_sections.append(tmp.to_csv(index=False))

    combined_csv_str = "\n".join(csv_sections) if csv_sections else "No tables generated yet."

    b1, b2, b3 = st.columns(3)
    with b1:
        st.download_button(
            "Download Complete Research JSON",
            data=full_json_str,
            file_name=f"research_results_{schema.dataset_source}_{ts_tag}.json",
            mime="application/json",
        )
    with b2:
        st.download_button(
            "Download Aggregate Tables CSV",
            data=combined_csv_str,
            file_name=f"research_tables_{schema.dataset_source}_{ts_tag}.csv",
            mime="text/csv",
        )
    with b3:
        if iqs_res and not iqs_res["case_metrics_df"].empty:
            st.download_button(
                "Download Case-Level IQS CSV",
                data=iqs_res["case_metrics_df"].to_csv(index=False),
                file_name=f"case_level_iqs_{schema.dataset_source}_{ts_tag}.csv",
                mime="text/csv",
            )

    if st.button("Save All Artifacts to outputs/experiment_results/"):
        out_json = OUTPUT_RESULTS_DIR / f"research_results_{schema.dataset_source}_{ts_tag}.json"
        out_json.write_text(full_json_str, encoding="utf-8")
        if not table_iv.empty:
            table_iv.to_csv(OUTPUT_RESULTS_DIR / f"table_iv_{ts_tag}.csv", index=False)
        if not table_v.empty:
            table_v.to_csv(OUTPUT_RESULTS_DIR / f"table_v_{ts_tag}.csv", index=False)
        if not table_vi.empty:
            table_vi.to_csv(OUTPUT_RESULTS_DIR / f"table_vi_{ts_tag}.csv", index=False)
        if not table_vii.empty:
            table_vii.to_csv(OUTPUT_RESULTS_DIR / f"table_vii_{ts_tag}.csv", index=False)
        if not table_viii.empty:
            table_viii.to_csv(OUTPUT_RESULTS_DIR / f"table_viii_{ts_tag}.csv", index=False)
        if iqs_res and not iqs_res["claims_df"].empty:
            iqs_res["claims_df"].to_csv(OUTPUT_RESULTS_DIR / f"claim_level_{ts_tag}.csv", index=False)
        st.success(f"Saved complete experimental artifacts to {OUTPUT_RESULTS_DIR}")
