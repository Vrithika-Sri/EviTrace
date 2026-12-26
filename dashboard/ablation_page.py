"""Page 4: Experiments 3 & 4 — Critic Agent Ablation Study & Hallucination Comparison."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import is_llm_configured
from dashboard.state_helpers import render_provenance_banner
from evaluation.ablation import run_critic_ablation_study


def render_ablation_page() -> None:
    st.header("4. Critic Agent Ablation & Hallucination Analysis (Experiments 3 & 4)")
    render_provenance_banner()

    flagged_df = st.session_state.get("flagged_df")
    prepared = st.session_state.get("prepared")
    trained = st.session_state.get("trained")
    schema = st.session_state.get("schema")

    if flagged_df is None or prepared is None or trained is None:
        st.warning("Please train detection models on Page 2 first.")
        return
    if flagged_df.empty:
        st.warning("No flagged transactions available.")
        return

    st.markdown(
        """
        Compares **Configuration A (Without Critic Agent)** against **Configuration B (With Critic Agent)**
        on the **exact same flagged transactions**, keeping dataset, fraud detector, seed, prompts,
        initial evidence, and evaluation criteria constant.
        """
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        max_avail = len(flagged_df)
        sample_n = st.number_input(
            "Ablation Sample Size",
            min_value=1,
            max_value=max_avail,
            value=min(30, max_avail),
            step=1,
        )
    with c2:
        max_rev = st.number_input(
            "Max Critic Revisions (Config B)",
            min_value=1,
            max_value=5,
            value=int(st.session_state["max_revisions"]),
        )
    with c3:
        use_llm = st.checkbox(
            "Use Configured LLM",
            value=bool(st.session_state["use_llm"]),
            disabled=not is_llm_configured(),
            key="ablation_use_llm",
        )

    if st.button("Run Critic Agent Ablation Study (Config A vs Config B)", type="primary"):
        prog = st.progress(0)
        status_txt = st.empty()

        def _cb(stage: str, done: int, total: int) -> None:
            status_txt.text(f"{stage}: {done}/{total}")
            prog.progress(done / max(1, total))

        with st.spinner("Running Configuration A and Configuration B on identical cases..."):
            ablation_res = run_critic_ablation_study(
                flagged_df=flagged_df,
                prepared=prepared,
                trained=trained,
                schema=schema,
                sample_size=int(sample_n),
                max_revisions=int(max_rev),
                retrieval_time_window=int(st.session_state["retrieval_window"]),
                use_llm=bool(use_llm),
                weights=st.session_state["iqs_weights"],
                progress_callback=_cb,
                structuring_lower=float(st.session_state["structuring_lower"]),
                structuring_upper=float(st.session_state["structuring_upper"]),
                structuring_min_count=int(st.session_state["structuring_min_count"]),
            )
            st.session_state["ablation_result"] = ablation_res
            # Also sync Config B cases if main batch wasn't run yet
            if not st.session_state.get("investigated_cases"):
                st.session_state["investigated_cases"] = ablation_res.get("cases_with_critic", [])
                st.session_state["iqs_eval_result"] = ablation_res.get("with_critic_eval")
        status_txt.empty()
        st.success("Ablation study completed.")

    ab = st.session_state.get("ablation_result")
    if not ab or "error" in ab:
        if ab and "error" in ab:
            st.error(ab["error"])
        return

    st.subheader("Table VI: Critic Agent Ablation Study")
    st.dataframe(ab["ablation_table"], use_container_width=True, hide_index=True)

    st.subheader("Table VII: Hallucination Rate Comparison")
    st.dataframe(ab["hallucination_table"], use_container_width=True, hide_index=True)
    st.caption(
        f"Absolute percentage-point difference (Aggregate HR): {ab['absolute_pp_difference_aggregate']:+.4f} pp | "
        f"Mean Case HR difference: {ab['absolute_pp_difference_mean_case']:+.4f} pp"
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_hr = px.bar(
            ab["hallucination_table"],
            x="Configuration",
            y="Aggregate Hallucination Rate (%)",
            color="Configuration",
            title="Hallucination Rate Comparison (%)",
            text_auto=".2f",
        )
        st.plotly_chart(fig_hr, use_container_width=True)

    with col2:
        # Failure subtype breakdown across Config A and Config B
        df_no = ab["without_critic_eval"]["case_metrics_df"]
        df_yes = ab["with_critic_eval"]["case_metrics_df"]
        breakdown = pd.DataFrame(
            [
                {
                    "Configuration": "Without Critic",
                    "Missing EV ID": int(df_no["Missing EV ID Claims"].sum()),
                    "Existing-but-Unsupported": int(df_no["Existing-but-Unsupported Claims"].sum()),
                    "Uncited Factual": int(df_no["Uncited Claims"].sum()),
                    "Contradictory": int(df_no["Contradictory Claims"].sum()),
                },
                {
                    "Configuration": "With Critic",
                    "Missing EV ID": int(df_yes["Missing EV ID Claims"].sum()),
                    "Existing-but-Unsupported": int(df_yes["Existing-but-Unsupported Claims"].sum()),
                    "Uncited Factual": int(df_yes["Uncited Claims"].sum()),
                    "Contradictory": int(df_yes["Contradictory Claims"].sum()),
                },
            ]
        )
        melted_bd = breakdown.melt(id_vars="Configuration", var_name="Failure Type", value_name="Count")
        fig_bd = px.bar(
            melted_bd,
            x="Failure Type",
            y="Count",
            color="Configuration",
            barmode="group",
            title="Unsupported Claim Taxonomy Breakdown",
        )
        st.plotly_chart(fig_bd, use_container_width=True)

    st.subheader("Claim-Level Evaluation Inspector")
    cfg_choice = st.radio(
        "Inspect Claim-Level Verification For:",
        ["Without Critic (Config A)", "With Critic (Config B)"],
        horizontal=True,
    )
    claims_df = (
        ab["without_critic_eval"]["claims_df"]
        if cfg_choice.startswith("Without")
        else ab["with_critic_eval"]["claims_df"]
    )
    only_bad = st.checkbox("Show only unsupported / contradictory claims", value=True)
    if only_bad and not claims_df.empty:
        view_df = claims_df[claims_df["verification_status"].isin(["unsupported", "contradictory"])]
    else:
        view_df = claims_df
    st.dataframe(view_df, use_container_width=True)
