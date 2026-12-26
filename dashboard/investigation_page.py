"""Page 3: Experiment 2 — Multi-Agent Investigation Pipeline Execution & Inspection."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import is_llm_configured
from dashboard.state_helpers import build_plotly_transaction_graph, render_provenance_banner
from evaluation.iqs_calculator import evaluate_iqs_batch
from investigation.case_manager import run_batch_investigations, summarize_investigation_batch


def render_investigation_page() -> None:
    st.header("3. Multi-Agent Investigation Framework (Experiment 2)")
    render_provenance_banner()

    flagged_df = st.session_state.get("flagged_df")
    prepared = st.session_state.get("prepared")
    trained = st.session_state.get("trained")
    schema = st.session_state.get("schema")

    if flagged_df is None or prepared is None or trained is None:
        st.warning("Please train the fraud detection models on Page 2 first.")
        return
    if flagged_df.empty:
        st.warning("No flagged transactions available. Lower the probability threshold on Page 2.")
        return

    st.info(
        f"Reasoning Mode: **{'LLM-Assisted (API Key Configured)' if is_llm_configured() and st.session_state['use_llm'] else 'Deterministic Rule-Based Fallback'}** | "
        f"Available Flagged Transactions: {len(flagged_df)}"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_avail = len(flagged_df)
        default_n = min(30, max_avail)
        sample_size = st.number_input(
            "Investigation Sample Size (target default: 30)",
            min_value=1,
            max_value=max_avail,
            value=default_n,
            step=1,
        )
    with c2:
        ret_window = st.number_input(
            "Retrieval Time Window",
            min_value=1,
            max_value=500,
            value=int(st.session_state["retrieval_window"]),
            step=1,
        )
        st.session_state["retrieval_window"] = int(ret_window)
    with c3:
        max_rev = st.number_input(
            "Max Critic Revisions",
            min_value=0,
            max_value=5,
            value=int(st.session_state["max_revisions"]),
            step=1,
        )
        st.session_state["max_revisions"] = int(max_rev)
    with c4:
        use_llm = st.checkbox(
            "Enable Optional LLM (if API key set)",
            value=bool(st.session_state["use_llm"]),
            disabled=not is_llm_configured(),
        )
        st.session_state["use_llm"] = bool(use_llm)

    with st.expander("Pattern Matching Thresholds (Configurable Structuring Rule)", expanded=False):
        st.caption(
            "Rationale: Default 7,500-10,000 targets sub-10k CTR split structuring. "
            "Adjust for higher-value datasets (e.g. PaySim), noting that non-structuring fraud "
            "(large one-off transfers or cash-outs) is expected to show NOT_MATCHED."
        )
        t1, t2, t3 = st.columns(3)
        with t1:
            s_low = st.number_input(
                "Structuring Lower Bound",
                min_value=0.0,
                value=float(st.session_state["structuring_lower"]),
                step=500.0,
            )
            st.session_state["structuring_lower"] = float(s_low)
        with t2:
            s_high = st.number_input(
                "Structuring Upper Bound",
                min_value=1.0,
                value=float(st.session_state["structuring_upper"]),
                step=500.0,
            )
            st.session_state["structuring_upper"] = float(s_high)
        with t3:
            s_cnt = st.number_input(
                "Structuring Min Count",
                min_value=2,
                max_value=20,
                value=int(st.session_state["structuring_min_count"]),
                step=1,
            )
            st.session_state["structuring_min_count"] = int(s_cnt)

    if st.button("Run Multi-Agent Investigation Batch (With Critic)", type="primary"):
        progress_bar = st.progress(0)

        def _cb(done: int, total: int) -> None:
            progress_bar.progress(done / max(1, total))

        with st.spinner("Running Planner -> Retriever -> Graph -> Pattern -> Report <-> Critic..."):
            cases = run_batch_investigations(
                flagged_df=flagged_df,
                prepared=prepared,
                trained=trained,
                schema=schema,
                sample_size=int(sample_size),
                critic_enabled=True,
                max_revisions=int(max_rev),
                retrieval_time_window=int(ret_window),
                use_llm=bool(use_llm),
                progress_callback=_cb,
                structuring_lower=float(st.session_state["structuring_lower"]),
                structuring_upper=float(st.session_state["structuring_upper"]),
                structuring_min_count=int(st.session_state["structuring_min_count"]),
            )
            st.session_state["investigated_cases"] = cases
            st.session_state["iqs_eval_result"] = evaluate_iqs_batch(
                cases, weights=st.session_state["iqs_weights"]
            )
        st.success(f"Completed investigation of {len(cases)} flagged transactions.")

    cases = st.session_state.get("investigated_cases", [])
    if not cases:
        return

    batch_summary = summarize_investigation_batch(cases)
    st.subheader("Table V: Multi-Agent Investigation Results Summary")
    st.dataframe(pd.DataFrame([batch_summary]), use_container_width=True, hide_index=True)

    st.subheader("Inspect Individual Case Outputs")
    case_options = [f"{c.case_id} ({c.tx_id} | p={c.fraud_probability:.3f})" for c in cases]
    sel_idx = st.selectbox("Select Investigated Case", range(len(cases)), format_func=lambda i: case_options[i])
    case = cases[sel_idx]

    tabs = st.tabs(
        [
            "Planner",
            "Evidence Records",
            "Graph Analysis",
            "Pattern Matching",
            "Critic Verification",
            "Final Report",
        ]
    )
    with tabs[0]:
        st.json(case.plan.model_dump())
    with tabs[1]:
        ev_rows = [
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
        st.dataframe(pd.DataFrame(ev_rows), use_container_width=True)
    with tabs[2]:
        st.plotly_chart(build_plotly_transaction_graph(case.graph_result), use_container_width=True)
        st.json(case.graph_result.model_dump(exclude={"edges_sample"}))
    with tabs[3]:
        st.dataframe(
            pd.DataFrame([p.model_dump() for p in case.pattern_results]),
            use_container_width=True,
        )
    with tabs[4]:
        for ch in case.critic_history:
            st.markdown(
                f"**Round {ch.revision_round}**: Outcome=`{ch.outcome}` | "
                f"Supported={ch.supported_claims}/{ch.total_claims} | HR={ch.hallucination_rate_pct:.2f}%"
            )
            if ch.feedback:
                st.write(ch.feedback)
    with tabs[5]:
        for sec in case.final_report.sections:
            st.markdown(f"**{sec.section_title}**")
            st.write(sec.content)
