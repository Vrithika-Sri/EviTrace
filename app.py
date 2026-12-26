"""Main Streamlit application entry point for the Fraud Investigation Research Prototype."""

from __future__ import annotations

import streamlit as st

from config import is_llm_configured
from dashboard.ablation_page import render_ablation_page
from dashboard.case_study_page import render_case_study_page
from dashboard.dataset_page import render_dataset_page
from dashboard.detection_page import render_detection_page
from dashboard.investigation_page import render_investigation_page
from dashboard.iqs_page import render_iqs_page
from dashboard.results_page import render_results_page
from dashboard.state_helpers import init_session_state

st.set_page_config(
    page_title="Multi-Agent Fraud Investigation Research Prototype",
    layout="wide",
)

init_session_state()

st.sidebar.title("Research Prototype")
st.sidebar.caption(
    "Beyond Detection: Multi-Agent AI Framework for Explainable Fraud Investigation "
    "with Evidence Verification and IQS"
)

pages = {
    "1. Dataset Overview": render_dataset_page,
    "2. Fraud Detection": render_detection_page,
    "3. Multi-Agent Investigation": render_investigation_page,
    "4. Critic Agent Ablation": render_ablation_page,
    "5. IQS Evaluation": render_iqs_page,
    "6. Case Study": render_case_study_page,
    "7. Research Results": render_results_page,
}

choice = st.sidebar.radio("Navigation", list(pages.keys()))

st.sidebar.divider()
st.sidebar.markdown(
    f"**LLM Status:** {'Configured' if is_llm_configured() else 'Not Configured (Deterministic Fallback)'}"
)
st.sidebar.markdown(f"**Random Seed:** `{st.session_state['random_seed']}`")

pages[choice]()
