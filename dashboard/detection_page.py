"""Page 2: Experiment 1 — Fraud Detection Model Comparison & SHAP Explainability."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.state_helpers import render_provenance_banner
from detection.evaluation import (
    build_comparison_table,
    evaluate_classifier,
    select_flagged_transactions,
)
from detection.shap_explainer import compute_shap_explanations, explain_single_transaction
from detection.train_models import train_detection_models


def render_detection_page() -> None:
    st.header("2. Fraud Detection & SHAP Explainability (Experiment 1)")
    render_provenance_banner()

    prepared = st.session_state.get("prepared")
    schema = st.session_state.get("schema")
    if prepared is None or schema is None:
        st.warning("Please load and preprocess a dataset on Page 1 first.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        xgb_trees = st.number_input("XGBoost n_estimators", min_value=50, max_value=500, value=150, step=25)
    with c2:
        xgb_depth = st.number_input("XGBoost max_depth", min_value=2, max_value=10, value=5, step=1)
    with c3:
        threshold = st.slider(
            "Fraud Probability Threshold (Primary XGBoost Detector)",
            min_value=0.05,
            max_value=0.95,
            value=float(st.session_state["fraud_threshold"]),
            step=0.05,
        )
    st.session_state["fraud_threshold"] = float(threshold)

    if st.button("Train Models & Compute SHAP Explanations", type="primary"):
        with st.spinner("Training Logistic Regression and XGBoost on identical splits..."):
            trained = train_detection_models(
                prepared=prepared,
                random_seed=int(st.session_state["random_seed"]),
                xgb_n_estimators=int(xgb_trees),
                xgb_max_depth=int(xgb_depth),
            )
            st.session_state["trained"] = trained

        with st.spinner("Computing post-hoc SHAP explanations on XGBoost..."):
            shap_res = compute_shap_explanations(
                xgb_model=trained.xgboost_model,
                X_explain=prepared.X_test,
                feature_names=prepared.feature_names,
            )
            st.session_state["shap_result"] = shap_res
            st.session_state["investigated_cases"] = []
            st.session_state["ablation_result"] = None
            st.session_state["iqs_eval_result"] = None

    trained = st.session_state.get("trained")
    if trained is None:
        return

    # Re-evaluate dynamically at the active threshold
    lr_eval = evaluate_classifier("Logistic Regression", prepared.y_test, trained.lr_probs, threshold=threshold)
    xgb_eval = evaluate_classifier("XGBoost", prepared.y_test, trained.xgb_probs, threshold=threshold)
    comp_df = build_comparison_table(lr_eval, xgb_eval)
    flagged_df = select_flagged_transactions(
        df_test_unlabeled=prepared.df_test_unlabeled,
        xgb_probs=trained.xgb_probs,
        tx_id_col=schema.tx_id_col or "tx_id",
        threshold=threshold,
    )

    st.session_state["lr_eval"] = lr_eval
    st.session_state["xgb_eval"] = xgb_eval
    st.session_state["comparison_df"] = comp_df
    st.session_state["flagged_df"] = flagged_df

    st.subheader("Table IV: Fraud Detection Model Comparison")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.metric("Transactions Flagged by Primary Detector (XGBoost)", len(flagged_df))

    col_roc, col_bar = st.columns(2)
    with col_roc:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=lr_eval.fpr,
                y=lr_eval.tpr,
                mode="lines",
                name=f"Logistic Regression (AUC={lr_eval.roc_auc:.4f})",
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=xgb_eval.fpr,
                y=xgb_eval.tpr,
                mode="lines",
                name=f"XGBoost (AUC={xgb_eval.roc_auc:.4f})",
            )
        )
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Random"))
        fig_roc.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_bar:
        melted = comp_df.melt(
            id_vars="Model",
            value_vars=["Precision", "Recall", "F1-score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(melted, x="Metric", y="Score", color="Model", barmode="group", title="Model Metric Comparison")
        fig_bar.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig_bar, use_container_width=True)

    cm1, cm2 = st.columns(2)
    with cm1:
        fig_cm_lr = px.imshow(
            lr_eval.confusion_matrix,
            text_auto=True,
            x=["Pred 0", "Pred 1"],
            y=["True 0", "True 1"],
            title="Confusion Matrix: Logistic Regression",
        )
        st.plotly_chart(fig_cm_lr, use_container_width=True)
    with cm2:
        fig_cm_xgb = px.imshow(
            xgb_eval.confusion_matrix,
            text_auto=True,
            x=["Pred 0", "Pred 1"],
            y=["True 0", "True 1"],
            title="Confusion Matrix: XGBoost (Primary Detector)",
        )
        st.plotly_chart(fig_cm_xgb, use_container_width=True)

    shap_res = st.session_state.get("shap_result")
    if shap_res is not None:
        st.subheader("Post-hoc SHAP Explainability (XGBoost Only)")
        st.caption("SHAP is strictly a post-hoc explanation of XGBoost predictions, not an independent fraud detector.")
        top_global = shap_res.global_importance.head(12)
        fig_shap = px.bar(
            top_global.iloc[::-1],
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="Global Top Contributing Features (Mean |SHAP Value|)",
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    st.subheader("Flagged Transactions Queue (Unlabeled — Target Excluded)")
    if flagged_df.empty:
        st.info("No transactions exceeded the current fraud probability threshold.")
        return

    st.dataframe(flagged_df.head(50), use_container_width=True)

    selected_tx = st.selectbox("Inspect Local SHAP Explanation for Flagged Transaction", flagged_df["tx_id"].head(50).tolist())
    sel_row = flagged_df[flagged_df["tx_id"] == selected_tx].iloc[0]
    local_shap = explain_single_transaction(
        xgb_model=trained.xgboost_model,
        x_row=prepared.X_test[int(sel_row["test_row_pos"])],
        feature_names=prepared.feature_names,
        top_k=10,
    )
    local_df = st.dataframe(local_shap, use_container_width=True)
