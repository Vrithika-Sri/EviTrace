"""Page 1: Dataset Overview, Upload, Schema Mapping, and Leakage-Free Preprocessing."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from config import RANDOM_SEED, UPLOADS_DIR
from dashboard.state_helpers import render_provenance_banner
from detection.dataset_manager import (
    detect_schema,
    ensure_transaction_id,
    generate_synthetic_demo_dataset,
    get_dataset_summary,
    load_csv_from_path,
)
from detection.preprocessing import preprocess_dataset


def _reset_downstream_state() -> None:
    for key in [
        "prepared",
        "trained",
        "lr_eval",
        "xgb_eval",
        "comparison_df",
        "shap_result",
        "flagged_df",
        "investigated_cases",
        "iqs_eval_result",
        "ablation_result",
    ]:
        st.session_state[key] = [] if key == "investigated_cases" else None


def render_dataset_page() -> None:
    st.header("1. Dataset Overview & Preprocessing")
    render_provenance_banner()

    col_up, col_local, col_demo = st.columns([1.4, 1.4, 1.0])
    with col_up:
        st.markdown("**Option A: Browser CSV Upload**")
        uploaded = st.file_uploader(
            "Upload Fraud Dataset CSV (small/medium files)",
            type=["csv"],
        )
        if uploaded is not None and st.button("Load Uploaded CSV", type="primary"):
            try:
                save_path = UPLOADS_DIR / uploaded.name
                save_path.write_bytes(uploaded.getvalue())
                df_raw = pd.read_csv(save_path)
                if df_raw.empty or df_raw.shape[1] < 2:
                    raise ValueError("Uploaded CSV is empty or has fewer than 2 columns.")
                schema = detect_schema(df_raw, dataset_source="real_uploaded")
                df_raw, schema = ensure_transaction_id(df_raw, schema)
                st.session_state["raw_df"] = df_raw
                st.session_state["dataset_name"] = uploaded.name
                st.session_state["schema"] = schema
                _reset_downstream_state()
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to load uploaded CSV: {exc}")

    with col_local:
        st.markdown("**Option B: Local File Path (Recommended for Large PaySim/IEEE-CIS CSVs)**")
        local_path = st.text_input(
            "Local CSV path",
            placeholder=r"C:\path\to\PS_20174392719_1491204439457_log.csv",
        )
        if st.button("Load Local CSV Path"):
            try:
                with st.spinner("Reading and validating local CSV..."):
                    df_local, schema_local = load_csv_from_path(local_path)
                st.session_state["raw_df"] = df_local
                st.session_state["dataset_name"] = Path(local_path.strip().strip('"')).name
                st.session_state["schema"] = schema_local
                _reset_downstream_state()
                st.rerun()
            except FileNotFoundError as exc:
                st.error(f"File not found: {exc}")
            except ValueError as exc:
                st.error(f"Schema / CSV validation error: {exc}")
            except Exception as exc:
                st.error(f"Error loading CSV from path: {exc}")

    with col_demo:
        st.markdown("**Option C: Synthetic Demo**")
        demo_rows = st.number_input("Demo base rows", min_value=500, max_value=10000, value=2500, step=500)
        if st.button("Load Synthetic Demonstration Dataset"):
            df_demo, schema_demo = generate_synthetic_demo_dataset(
                n_rows=int(demo_rows), seed=st.session_state["random_seed"]
            )
            st.session_state["raw_df"] = df_demo
            st.session_state["dataset_name"] = "synthetic_demonstration.csv"
            st.session_state["schema"] = schema_demo
            _reset_downstream_state()
            st.rerun()

    df = st.session_state.get("raw_df")
    schema = st.session_state.get("schema")
    if df is None or schema is None:
        return

    st.subheader("Schema Mapping & Column Selection")
    cols = list(df.columns)
    opt_cols = ["<None>"] + cols

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        target_idx = cols.index(schema.target_col) if schema.target_col in cols else len(cols) - 1
        target_col = st.selectbox("Target Fraud Label Column", cols, index=target_idx)
    with c2:
        txid_idx = opt_cols.index(schema.tx_id_col) if schema.tx_id_col in opt_cols else 0
        tx_id_col = st.selectbox("Transaction ID Column", opt_cols, index=txid_idx)
    with c3:
        amt_idx = opt_cols.index(schema.amount_col) if schema.amount_col in opt_cols else 0
        amount_col = st.selectbox("Amount Column", opt_cols, index=amt_idx)
    with c4:
        ts_idx = opt_cols.index(schema.timestamp_col) if schema.timestamp_col in opt_cols else 0
        timestamp_col = st.selectbox("Timestamp / Step Column", opt_cols, index=ts_idx)

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        orig_idx = opt_cols.index(schema.orig_account_col) if schema.orig_account_col in opt_cols else 0
        orig_col = st.selectbox("Origin Account Column", opt_cols, index=orig_idx)
    with c6:
        dest_idx = opt_cols.index(schema.dest_account_col) if schema.dest_account_col in opt_cols else 0
        dest_col = st.selectbox("Destination Account Column", opt_cols, index=dest_idx)
    with c7:
        type_idx = opt_cols.index(schema.tx_type_col) if schema.tx_type_col in opt_cols else 0
        tx_type_col = st.selectbox("Transaction Type Column", opt_cols, index=type_idx)
    with c8:
        seed_val = st.number_input("Random Seed", min_value=0, max_value=99999, value=int(st.session_state["random_seed"]))

    # Apply overrides
    schema.target_col = target_col
    schema.tx_id_col = None if tx_id_col == "<None>" else tx_id_col
    schema.amount_col = None if amount_col == "<None>" else amount_col
    schema.timestamp_col = None if timestamp_col == "<None>" else timestamp_col
    schema.orig_account_col = None if orig_col == "<None>" else orig_col
    schema.dest_account_col = None if dest_col == "<None>" else dest_col
    schema.tx_type_col = None if tx_type_col == "<None>" else tx_type_col
    st.session_state["random_seed"] = int(seed_val)
    df, schema = ensure_transaction_id(df, schema)
    st.session_state["raw_df"] = df
    st.session_state["schema"] = schema

    summary = get_dataset_summary(df, schema)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Records", f"{summary['total_records']:,}")
    m2.metric("Fraudulent Records", f"{summary['fraud_records']:,}")
    m3.metric("Legitimate Records", f"{summary['legitimate_records']:,}")
    m4.metric("Fraud Percentage", f"{summary['fraud_percentage']:.2f}%")
    m5.metric("Raw Columns", f"{summary['raw_columns']}")

    col_chart, col_prev = st.columns([1, 2])
    with col_chart:
        dist_df = pd.DataFrame(
            {
                "Class": ["Legitimate (0)", "Fraudulent (1)"],
                "Count": [summary["legitimate_records"], summary["fraud_records"]],
            }
        )
        fig = px.bar(dist_df, x="Class", y="Count", color="Class", title="Class Distribution")
        st.plotly_chart(fig, use_container_width=True)
    with col_prev:
        st.markdown("**Dataset Sample (Top 10 Rows)**")
        st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Configurable Preprocessing & Train/Test Split")
    p1, p2, p3 = st.columns(3)
    with p1:
        test_size = st.slider("Test Split Fraction", min_value=0.10, max_value=0.40, value=0.25, step=0.05)
    with p2:
        drop_ids = st.checkbox("Exclude high-cardinality IDs from ML features (recommended)", value=True)
    with p3:
        max_rows = st.number_input(
            "Max rows cap (0 = use all rows; >0 uses time-representative sampling)",
            min_value=0,
            max_value=max(1000000, len(df)),
            value=0 if len(df) <= 100000 else 100000,
            step=10000,
        )

    if st.button("Run Preprocessing & Split", type="primary"):
        with st.spinner("Preprocessing dataset without target leakage..."):
            prepared = preprocess_dataset(
                df=df,
                schema=schema,
                test_size=float(test_size),
                random_seed=int(st.session_state["random_seed"]),
                drop_high_cardinality_ids=bool(drop_ids),
                max_rows_for_speed=int(max_rows) if max_rows > 0 else None,
            )
            st.session_state["prepared"] = prepared
            st.session_state["trained"] = None
            st.session_state["investigated_cases"] = []
            st.session_state["ablation_result"] = None
            st.session_state["iqs_eval_result"] = None
        st.success("Preprocessing complete.")

    prepared = st.session_state.get("prepared")
    if prepared is not None:
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Model Features", len(prepared.feature_names))
        s2.metric("Training Samples", f"{len(prepared.y_train):,}")
        s3.metric("Testing Samples", f"{len(prepared.y_test):,}")
        s4.metric("Split Strategy", prepared.split_strategy)
        s5.metric("Sampling Strategy", prepared.sampling_strategy)
        tr_info = (
            f" | Time range ({prepared.time_range['column']}): "
            f"orig=[{prepared.time_range['original_min']}, {prepared.time_range['original_max']}], "
            f"sampled=[{prepared.time_range['sampled_min']}, {prepared.time_range['sampled_max']}], "
            f"train_max={prepared.time_range['train_max']}, test_min={prepared.time_range['test_min']}"
            if prepared.time_range
            else ""
        )
        st.caption(
            f"Rows: {prepared.sampled_row_count:,} / {prepared.original_row_count:,} | "
            f"Excluded from ML features: {', '.join(prepared.excluded_columns)} | "
            f"Numeric: {len(prepared.numeric_features)} | Categorical: {len(prepared.categorical_features)} | "
            f"scale_pos_weight={prepared.scale_pos_weight:.2f}{tr_info}"
        )
