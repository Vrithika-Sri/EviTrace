"""Retriever Agent: retrieves genuine historical and related transactions without fabricating data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from detection.dataset_manager import DatasetSchema
from investigation.evidence_manager import EvidenceManager
from investigation.schemas import EvidenceRecord, InvestigationPlan


def run_retriever_agent(
    plan: InvestigationPlan,
    tx_row: Dict[str, Any],
    df_reference_unlabeled: pd.DataFrame,
    schema: DatasetSchema,
    evidence_manager: EvidenceManager,
    max_records: int = 25,
) -> Tuple[List[EvidenceRecord], pd.DataFrame]:
    """Retrieve related transactions from the unlabeled reference dataframe.

    STRICT RULES:
    - Never reads or passes target_col (fraud label).
    - Never invents transaction records.
    - Assigns unique Evidence IDs via EvidenceManager.
    - Categorizes evidence into transactional, relational, or behavioural.
    """
    tx_id = plan.tx_id
    if not plan.requires_retrieval or df_reference_unlabeled.empty:
        return [], pd.DataFrame()

    # Ensure target column is never present
    ref = df_reference_unlabeled
    if schema.target_col in ref.columns:
        ref = ref.drop(columns=[schema.target_col])

    tx_id_col = schema.tx_id_col
    ts_col = schema.timestamp_col

    # Narrow by numeric time-window BEFORE any string conversions on account/entity columns
    window_df = ref
    if ts_col and ts_col in ref.columns and tx_row.get(ts_col) is not None:
        try:
            cur_ts = float(tx_row[ts_col])
            ts_series = (
                ref[ts_col]
                if pd.api.types.is_numeric_dtype(ref[ts_col])
                else pd.to_numeric(ref[ts_col], errors="coerce")
            )
            w = float(plan.retrieval_time_window)
            mask_time = (ts_series >= (cur_ts - w)) & (ts_series <= (cur_ts + w))
            window_df = ref.loc[mask_time]
        except (TypeError, ValueError):
            window_df = ref

    if window_df.empty:
        return [], pd.DataFrame()

    # Cache stringified series only for columns actually present in window_df and tx_row
    str_cache: Dict[str, pd.Series] = {}

    def _col_as_str(col_name: str) -> pd.Series:
        if col_name not in str_cache:
            ser = window_df[col_name]
            str_cache[col_name] = ser if pd.api.types.is_string_dtype(ser) else ser.astype(str)
        return str_cache[col_name]

    matched_parts: List[Tuple[str, str, pd.DataFrame]] = []

    def _query_col(col: Optional[str], category: str, relation_label: str) -> None:
        if col and col in window_df.columns and tx_row.get(col) is not None:
            val = tx_row[col]
            sub = window_df[_col_as_str(col) == str(val)]
            if tx_id_col and tx_id_col in sub.columns and not sub.empty:
                sub = sub[_col_as_str(tx_id_col).loc[sub.index] != tx_id]
            if not sub.empty:
                matched_parts.append((category, f"{relation_label}={val}", sub))

    _query_col(schema.orig_account_col, "transactional", "origin_account")
    _query_col(schema.dest_account_col, "relational", "destination_account")
    _query_col(schema.device_col, "behavioural", "shared_device")
    _query_col(schema.ip_col, "behavioural", "shared_ip")
    _query_col(schema.card_col, "transactional", "shared_card")
    _query_col(schema.email_col, "behavioural", "shared_email")

    # Also check 1-hop counterparty links (if origin appeared as destination or dest appeared as origin)
    if schema.orig_account_col and schema.dest_account_col:
        orig_val = tx_row.get(schema.orig_account_col)
        dest_val = tx_row.get(schema.dest_account_col)
        if orig_val is not None and schema.dest_account_col in window_df.columns:
            inbound = window_df[_col_as_str(schema.dest_account_col) == str(orig_val)]
            if tx_id_col and tx_id_col in inbound.columns and not inbound.empty:
                inbound = inbound[_col_as_str(tx_id_col).loc[inbound.index] != tx_id]
            if not inbound.empty:
                matched_parts.append(("relational", f"inbound_to_origin={orig_val}", inbound))

        if dest_val is not None and schema.orig_account_col in window_df.columns:
            outbound = window_df[_col_as_str(schema.orig_account_col) == str(dest_val)]
            if tx_id_col and tx_id_col in outbound.columns and not outbound.empty:
                outbound = outbound[_col_as_str(tx_id_col).loc[outbound.index] != tx_id]
            if not outbound.empty:
                matched_parts.append(("relational", f"outbound_from_dest={dest_val}", outbound))

    if not matched_parts:
        return [], pd.DataFrame()

    seen_tx_ids = set()
    retrieved_records: List[EvidenceRecord] = []
    retrieved_rows: List[Dict[str, Any]] = []

    for category, rel_desc, sub_df in matched_parts:
        for _, row in sub_df.iterrows():
            rel_tx_id = str(row[tx_id_col]) if tx_id_col and tx_id_col in sub_df.columns else f"ROW_{_}"
            if rel_tx_id in seen_tx_ids:
                continue
            seen_tx_ids.add(rel_tx_id)
            if len(retrieved_records) >= max_records:
                break

            row_dict = {
                k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                for k, v in row.to_dict().items()
                if k != schema.target_col and k not in schema.leaky_cols
            }
            ts_val = row_dict.get(ts_col) if ts_col else None
            amt_val = row_dict.get(schema.amount_col) if schema.amount_col else None
            o_val = row_dict.get(schema.orig_account_col) if schema.orig_account_col else None
            d_val = row_dict.get(schema.dest_account_col) if schema.dest_account_col else None
            t_val = row_dict.get(schema.tx_type_col) if schema.tx_type_col else None

            summary = (
                f"Related transaction {rel_tx_id} ({rel_desc})"
                + (f": {o_val} -> {d_val}" if o_val and d_val else "")
                + (f", type={t_val}" if t_val is not None else "")
                + (f", amount={amt_val}" if amt_val is not None else "")
                + (f", timestamp={ts_val}" if ts_val is not None else "")
            )
            ev = evidence_manager.add_evidence(
                tx_id=rel_tx_id,
                source_agent="RetrieverAgent",
                category=category,
                timestamp=str(ts_val) if ts_val is not None else None,
                summary=summary,
                details={"relation_match": rel_desc, **row_dict},
            )
            retrieved_records.append(ev)
            retrieved_rows.append(row_dict)

        if len(retrieved_records) >= max_records:
            break

    return retrieved_records, pd.DataFrame(retrieved_rows)
