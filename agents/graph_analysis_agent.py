"""Graph Analysis Agent: builds NetworkX transaction relationship graph from real records."""

from __future__ import annotations

from typing import Any, Dict, List
import networkx as nx
import pandas as pd

from detection.dataset_manager import DatasetSchema
from investigation.evidence_manager import EvidenceManager
from investigation.schemas import GraphAnalysisResult, InvestigationPlan


def run_graph_analysis_agent(
    plan: InvestigationPlan,
    tx_row: Dict[str, Any],
    retrieved_df: pd.DataFrame,
    df_reference_unlabeled: pd.DataFrame,
    schema: DatasetSchema,
    evidence_manager: EvidenceManager,
) -> GraphAnalysisResult:
    """Construct a directed transaction graph using NetworkX and compute structural metrics.

    Explicitly reports limitation if origin/destination account columns are unavailable.
    Never invents missing account relationships.
    """
    orig_col = schema.orig_account_col
    dest_col = schema.dest_account_col
    amt_col = schema.amount_col
    ts_col = schema.timestamp_col
    tx_id_col = schema.tx_id_col

    if not plan.requires_graph_analysis or not orig_col or not dest_col:
        return GraphAnalysisResult(
            graph_available=False,
            graph_limited=True,
            limitation_reason=plan.graph_unavailable_reason
            or "Origin and/or destination account columns unavailable in dataset.",
        )

    orig_acc = tx_row.get(orig_col)
    dest_acc = tx_row.get(dest_col)
    if orig_acc is None or dest_acc is None or pd.isna(orig_acc) or pd.isna(dest_acc):
        return GraphAnalysisResult(
            graph_available=False,
            graph_limited=True,
            limitation_reason="Flagged transaction lacks origin or destination account value.",
        )

    orig_acc_s = str(orig_acc)
    dest_acc_s = str(dest_acc)

    # Combine flagged transaction + retrieved transactions + 2-hop neighborhood from unlabeled reference
    rows_for_graph: List[Dict[str, Any]] = [tx_row]
    if not retrieved_df.empty:
        rows_for_graph.extend(retrieved_df.to_dict(orient="records"))

    # Expand 1 more hop from accounts already seen in retrieved_df (bounded for speed)
    seed_accounts = {orig_acc_s, dest_acc_s}
    for r in rows_for_graph:
        if r.get(orig_col) is not None:
            seed_accounts.add(str(r[orig_col]))
        if r.get(dest_col) is not None:
            seed_accounts.add(str(r[dest_col]))

    if not df_reference_unlabeled.empty and orig_col in df_reference_unlabeled.columns and dest_col in df_reference_unlabeled.columns:
        cand_df = df_reference_unlabeled
        # Apply retrieval time-window filter BEFORE account filtering and 120-row cap
        if ts_col and ts_col in cand_df.columns and tx_row.get(ts_col) is not None:
            try:
                cur_ts = float(tx_row[ts_col])
                ts_s = (
                    cand_df[ts_col]
                    if pd.api.types.is_numeric_dtype(cand_df[ts_col])
                    else pd.to_numeric(cand_df[ts_col], errors="coerce")
                )
                cand_df = cand_df.loc[
                    (ts_s >= cur_ts - plan.retrieval_time_window * 2)
                    & (ts_s <= cur_ts + plan.retrieval_time_window * 2)
                ]
            except (TypeError, ValueError):
                pass
        if not cand_df.empty:
            orig_s = cand_df[orig_col] if pd.api.types.is_string_dtype(cand_df[orig_col]) else cand_df[orig_col].astype(str)
            dest_s = cand_df[dest_col] if pd.api.types.is_string_dtype(cand_df[dest_col]) else cand_df[dest_col].astype(str)
            hop_mask = orig_s.isin(seed_accounts) | dest_s.isin(seed_accounts)
            hop_df = cand_df.loc[hop_mask].head(120)
            rows_for_graph.extend(hop_df.to_dict(orient="records"))

    G = nx.DiGraph()
    seen_tx = set()
    edges_sample: List[Dict[str, Any]] = []

    for r in rows_for_graph:
        u = r.get(orig_col)
        v = r.get(dest_col)
        if u is None or v is None or pd.isna(u) or pd.isna(v):
            continue
        u_s, v_s = str(u), str(v)
        r_tx_id = str(r.get(tx_id_col, "")) if tx_id_col else f"{u_s}->{v_s}"
        if r_tx_id and r_tx_id in seen_tx:
            continue
        if r_tx_id:
            seen_tx.add(r_tx_id)

        amt = float(r[amt_col]) if amt_col and r.get(amt_col) is not None and not pd.isna(r[amt_col]) else 0.0
        ts_val = r.get(ts_col) if ts_col else None

        if G.has_edge(u_s, v_s):
            G[u_s][v_s]["weight"] += amt
            G[u_s][v_s]["tx_count"] += 1
            G[u_s][v_s]["tx_ids"].append(r_tx_id)
        else:
            G.add_edge(u_s, v_s, weight=amt, tx_count=1, tx_ids=[r_tx_id])

        if len(edges_sample) < 60:
            edges_sample.append(
                {
                    "source": u_s,
                    "target": v_s,
                    "amount": round(amt, 2),
                    "tx_id": r_tx_id,
                    "timestamp": str(ts_val) if ts_val is not None and not pd.isna(ts_val) else None,
                }
            )

    if G.number_of_nodes() == 0:
        return GraphAnalysisResult(
            graph_available=False,
            graph_limited=True,
            limitation_reason="No valid account-to-account edges could be extracted.",
        )

    connected = sorted(list(G.nodes()))
    orig_in = int(G.in_degree(orig_acc_s)) if orig_acc_s in G else 0
    orig_out = int(G.out_degree(orig_acc_s)) if orig_acc_s in G else 0
    dest_in = int(G.in_degree(dest_acc_s)) if dest_acc_s in G else 0
    dest_out = int(G.out_degree(dest_acc_s)) if dest_acc_s in G else 0

    # Multi-hop money flow paths starting from origin or passing through destination
    money_flow_paths: List[List[str]] = []
    if orig_acc_s in G:
        # Collect simple paths up to length 4 starting at origin
        for target in list(G.nodes()):
            if target == orig_acc_s:
                continue
            try:
                for p in nx.all_simple_paths(G, source=orig_acc_s, target=target, cutoff=4):
                    if len(p) >= 3:
                        money_flow_paths.append(p)
                    if len(money_flow_paths) >= 10:
                        break
            except nx.NetworkXError:
                continue
            if len(money_flow_paths) >= 10:
                break

    # Circular patterns (bounded simple_cycles on subgraph around origin/dest)
    circular_patterns: List[List[str]] = []
    try:
        undir = G.to_undirected()
        comp_nodes = nx.node_connected_component(undir, orig_acc_s) if orig_acc_s in undir else set()
        subG = G.subgraph(list(comp_nodes)[:40])
        for cyc in nx.simple_cycles(subG):
            if 2 <= len(cyc) <= 5:
                circular_patterns.append(cyc)
            if len(circular_patterns) >= 5:
                break
    except Exception:
        circular_patterns = []

    # Rapid pass-through behavior: destination account receives funds and forwards >= 70% within short window
    rapid_pass_through_detected = False
    rapid_details: List[str] = []
    for node in [orig_acc_s, dest_acc_s]:
        if node in G and G.in_degree(node) >= 1 and G.out_degree(node) >= 1:
            in_vol = sum(d.get("weight", 0.0) for _, _, d in G.in_edges(node, data=True))
            out_vol = sum(d.get("weight", 0.0) for _, _, d in G.out_edges(node, data=True))
            if in_vol > 0 and out_vol >= 0.70 * in_vol:
                # Verify temporal proximity if timestamps are available
                in_ts = [e["timestamp"] for e in edges_sample if e["target"] == node and e["timestamp"] is not None]
                out_ts = [e["timestamp"] for e in edges_sample if e["source"] == node and e["timestamp"] is not None]
                rapid_flag = True
                if in_ts and out_ts:
                    try:
                        min_gap = min(abs(float(o) - float(i)) for i in in_ts for o in out_ts)
                        rapid_flag = min_gap <= max(3.0, float(plan.retrieval_time_window) / 2.0)
                    except ValueError:
                        rapid_flag = True
                if rapid_flag:
                    rapid_pass_through_detected = True
                    rapid_details.append(
                        f"Account {node} received {in_vol:.2f} and forwarded {out_vol:.2f} "
                        f"({(out_vol / in_vol * 100):.1f}% pass-through ratio)."
                    )

    # Register graph findings in EvidenceManager
    ev_ids: List[str] = []
    ev_struct = evidence_manager.add_evidence(
        tx_id=plan.tx_id,
        source_agent="GraphAnalysisAgent",
        category="relational",
        summary=(
            f"Transaction graph constructed with {G.number_of_nodes()} accounts and {G.number_of_edges()} directed edges. "
            f"Origin {orig_acc_s} (in_degree={orig_in}, out_degree={orig_out}); "
            f"Destination {dest_acc_s} (in_degree={dest_in}, out_degree={dest_out}); "
            f"multi_hop_paths={len(money_flow_paths)}, circular_patterns={len(circular_patterns)}."
        ),
        details={
            "node_count": G.number_of_nodes(),
            "edge_count": G.number_of_edges(),
            "origin_account": orig_acc_s,
            "dest_account": dest_acc_s,
            "origin_in_degree": orig_in,
            "origin_out_degree": orig_out,
            "dest_in_degree": dest_in,
            "dest_out_degree": dest_out,
            "multi_hop_paths_count": len(money_flow_paths),
            "money_flow_paths": money_flow_paths[:5],
            "circular_patterns": circular_patterns,
            "rapid_pass_through_detected": rapid_pass_through_detected,
        },
    )
    ev_ids.append(ev_struct.evidence_id)

    if rapid_pass_through_detected:
        ev_rapid = evidence_manager.add_evidence(
            tx_id=plan.tx_id,
            source_agent="GraphAnalysisAgent",
            category="behavioural",
            summary="Rapid pass-through flow observed in graph: " + " ".join(rapid_details),
            details={"rapid_pass_through_details": rapid_details},
        )
        ev_ids.append(ev_rapid.evidence_id)

    graph_limited = G.number_of_edges() <= 1
    limitation_reason = (
        "Only a single direct edge was observed in the available time window."
        if graph_limited
        else None
    )

    return GraphAnalysisResult(
        graph_available=True,
        graph_limited=graph_limited,
        limitation_reason=limitation_reason,
        node_count=G.number_of_nodes(),
        edge_count=G.number_of_edges(),
        connected_accounts=connected,
        origin_account=orig_acc_s,
        dest_account=dest_acc_s,
        origin_in_degree=orig_in,
        origin_out_degree=orig_out,
        dest_in_degree=dest_in,
        dest_out_degree=dest_out,
        money_flow_paths=money_flow_paths,
        multi_hop_paths_count=len(money_flow_paths),
        circular_patterns=circular_patterns,
        rapid_pass_through_detected=rapid_pass_through_detected,
        rapid_pass_through_details=rapid_details,
        evidence_ids=ev_ids,
        edges_sample=edges_sample,
    )
