"""Shared Streamlit session state helpers, provenance banners, and Plotly graph visualizations."""

from __future__ import annotations

from typing import Any, Dict, List
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from config import (
    DEFAULT_FRAUD_THRESHOLD,
    DEFAULT_IQS_WEIGHTS,
    DEFAULT_STRUCTURING_LOWER,
    DEFAULT_STRUCTURING_MIN_COUNT,
    DEFAULT_STRUCTURING_UPPER,
    MAX_CRITIC_REVISIONS,
    RANDOM_SEED,
)
from investigation.schemas import GraphAnalysisResult


def init_session_state() -> None:
    """Initialize all persistent session keys safely."""
    defaults = {
        "raw_df": None,
        "dataset_name": None,
        "schema": None,
        "prepared": None,
        "trained": None,
        "lr_eval": None,
        "xgb_eval": None,
        "comparison_df": None,
        "shap_result": None,
        "flagged_df": None,
        "fraud_threshold": DEFAULT_FRAUD_THRESHOLD,
        "random_seed": RANDOM_SEED,
        "investigated_cases": [],
        "iqs_eval_result": None,
        "ablation_result": None,
        "iqs_weights": dict(DEFAULT_IQS_WEIGHTS),
        "max_revisions": MAX_CRITIC_REVISIONS,
        "retrieval_window": 10,
        "use_llm": True,
        "structuring_lower": DEFAULT_STRUCTURING_LOWER,
        "structuring_upper": DEFAULT_STRUCTURING_UPPER,
        "structuring_min_count": DEFAULT_STRUCTURING_MIN_COUNT,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_provenance_banner() -> None:
    """Clearly display whether active data is Real Uploaded vs Synthetic Demonstration."""
    schema = st.session_state.get("schema")
    if schema is None:
        st.info("No dataset loaded yet. Upload a CSV or load the clearly labelled synthetic demonstration dataset on Page 1.")
        return

    if schema.dataset_source == "synthetic_demonstration":
        st.warning(
            "ACTIVE DATA SOURCE: **Synthetic Demonstration Dataset** (`synthetic_demonstration`). "
            "Do NOT report demonstration numbers as real experimental results in your paper."
        )
    else:
        st.success(
            f"ACTIVE DATA SOURCE: **Real Uploaded Dataset** (`{st.session_state.get('dataset_name', 'uploaded.csv')}`, "
            f"schema=`{schema.dataset_type}`)."
        )


def build_plotly_transaction_graph(graph_result: GraphAnalysisResult) -> go.Figure:
    """Render a NetworkX transaction graph into an interactive Plotly figure."""
    if not graph_result.graph_available or not graph_result.edges_sample:
        fig = go.Figure()
        fig.update_layout(
            title="Graph Unavailable",
            annotations=[
                dict(
                    text=graph_result.limitation_reason or "No graph edges available",
                    xref="paper",
                    yref="paper",
                    showarrow=False,
                    font=dict(size=13),
                )
            ],
        )
        return fig

    G = nx.DiGraph()
    for e in graph_result.edges_sample:
        u, v = e["source"], e["target"]
        if G.has_edge(u, v):
            G[u][v]["weight"] += float(e.get("amount", 0.0))
            G[u][v]["count"] += 1
        else:
            G.add_edge(u, v, weight=float(e.get("amount", 0.0)), count=1)

    pos = nx.spring_layout(G, seed=42, k=1.2)

    edge_x, edge_y = [], []
    hover_edge_texts = []
    mid_x, mid_y = [], []
    for u, v, d in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        mid_x.append((x0 + x1) / 2.0)
        mid_y.append((y0 + y1) / 2.0)
        hover_edge_texts.append(f"{u} -> {v} | total={d['weight']:.2f} | txs={d['count']}")

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.5, color="#888"),
        hoverinfo="none",
        mode="lines",
    )

    edge_label_trace = go.Scatter(
        x=mid_x,
        y=mid_y,
        mode="markers",
        marker=dict(size=6, color="#666", opacity=0.45),
        text=hover_edge_texts,
        hoverinfo="text",
        name="Transfers",
    )

    node_x, node_y, node_text, node_color = [], [], [], []
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        in_d = G.in_degree(n)
        out_d = G.out_degree(n)
        role = ""
        if n == graph_result.origin_account:
            node_color.append("#d62728")
            role = " [Origin]"
        elif n == graph_result.dest_account:
            node_color.append("#ff7f0e")
            role = " [Destination]"
        else:
            node_color.append("#1f77b4")
        node_text.append(f"{n}{role} (in={in_d}, out={out_d})")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[str(n) for n in G.nodes()],
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(size=18, color=node_color, line=dict(width=1.5, color="#ffffff")),
        name="Accounts",
    )

    fig = go.Figure(data=[edge_trace, edge_label_trace, node_trace])
    fig.update_layout(
        title=f"Account Relationship Subgraph ({graph_result.node_count} nodes, {graph_result.edge_count} edges)",
        showlegend=False,
        hovermode="closest",
        margin=dict(b=10, l=10, r=10, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=420,
    )
    return fig
