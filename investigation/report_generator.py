"""Export utilities for Investigation Reports (JSON and PDF)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional
from fpdf import FPDF

from investigation.schemas import CaseResult


def export_case_to_json_str(case_result: CaseResult, iqs_metrics: Optional[Dict[str, Any]] = None) -> str:
    """Serialize a full CaseResult (and optional IQS metrics) to formatted JSON."""
    payload = case_result.model_dump()
    if iqs_metrics is not None:
        payload["iqs_evaluation"] = iqs_metrics
    return json.dumps(payload, indent=2, default=str)


def _safe_latin1(text: str) -> str:
    """Sanitize Unicode characters for standard PDF core fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2192": "->",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2022": "*",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_case_to_pdf_bytes(case_result: CaseResult, iqs_metrics: Optional[Dict[str, Any]] = None) -> bytes:
    """Render the complete 13-section Investigation Report and IQS metrics to PDF bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    usable_w = pdf.epw
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        usable_w,
        8,
        _safe_latin1(f"Fraud Investigation Case Study: {case_result.case_id} ({case_result.tx_id})"),
        wrapmode="CHAR",
    )
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        usable_w,
        5,
        _safe_latin1(
            f"Reasoning Mode: {case_result.reasoning_mode} | Critic Enabled: {case_result.critic_enabled} | "
            f"Revisions: {case_result.revision_count} | Generated: {case_result.final_report.generation_timestamp}"
        ),
        wrapmode="CHAR",
    )
    pdf.ln(3)

    for sec in case_result.final_report.sections:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, 6, _safe_latin1(sec.section_title), wrapmode="CHAR")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, 5, _safe_latin1(sec.content), wrapmode="CHAR")
        pdf.ln(2)

    if iqs_metrics is not None:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, 6, "Investigation Quality Score (IQS) Breakdown", wrapmode="CHAR")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            usable_w,
            5,
            _safe_latin1(
                f"EC={iqs_metrics.get('ec', 0):.4f} | LC={iqs_metrics.get('lc', 0):.4f} | "
                f"HR={iqs_metrics.get('hr_pct', 0):.2f}% (1-HR={iqs_metrics.get('one_minus_hr', 0):.4f}) | "
                f"RC={iqs_metrics.get('rc', 0):.4f} | Overall IQS={iqs_metrics.get('iqs', 0):.4f}"
            ),
            wrapmode="CHAR",
        )

    out = pdf.output()
    if isinstance(out, str):
        return out.encode("latin-1")
    return bytes(out)
