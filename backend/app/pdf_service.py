"""1-page clinical screening summary PDF generator using ReportLab."""

from __future__ import annotations

from io import BytesIO
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.knowledge_base import CLINICAL_DISCLAIMER
from app.models import Screening
from app.rag_service import build_template_fallback


def _safe_text(value: Any) -> str:
    return (
        str(value if value is not None else "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def render_screening_pdf(screening: Screening, report: Dict[str, Any] | None = None) -> bytes:
    """Renders a clean 1-page A4 clinical screening report PDF."""
    active_report = report or screening.rag_report or build_template_fallback(
        grade=screening.grade,
        language="en",
        referable_override=screening.referable and screening.grade < 2,
    )

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title=f"DRScreen Report - {screening.patient_code}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DRTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0f766e"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "DRSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "DRSection",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "DRBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
    )
    disclaimer_style = ParagraphStyle(
        "DRDisclaimer",
        parent=styles["Normal"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#991b1b"),
    )

    elements = []
    elements.append(Paragraph("DRScreen — Diabetic Retinopathy Screening Summary", title_style))
    elements.append(
        Paragraph(
            f"Report Source: {_safe_text(active_report.get('source', 'template_fallback'))} &nbsp;|&nbsp; "
            f"Captured: {_safe_text(screening.captured_at.isoformat())}",
            subtitle_style,
        )
    )

    # Patient & Screening Metadata Table
    referable_label = "YES — REFERABLE DR" if screening.referable else "NO — Routine"
    summary_rows = [
        ["Patient Code", screening.patient_code, "Eye", screening.eye],
        ["Age (yrs)", str(screening.age), "Diabetes Duration (yrs)", f"{screening.diabetes_years:.1f}"],
        [
            "HbA1c (%)",
            f"{screening.hba1c:.1f}" if screening.hba1c is not None else "Not provided",
            "Inference Time",
            f"{screening.inference_ms:.1f} ms",
        ],
        [
            "Predicted Grade",
            f"Grade {screening.grade} — {screening.class_name}",
            "Calibrated Confidence",
            f"{screening.confidence * 100:.1f}%",
        ],
        ["Triage Status", referable_label, "Quality Override", "Yes" if screening.low_quality_override else "No"],
    ]

    info_table = Table(summary_rows, colWidths=[3.7 * cm, 4.9 * cm, 4.1 * cm, 4.7 * cm])
    info_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
                (
                    "BACKGROUND",
                    (1, 4),
                    (1, 4),
                    colors.HexColor("#fee2e2") if screening.referable else colors.HexColor("#dcfce7"),
                ),
            ]
        )
    )
    elements.append(info_table)

    # Probability breakdown table
    elements.append(Paragraph("Calibrated Class Probabilities (Grades 0–4)", section_style))
    labels = ["G0 No DR", "G1 Mild NPDR", "G2 Moderate", "G3 Severe", "G4 PDR"]
    probs = list(screening.probs or [0, 0, 0, 0, 0])
    while len(probs) < 5:
        probs.append(0.0)
    prob_table = Table(
        [labels, [f"{float(p) * 100:.1f}%" for p in probs[:5]]],
        colWidths=[3.48 * cm] * 5,
    )
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(prob_table)

    # Clinical Summary & Grounded Advice
    elements.append(Paragraph("Clinical Triage Recommendation", section_style))
    elements.append(Paragraph(_safe_text(active_report.get("summary", "")), body_style))
    elements.append(Spacer(1, 6))
    elements.append(
        Paragraph(
            f"<b>Referral Window:</b> {_safe_text(active_report.get('referral_window', ''))}",
            body_style,
        )
    )
    elements.append(Spacer(1, 6))
    elements.append(Paragraph(_safe_text(active_report.get("severity_explanation", "")), body_style))

    elements.append(Paragraph("Recommended Next Steps & Precautions", section_style))
    for item in active_report.get("precautions", []):
        elements.append(Paragraph(f"&bull; {_safe_text(item)}", body_style))
        elements.append(Spacer(1, 3))

    # Image Quality Gate Metrics
    qm = screening.quality_metrics or {}
    if qm:
        elements.append(Paragraph("Pre-Inference Quality Gate Metrics", section_style))
        q_rows = [
            ["Retina FOV Coverage", "Mean Brightness", "Glare Fraction (Y>248)", "Focus (Laplacian Var)"],
            [
                f"{float(qm.get('retina_coverage', 0)) * 100:.1f}%",
                f"{float(qm.get('mean_brightness', 0)):.1f}",
                f"{float(qm.get('overexposed_frac', 0)) * 100:.1f}%",
                f"{float(qm.get('laplacian_var', 0)):.1f}",
            ],
        ]
        q_table = Table(q_rows, colWidths=[4.35 * cm] * 4)
        q_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(q_table)

    elements.append(Spacer(1, 18))
    disclaimer_box = Table(
        [[Paragraph(f"<b>Medical Disclaimer:</b> {_safe_text(CLINICAL_DISCLAIMER)}", disclaimer_style)]],
        colWidths=[17.4 * cm],
    )
    disclaimer_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
                ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#fca5a5")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(disclaimer_box)

    doc.build(elements)
    return buffer.getvalue()
