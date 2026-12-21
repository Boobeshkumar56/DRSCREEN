"""Clinical report generation (Groq RAG + fallback) and 1-page PDF export."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Screening
from app.pdf_service import render_screening_pdf
from app.rag_service import generate_clinical_report

router = APIRouter(prefix="/api/v1/reports", tags=["reports"])


class GenerateReportRequest(BaseModel):
    screening_id: str
    language: Literal["en", "ta"] = "en"


@router.post("/generate")
def generate_report(payload: GenerateReportRequest, db: Session = Depends(get_db)) -> dict:
    screening = db.query(Screening).filter(Screening.id == payload.screening_id).first()
    if screening is None:
        raise HTTPException(status_code=404, detail="Screening record not found.")

    report = generate_clinical_report(
        patient_code=screening.patient_code,
        age=screening.age,
        diabetes_years=screening.diabetes_years,
        hba1c=screening.hba1c,
        eye=screening.eye,
        grade=screening.grade,
        confidence=screening.confidence,
        referable=screening.referable,
        low_quality_override=screening.low_quality_override,
        language=payload.language,
    )

    screening.rag_report = report
    db.commit()
    return report


@router.get("/{screening_id}/pdf")
def download_report_pdf(screening_id: str, db: Session = Depends(get_db)) -> Response:
    screening = db.query(Screening).filter(Screening.id == screening_id).first()
    if screening is None:
        raise HTTPException(status_code=404, detail="Screening record not found.")

    pdf_bytes = render_screening_pdf(screening)
    filename = f"drscreen_{screening.patient_code}_{screening.eye}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
