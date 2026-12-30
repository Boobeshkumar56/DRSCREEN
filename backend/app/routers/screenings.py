"""Idempotent screening sync and paginated PHC/camp audit listing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.knowledge_base import CLASS_NAMES
from app.models import Screening
from app.push_service import send_referable_push_alerts
from app.rag_service import generate_clinical_report

router = APIRouter(prefix="/api/v1/screenings", tags=["screenings"])


class ScreeningSyncRequest(BaseModel):
    clinic_id: str = Field("PHC-DEFAULT", max_length=64)
    client_id: str = Field(..., min_length=4, max_length=64)
    patient_code: str = Field(..., min_length=2, max_length=64)
    age: int = Field(0, ge=0, le=120)
    diabetes_years: float = Field(0.0, ge=0.0, le=100.0)
    hba1c: float | None = Field(None, ge=2.0, le=25.0)
    eye: Literal["OD", "OS"] = "OD"
    grade: int = Field(..., ge=0, le=4)
    class_name: str | None = None
    probs: List[float] = Field(..., min_length=5, max_length=5)
    confidence: float = Field(..., ge=0.0, le=1.0)
    referable: bool = False
    low_quality_override: bool = False
    quality_metrics: Dict[str, Any] = Field(default_factory=dict)
    inference_ms: float = Field(0.0, ge=0.0)
    captured_at: datetime | None = None
    gradcam_thumbnail_b64: str | None = None
    language: Literal["en", "ta"] = "en"


def _serialize_screening(row: Screening) -> Dict[str, Any]:
    return {
        "screening_id": row.id,
        "client_id": row.client_id,
        "patient_code": row.patient_code,
        "age": row.age,
        "diabetes_years": row.diabetes_years,
        "hba1c": row.hba1c,
        "eye": row.eye,
        "grade": row.grade,
        "class_name": row.class_name,
        "probs": row.probs,
        "confidence": row.confidence,
        "referable": row.referable,
        "low_quality_override": row.low_quality_override,
        "quality_metrics": row.quality_metrics,
        "inference_ms": row.inference_ms,
        "rag_report": row.rag_report,
        "captured_at": row.captured_at.isoformat() if row.captured_at else None,
        "synced_at": row.synced_at.isoformat() if row.synced_at else None,
    }


@router.post("/sync")
def sync_screening(payload: ScreeningSyncRequest, background: BackgroundTasks, db: Session = Depends(get_db)) -> dict:
    class_name = payload.class_name or CLASS_NAMES[payload.grade]
    effective_referable = bool(payload.referable or payload.grade >= 2)
    now = datetime.now(timezone.utc)
    captured_at = payload.captured_at or now

    existing = db.query(Screening).filter(Screening.client_id == payload.client_id).first()
    is_new_record = existing is None

    if existing is None:
        record = Screening(
            client_id=payload.client_id,
            patient_code=payload.patient_code.strip().upper(),
            age=payload.age,
            diabetes_years=payload.diabetes_years,
            hba1c=payload.hba1c,
            eye=payload.eye,
            grade=payload.grade,
            class_name=class_name,
            probs=payload.probs,
            confidence=payload.confidence,
            referable=effective_referable,
            low_quality_override=payload.low_quality_override,
            quality_metrics=payload.quality_metrics,
            inference_ms=payload.inference_ms,
            gradcam_thumbnail_b64=payload.gradcam_thumbnail_b64,
            captured_at=captured_at,
            synced_at=now,
        )
        db.add(record)
    else:
        record = existing
        record.patient_code = payload.patient_code.strip().upper()
        record.age = payload.age
        record.diabetes_years = payload.diabetes_years
        record.hba1c = payload.hba1c
        record.eye = payload.eye
        record.grade = payload.grade
        record.class_name = class_name
        record.probs = payload.probs
        record.confidence = payload.confidence
        record.referable = effective_referable
        record.low_quality_override = payload.low_quality_override
        record.quality_metrics = payload.quality_metrics
        record.inference_ms = payload.inference_ms
        if payload.gradcam_thumbnail_b64 is not None:
            record.gradcam_thumbnail_b64 = payload.gradcam_thumbnail_b64
        record.synced_at = now

    if record.rag_report is None:
        record.rag_report = generate_clinical_report(
            patient_code=record.patient_code,
            age=record.age,
            diabetes_years=record.diabetes_years,
            hba1c=record.hba1c,
            eye=record.eye,
            grade=record.grade,
            confidence=record.confidence,
            referable=record.referable,
            low_quality_override=record.low_quality_override,
            language=payload.language,
        )

    try:
        db.commit()
        db.refresh(record)
    except IntegrityError:
        db.rollback()
        existing_row = db.query(Screening).filter(Screening.client_id == payload.client_id).first()
        if existing_row is None:
            raise
        record = existing_row
        is_new_record = False

    push_delivery_enabled = bool(get_settings().push_enabled)
    notification_eligible = bool(is_new_record and record.referable)

    # Notify subscribed clinics automatically when a new referable DR case syncs.
    if notification_eligible:
        background.add_task(
            send_referable_push_alerts,
            clinic_id=payload.clinic_id.strip() or "PHC-DEFAULT",
            referable=record.referable,
            grade=record.grade,
            language=payload.language,
        )

    return {
        "screening_id": record.id,
        "status": "synced",
        "referable": bool(record.referable),
        "notification_eligible": notification_eligible,
        "push_delivery_enabled": push_delivery_enabled,
        "rag_report": record.rag_report,
    }


@router.get("")
def list_screenings(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> dict:
    total = db.query(func.count(Screening.id)).scalar() or 0
    referable_total = (
        db.query(func.count(Screening.id)).filter(Screening.referable.is_(True)).scalar() or 0
    )

    grade_rows = (
        db.query(Screening.grade, func.count(Screening.id))
        .group_by(Screening.grade)
        .all()
    )
    by_grade = {str(g): 0 for g in range(5)}
    for grade, count in grade_rows:
        by_grade[str(grade)] = int(count)

    rows = (
        db.query(Screening)
        .order_by(Screening.captured_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return {
        "items": [_serialize_screening(r) for r in rows],
        "totals": {
            "total": int(total),
            "referable": int(referable_total),
            "by_grade": by_grade,
        },
    }
