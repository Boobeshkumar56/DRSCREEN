"""Web Push subscription management and Referable DR notification trigger."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.knowledge_base import CLASS_NAMES
from app.models import PushSubscription, Screening
from app.push_service import send_referable_push_alerts

router = APIRouter(prefix="/api/v1/push", tags=["push"])


class PushKeys(BaseModel):
    p256dh: str = Field(..., min_length=1)
    auth: str = Field(..., min_length=1)


class PushSubscribeRequest(BaseModel):
    endpoint: str = Field(..., min_length=1)
    keys: PushKeys
    clinic_id: str = "PHC-DEFAULT"


class NotifyReferableRequest(BaseModel):
    screening_id: str | None = None
    patient_code: str | None = None
    grade: int | None = Field(None, ge=0, le=4)
    clinic_id: str | None = None


@router.post("/subscribe")
def subscribe_push(payload: PushSubscribeRequest, db: Session = Depends(get_db)) -> dict:
    existing = (
        db.query(PushSubscription)
        .filter(PushSubscription.endpoint == payload.endpoint)
        .first()
    )
    if existing is None:
        sub = PushSubscription(
            endpoint=payload.endpoint,
            p256dh=payload.keys.p256dh,
            auth=payload.keys.auth,
            clinic_id=payload.clinic_id.strip() or "PHC-DEFAULT",
        )
        db.add(sub)
    else:
        existing.p256dh = payload.keys.p256dh
        existing.auth = payload.keys.auth
        existing.clinic_id = payload.clinic_id.strip() or "PHC-DEFAULT"

    db.commit()
    return {"subscribed": True}


@router.post("/notify-referable")
def notify_referable(payload: NotifyReferableRequest, db: Session = Depends(get_db)) -> dict:
    patient_code = payload.patient_code or "TEST-CASE"
    grade = payload.grade if payload.grade is not None else 2

    if payload.screening_id:
        screening = db.query(Screening).filter(Screening.id == payload.screening_id).first()
        if screening is None:
            raise HTTPException(status_code=404, detail="Screening record not found.")
        patient_code = screening.patient_code
        grade = screening.grade

    class_name = CLASS_NAMES.get(grade, f"Grade {grade}")
    sent, failed = send_referable_push_alerts(
        db,
        patient_code=patient_code,
        grade=grade,
        class_name=class_name,
        clinic_id=payload.clinic_id,
    )
    return {"sent": sent, "failed": failed}
