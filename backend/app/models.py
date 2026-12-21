"""ORM models for synced screenings and Web Push clinic subscriptions."""

from datetime import datetime, timezone
import uuid

from sqlalchemy import Boolean, DateTime, Float, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


class Screening(Base):
    __tablename__ = "screenings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    client_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    patient_code: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    age: Mapped[int] = mapped_column(Integer, default=0)
    diabetes_years: Mapped[float] = mapped_column(Float, default=0.0)
    hba1c: Mapped[float | None] = mapped_column(Float, nullable=True)
    eye: Mapped[str] = mapped_column(String(4), nullable=False)  # OD or OS

    grade: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    class_name: Mapped[str] = mapped_column(String(64), nullable=False)
    probs: Mapped[list] = mapped_column(JSON, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    referable: Mapped[bool] = mapped_column(Boolean, index=True, default=False)
    low_quality_override: Mapped[bool] = mapped_column(Boolean, default=False)
    quality_metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    inference_ms: Mapped[float] = mapped_column(Float, default=0.0)
    gradcam_thumbnail_b64: Mapped[str | None] = mapped_column(Text, nullable=True)

    rag_report: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    synced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class PushSubscription(Base):
    __tablename__ = "push_subscriptions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    endpoint: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    p256dh: Mapped[str] = mapped_column(Text, nullable=False)
    auth: Mapped[str] = mapped_column(Text, nullable=False)
    clinic_id: Mapped[str] = mapped_column(String(64), index=True, default="PHC-DEFAULT")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
