"""VAPID Web Push notification service powered by pywebpush."""

from __future__ import annotations

import json
import logging
from typing import Dict, Tuple

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import PushSubscription

logger = logging.getLogger(__name__)


def send_referable_push_alerts(
    db: Session,
    *,
    patient_code: str,
    grade: int,
    class_name: str,
    clinic_id: str | None = None,
) -> Tuple[int, int]:
    """Dispatches VAPID Web Push alerts to subscribed clinics for Referable DR cases.

    Returns (sent_count, failed_count).
    """
    settings = get_settings()
    if not settings.push_enabled:
        logger.info("VAPID keys not configured; skipping Web Push dispatch.")
        return (0, 0)

    query = db.query(PushSubscription)
    if clinic_id:
        query = query.filter(PushSubscription.clinic_id == clinic_id)
    subscriptions = query.all()

    if not subscriptions:
        return (0, 0)

    payload = json.dumps(
        {
            "title": f"DRScreen — Referable DR ({class_name})",
            "body": (
                f"Patient {patient_code} flagged as Grade {grade} ({class_name}). "
                "Timely ophthalmology referral required."
            ),
            "patient_code": patient_code,
            "grade": grade,
            "tag": f"drscreen-referable-{patient_code}",
            "url": "/",
        }
    )

    sent = 0
    failed = 0
    stale_ids: list[str] = []

    try:
        from pywebpush import WebPushException, webpush
    except ImportError:
        logger.warning("pywebpush not installed; skipping Web Push dispatch.")
        return (0, len(subscriptions))

    vapid_claims: Dict[str, str] = {"sub": settings.vapid_subject}

    for sub in subscriptions:
        try:
            webpush(
                subscription_info={
                    "endpoint": sub.endpoint,
                    "keys": {"p256dh": sub.p256dh, "auth": sub.auth},
                },
                data=payload,
                vapid_private_key=settings.vapid_private_key,
                vapid_claims=vapid_claims,
            )
            sent += 1
        except WebPushException as exc:
            failed += 1
            logger.warning("Web Push failed for %s: %s", sub.id, exc)
            if exc.response is not None and exc.response.status_code in (404, 410):
                stale_ids.append(sub.id)
        except Exception as exc:
            failed += 1
            logger.warning("Unexpected Web Push error for %s: %s", sub.id, exc)

    if stale_ids:
        db.query(PushSubscription).filter(PushSubscription.id.in_(stale_ids)).delete(
            synchronize_session=False
        )
        db.commit()

    return (sent, failed)
