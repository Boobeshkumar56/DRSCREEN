"""Device-specific test messages and clinic-scoped Web Push alerts."""
import json
import logging
from urllib.parse import urlsplit

from pywebpush import WebPushException, webpush
from requests import Session as HttpSession
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import PushSubscription
from app.database import SessionLocal

logger = logging.getLogger(__name__)


def supported_endpoint(endpoint: str) -> bool:
    # Only send to known browser push services, including for previously stored rows.
    try:
        url = urlsplit(endpoint)
    except ValueError:
        return False
    return (
        url.scheme == "https" and len(url.path) > 1 and not url.fragment
        and url.netloc in {
            "web.push.apple.com", "fcm.googleapis.com", "updates.push.services.mozilla.com",
            "push.services.mozilla.com",
        }
    )


class PushSession(HttpSession):
    def post(self, url, **kwargs):
        kwargs["allow_redirects"] = False
        return super().post(url, **kwargs)


def deliver(db: Session, sub: PushSubscription, payload: dict) -> bool:
    settings = get_settings()
    if not settings.push_enabled or not supported_endpoint(sub.endpoint):
        return False
    try:
        with PushSession() as session:
            response = webpush(
                subscription_info={
                    "endpoint": sub.endpoint,
                    "keys": {"p256dh": sub.p256dh, "auth": sub.auth},
                },
                data=json.dumps(payload),
                vapid_private_key=settings.vapid_private_key,
                # pywebpush adds provider-specific audience and expiry in place.
                vapid_claims={"sub": settings.vapid_subject},
                timeout=8, ttl=300, requests_session=session,
            )
        return response.status_code in (200, 201, 202)
    except WebPushException as exc:
        status = exc.response.status_code if exc.response is not None else None
        logger.warning("Push provider rejected request (status %s)", status)
        if status in (404, 410):
            db.delete(sub)
            db.commit()
    except Exception as exc:
        # Exception text can contain endpoint tokens. Never log it.
        logger.warning("Push delivery failed (%s)", type(exc).__name__)
    return False


def send_referable_push_alerts(
    *, grade: int, clinic_id: str, referable: bool | None = None, language: str = "en",
) -> tuple[int, int]:
    is_referable = (grade >= 2) if referable is None else bool(referable or grade >= 2)
    if not is_referable or not get_settings().push_enabled:
        return 0, 0
    # Leave identifiers and clinical details inside the app, off lock screens.
    tamil = language == "ta"
    payload = {
        "title": "DRScreen — பரிந்துரை அறிவிப்பு" if tamil else "DRScreen — Referral alert",
        "body": "விவரங்களுக்கு DRScreen செயலியைத் திறக்கவும்." if tamil else "Open DRScreen to review a new referral.",
        "url": "/",
    }
    with SessionLocal() as db:
        subscriptions = db.query(PushSubscription).filter_by(clinic_id=clinic_id).all()
        sent = sum(deliver(db, sub, payload) for sub in subscriptions)
        return sent, len(subscriptions) - sent
