"""Register browser subscriptions and send a fixed test only to the caller."""
from base64 import urlsafe_b64decode
from secrets import compare_digest
from threading import Lock
from time import monotonic
from typing import Literal

from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models import PushSubscription
from app.push_service import deliver, supported_endpoint

router = APIRouter(prefix="/api/v1/push", tags=["push"])
_recent: dict[str, float] = {}
_lock = Lock()


class PushKeys(BaseModel):
    p256dh: str = Field(pattern=r"^[A-Za-z0-9_-]{87}$")
    auth: str = Field(pattern=r"^[A-Za-z0-9_-]{22}$")


class Device(BaseModel):
    endpoint: str = Field(max_length=4096)
    keys: PushKeys


class PushSubscribeRequest(Device):
    clinic_id: str = Field("PHC-DEFAULT", max_length=64)


class TestRequest(Device):
    language: Literal["en", "ta"] = "en"


def matches(sub: PushSubscription, device: Device) -> bool:
    return compare_digest(sub.auth, device.keys.auth) and compare_digest(sub.p256dh, device.keys.p256dh)


@router.post("/subscribe")
def subscribe_push(payload: PushSubscribeRequest, db: Session = Depends(get_db)) -> dict:
    if not supported_endpoint(payload.endpoint):
        raise HTTPException(422, "Unsupported push service.")
    try:
        ec.EllipticCurvePublicKey.from_encoded_point(
            ec.SECP256R1(), urlsafe_b64decode(payload.keys.p256dh + "=")
        )
    except ValueError:
        raise HTTPException(422, "Invalid subscription key.") from None
    if not get_settings().push_enabled:
        raise HTTPException(503, "Web Push unavailable.")
    sub = db.query(PushSubscription).filter_by(endpoint=payload.endpoint).first()
    if sub is None:
        sub = PushSubscription(endpoint=payload.endpoint, **payload.keys.model_dump())
        db.add(sub)
    elif not matches(sub, payload):
        raise HTTPException(409, "Subscription does not match this device.")
    sub.clinic_id = payload.clinic_id.strip() or "PHC-DEFAULT"
    db.commit()
    return {"subscribed": True}


@router.post("/test")
def test_device(payload: TestRequest, db: Session = Depends(get_db)) -> dict:
    sub = db.query(PushSubscription).filter_by(endpoint=payload.endpoint).first()
    if not sub or not matches(sub, payload):
        raise HTTPException(404, "Enable notifications on this device first.")
    with _lock:
        now = monotonic()
        for key in list(_recent):
            if _recent[key] <= now:
                del _recent[key]
        if sub.id in _recent:
            raise HTTPException(429, "Wait 30 seconds before retrying.")
        _recent[sub.id] = now + 30
    tamil = payload.language == "ta"
    accepted = deliver(db, sub, {
        "title": "DRScreen — TEST",
        "body": "சோதனை அறிவிப்பு மட்டும். நோயாளர் முடிவு அல்ல." if tamil else
                "Test notification only. No patient screening or result.",
        "tag": "drscreen-device-test", "url": "/",
    })
    if not accepted:
        raise HTTPException(502, "Push service did not accept the test.")
    return {"accepted": True}
