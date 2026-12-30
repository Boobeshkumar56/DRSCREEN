"""FastAPI integration tests covering health, sync, fallback RAG report, PDF, and Web Push."""

import os
import tempfile
from pathlib import Path
import uuid

# Force an isolated SQLite DB and deterministic fallback mode during pytest.
_test_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["DATABASE_URL"] = "sqlite:///" + (Path(_test_dir.name) / "test.db").as_posix()
os.environ["GROQ_API_KEY"] = ""
os.environ["VAPID_PUBLIC_KEY"] = ""
os.environ["VAPID_PRIVATE_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.database import Base, engine  # noqa: E402
from app.main import app  # noqa: E402

get_settings.cache_clear()
Base.metadata.create_all(bind=engine)


def _sample_sync_payload(client_id: str | None = None, grade: int = 2, referable: bool | None = None) -> dict:
    is_ref = (grade >= 2) if referable is None else referable
    return {
        "client_id": client_id or str(uuid.uuid4()),
        "patient_code": "SYNTHETIC-TEST-0042",
        "age": 56,
        "diabetes_years": 9.5,
        "hba1c": 8.1,
        "eye": "OD",
        "grade": grade,
        "class_name": "Moderate NPDR" if grade == 2 else ("Mild NPDR" if grade == 1 else "No DR"),
        "probs": [0.05, 0.12, 0.63, 0.15, 0.05] if grade == 2 else [0.85, 0.1, 0.03, 0.01, 0.01],
        "confidence": 0.63 if grade == 2 else 0.85,
        "referable": is_ref,
        "low_quality_override": False,
        "quality_metrics": {
            "retina_coverage": 0.68,
            "mean_brightness": 118.4,
            "overexposed_frac": 0.01,
            "laplacian_var": 94.2,
        },
        "inference_ms": 24.6,
        "language": "en",
    }


def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["rag_provider"] == "template_fallback"
        assert body["push_enabled"] is False


def test_sync_idempotency_and_listing():
    cid = str(uuid.uuid4())
    with TestClient(app) as client:
        first = client.post("/api/v1/screenings/sync", json=_sample_sync_payload(client_id=cid))
        assert first.status_code == 200
        body1 = first.json()
        assert body1["status"] == "synced"
        assert body1["rag_report"]["source"] == "template_fallback"
        sid = body1["screening_id"]

        # Re-sync same client_id must return same screening_id (idempotent upsert)
        second = client.post("/api/v1/screenings/sync", json=_sample_sync_payload(client_id=cid))
        assert second.status_code == 200
        assert second.json()["screening_id"] == sid

        listing = client.get("/api/v1/screenings")
        assert listing.status_code == 200
        data = listing.json()
        assert data["totals"]["total"] >= 1
        assert any(item["screening_id"] == sid for item in data["items"])


def test_generate_report_fallback_en_and_ta():
    with TestClient(app) as client:
        sync_res = client.post("/api/v1/screenings/sync", json=_sample_sync_payload(grade=3))
        sid = sync_res.json()["screening_id"]

        en_res = client.post(
            "/api/v1/reports/generate", json={"screening_id": sid, "language": "en"}
        )
        assert en_res.status_code == 200
        en_body = en_res.json()
        assert en_body["source"] == "template_fallback"
        assert "1–2 weeks" in en_body["referral_window"]
        assert len(en_body["precautions"]) >= 3

        ta_res = client.post(
            "/api/v1/reports/generate", json={"screening_id": sid, "language": "ta"}
        )
        assert ta_res.status_code == 200
        ta_body = ta_res.json()
        assert ta_body["source"] == "template_fallback"
        assert "1–2" in ta_body["referral_window"]


def test_pdf_download():
    with TestClient(app) as client:
        sync_res = client.post("/api/v1/screenings/sync", json=_sample_sync_payload(grade=2))
        sid = sync_res.json()["screening_id"]

        pdf_res = client.get(f"/api/v1/reports/{sid}/pdf")
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content.startswith(b"%PDF")


def test_synthetic_device_and_referral_push(monkeypatch):
    """Use real VAPID signing/encryption. No network or production database."""
    from base64 import urlsafe_b64encode
    import json
    import requests
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from app.database import SessionLocal
    from app.models import PushSubscription, Screening
    from app import push_service

    def encode(value):
        return urlsafe_b64encode(value).decode().rstrip("=")

    def public(key):
        return encode(key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint))

    signer = ec.generate_private_key(ec.SECP256R1())
    settings = get_settings()
    monkeypatch.setattr(settings, "vapid_public_key", public(signer))
    monkeypatch.setattr(settings, "vapid_private_key",
                        encode(signer.private_numbers().private_value.to_bytes(32, "big")))
    device = {
        "endpoint": "https://web.push.apple.com/SYNTHETIC-TEST-ONLY",
        "keys": {"p256dh": public(ec.generate_private_key(ec.SECP256R1())),
                 "auth": encode(os.urandom(16))},
        "clinic_id": "SYNTHETIC-TEST",
    }
    sent = []
    payloads = []
    real_push = push_service.webpush

    def capture(**kwargs):
        payloads.append(json.loads(kwargs["data"]))
        return real_push(**kwargs)

    def transport(self, request, **kwargs):
        assert request.url == device["endpoint"]
        assert request.headers["Authorization"].startswith("vapid ")
        assert request.headers["Content-Encoding"] == "aes128gcm"
        assert b"DRScreen" not in request.body
        sent.append(request.url)
        response = requests.Response()
        response.status_code = 201
        response._content = b""
        return response

    monkeypatch.setattr(push_service, "webpush", capture)
    monkeypatch.setattr(requests.Session, "send", transport)
    with TestClient(app) as client:
        subscribe = "/api/v1/push/subscribe"
        test_url = "/api/v1/push/test"
        assert client.post(subscribe, json={**device, "endpoint": "http://localhost/"}).status_code == 422
        for _ in range(2):
            assert client.post(subscribe, json=device).json() == {"subscribed": True}
        other = {**device, "endpoint": "https://fcm.googleapis.com/fcm/send/SYNTHETIC",
                 "clinic_id": "OTHER-TEST"}
        assert client.post(subscribe, json=other).status_code == 200
        with SessionLocal() as db:
            assert db.query(PushSubscription).count() == 2
            before = db.query(Screening).count()
        mismatch = {**device, "keys": {**device["keys"], "auth": encode(os.urandom(16))}}
        assert client.post(test_url, json=mismatch).status_code == 404
        assert client.post(test_url, json=device).json() == {"accepted": True}
        assert client.post(test_url, json=device).status_code == 429
        assert len(sent) == 1 and "TEST" in payloads[0]["title"]
        with SessionLocal() as db:
            assert db.query(Screening).count() == before

        for grade in range(5):
            sample = _sample_sync_payload(grade=grade)
            sample.update(clinic_id=device["clinic_id"], patient_code=f"SYNTHETIC-TEST-G{grade}")
            previous = len(sent)
            for idx in range(2):
                res = client.post("/api/v1/screenings/sync", json=sample)
                assert res.status_code == 200
                body = res.json()
                expected_ref = grade >= 2
                assert body["referable"] is expected_ref
                assert body["notification_eligible"] is (idx == 0 and expected_ref)
                assert body["push_delivery_enabled"] is True
            assert len(sent) - previous == int(grade >= 2)

        # Unified contract: score-only referable (grade=1, referable=True) MUST trigger 1 push, 0 on duplicate
        score_only = _sample_sync_payload(grade=1, referable=True)
        score_only.update(
            clinic_id=device["clinic_id"],
            patient_code="SYNTHETIC-SCORE-ONLY",
            probs=[0.08, 0.40, 0.30, 0.15, 0.07],
            confidence=0.40,
        )
        prev = len(sent)
        r1 = client.post("/api/v1/screenings/sync", json=score_only)
        r2 = client.post("/api/v1/screenings/sync", json=score_only)
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.json()["notification_eligible"] is True
        assert r2.json()["notification_eligible"] is False
        assert "Precautionary Referable Flag" in r1.json()["rag_report"]["referral_window"]
        assert len(sent) - prev == 1

        # Unified contract: conflicting grade=2 with referable=False normalizes to referable=True & pushes once
        grade2_low = _sample_sync_payload(grade=2, referable=False)
        grade2_low.update(
            clinic_id=device["clinic_id"],
            patient_code="SYNTHETIC-G2-UNION",
            probs=[0.24, 0.31, 0.35, 0.07, 0.03],
            confidence=0.35,
        )
        prev = len(sent)
        g1 = client.post("/api/v1/screenings/sync", json=grade2_low)
        g2 = client.post("/api/v1/screenings/sync", json=grade2_low)
        assert g1.status_code == 200 and g2.status_code == 200
        assert g1.json()["referable"] is True
        assert g1.json()["notification_eligible"] is True
        assert g2.json()["notification_eligible"] is False
        assert len(sent) - prev == 1

        assert len(sent) == 6
        assert all("SYNTHETIC" not in json.dumps(p) for p in payloads)


def test_notification_eligibility_distinguished_from_push_delivery():
    """Verify notification_eligible=True even when push_delivery_enabled=False (no VAPID keys)."""
    with TestClient(app) as client:
        score_only = _sample_sync_payload(grade=1, referable=True)
        score_only.update(patient_code="SYNTHETIC-ELIG-ONLY", probs=[0.1, 0.4, 0.3, 0.1, 0.1])
        first = client.post("/api/v1/screenings/sync", json=score_only)
        dup = client.post("/api/v1/screenings/sync", json=score_only)
        assert first.status_code == 200 and dup.status_code == 200
        b1, b2 = first.json(), dup.json()
        assert b1["referable"] is True
        assert b1["notification_eligible"] is True
        assert b1["push_delivery_enabled"] is False
        assert b2["notification_eligible"] is False
        assert "Precautionary Referable Flag" in b1["rag_report"]["referral_window"]


def test_groq_grounded_prompt_respects_referable_override(monkeypatch):
    """When Groq is configured, score-only grade<2 cases pass referable urgency to Groq prompt."""
    import json as pyjson
    import openai

    captured = {}

    class DummyChoice:
        class Msg:
            content = pyjson.dumps({
                "summary": "Score-only referable DR.",
                "severity_explanation": "Borderline sum exceeds threshold.",
                "precautions": ["See ophthalmologist", "Control HbA1c", "Monitor vision"],
                "referral_window": "Ophthalmologist review within 4–6 weeks",
            })
        message = Msg()

    class DummyCompletion:
        choices = [DummyChoice()]

    class DummyCompletions:
        def create(self, **kwargs):
            captured["payload"] = kwargs
            return DummyCompletion()

    class DummyChat:
        completions = DummyCompletions()

    class DummyOpenAI:
        def __init__(self, **kwargs):
            self.chat = DummyChat()

    settings = get_settings()
    monkeypatch.setattr(settings, "groq_api_key", "gsk-synthetic-test")
    monkeypatch.setattr(openai, "OpenAI", DummyOpenAI)

    from app import rag_service

    res = rag_service.generate_clinical_report(
        patient_code="SYNTH-GROQ",
        age=55,
        diabetes_years=10.0,
        hba1c=7.5,
        eye="OD",
        grade=1,
        confidence=0.40,
        referable=True,
        low_quality_override=False,
        language="en",
    )
    assert res["source"] == "groq_rag"
    user_msg = pyjson.loads(captured["payload"]["messages"][1]["content"])
    assert user_msg["patient_context"]["referable_dr"] is True
    assert user_msg["grounded_protocol"]["urgency"] == "referable"
    assert "Precautionary Referable Flag" in user_msg["grounded_protocol"]["required_referral_window"]
