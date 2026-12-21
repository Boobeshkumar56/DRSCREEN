"""FastAPI integration tests covering health, sync, fallback RAG report, PDF, and Web Push."""

import os
import uuid

# Force an isolated SQLite DB and deterministic fallback mode during pytest.
os.environ["DATABASE_URL"] = "sqlite:///./test_drscreen.db"
os.environ["GROQ_API_KEY"] = ""
os.environ["VAPID_PUBLIC_KEY"] = ""
os.environ["VAPID_PRIVATE_KEY"] = ""

from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.database import Base, engine  # noqa: E402
from app.main import app  # noqa: E402

get_settings.cache_clear()
Base.metadata.drop_all(bind=engine)
Base.metadata.create_all(bind=engine)


def _sample_sync_payload(client_id: str | None = None, grade: int = 2) -> dict:
    return {
        "client_id": client_id or str(uuid.uuid4()),
        "patient_code": "PHC-2026-0042",
        "age": 56,
        "diabetes_years": 9.5,
        "hba1c": 8.1,
        "eye": "OD",
        "grade": grade,
        "class_name": "Moderate NPDR" if grade == 2 else "No DR",
        "probs": [0.05, 0.12, 0.63, 0.15, 0.05] if grade == 2 else [0.85, 0.1, 0.03, 0.01, 0.01],
        "confidence": 0.63 if grade == 2 else 0.85,
        "referable": grade >= 2,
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


def test_push_subscribe_and_notify():
    with TestClient(app) as client:
        sub_res = client.post(
            "/api/v1/push/subscribe",
            json={
                "endpoint": "https://fcm.googleapis.com/fcm/send/example-token",
                "keys": {"p256dh": "dummy-p256dh-key", "auth": "dummy-auth-key"},
                "clinic_id": "PHC-TEST",
            },
        )
        assert sub_res.status_code == 200
        assert sub_res.json() == {"subscribed": True}

        notify_res = client.post(
            "/api/v1/push/notify-referable",
            json={"patient_code": "PHC-2026-0042", "grade": 4, "clinic_id": "PHC-TEST"},
        )
        assert notify_res.status_code == 200
        assert notify_res.json() == {"sent": 0, "failed": 0}
