# DRScreen FastAPI Backend

Offline-sync REST backend supporting:
- Idempotent screening record synchronization (`POST /api/v1/screenings/sync`)
- Paginated PHC/camp audit listing (`GET /api/v1/screenings`)
- Grounded Groq RAG clinical reports with deterministic fallback (`POST /api/v1/reports/generate`)
- 1-page ReportLab clinical PDF export (`GET /api/v1/reports/{screening_id}/pdf`)
- VAPID Web Push clinic alerts on first sync of grades 2–4. Register via `POST /api/v1/push/subscribe`. Use `POST /api/v1/push/test` with the same endpoint and keys for a fixed device-only test. The old unrestricted manual broadcast route has been removed.

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
Copy-Item .env.example .env   # Fill GROQ_API_KEY & VAPID keys (optional — falls back cleanly)
uvicorn app.main:app --reload --port 8000
```

### Generate VAPID Keys

```bash
npx --yes web-push generate-vapid-keys
```

Put the Public Key in both `backend/.env` (`VAPID_PUBLIC_KEY`) and `pwa/.env` (`VITE_VAPID_PUBLIC_KEY`).
Keep `GROQ_API_KEY` and `VAPID_PRIVATE_KEY` **strictly** in `backend/.env`.

## Run Tests

```bash
pytest
```
