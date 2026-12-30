# DRScreen

DRScreen is a research prototype for diabetic retinopathy screening and referral support. **It is not a diagnosis tool.** The recorded evaluations do not establish clinical safety, accuracy on new populations or readiness for patient care. Run locally with non-patient data. The API lacks user authentication and clinic access controls.

## Setup

Use separate PowerShell terminals from the repository root. This checkout was verified with Python 3.12.10, Node.js 24.10.0 and npm 11.6.1. The PWA includes the FP16 model. No training, dataset download or API key is needed for basic local operation.

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In the other terminal, use the lockfile and build the production app. For a new checkout, use a free port. Do not start a second preview on the demo port or overwrite a running deployment.

```powershell
cd pwa
npm.cmd ci
npm.cmd run build
npm.cmd run preview -- --host 127.0.0.1 --port 4174 --strictPort
```

Open [the preview](http://127.0.0.1:4174/) and check [health](http://127.0.0.1:4174/health). The blank backend URL uses the same-origin proxy. Wait for model readiness and service worker activation before checking offline reload. Use HTTPS on phones. Use `npm.cmd run dev` for UI development.

Existing environment files must remain local. Optional Groq and Web Push setup is described in [backend/README.md](backend/README.md). Preserve existing VAPID keys. Only the public key belongs in the PWA. Rebuild after changing public build variables. Never include secrets, local databases or identifiable material in a paper package.

## Test

Run in a fresh checkout or a separate output directory when the demo is live. The default Playwright configuration starts a temporary preview on port 4173. The mobile test uses Chromium. The full suite also needs installed Chrome for its notification test.

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
cd ../pwa
npm.cmd run typecheck
npm.cmd test
npm.cmd run build
npx.cmd playwright install chromium
npx.cmd playwright test tests/mobile-e2e.spec.ts
```

See [paper evidence](paper_package/README.md), [recorded verification](paper_package/tests.md), [physical test notes](phone_test.md) and [Phase 1 documentation](ml/README.md). Saved validation metrics and device functionality checks answer different questions.
