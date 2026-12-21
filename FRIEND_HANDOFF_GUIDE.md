# DRScreen — End-to-End Handoff Guide (GitHub, Skills, Prompts & Integration)

This guide covers everything from pushing the Phase 1 ML bundle to GitHub, to giving your friend clean copy-paste prompts, exact skills/packages, `.env` templates, and Git workflows so he can build `pwa/` + `backend/` independently and merge smoothly without friction.

---

## Part 1 — Your Steps First (Push `main` to GitHub)

Before your friend clones the repository, put your downloaded Colab outputs into `ml/` and push to GitHub:

1. **Copy Colab Outputs Into Your Local Repo:**
   * Download `export_bundle/` and `results/` from Google Drive (`MyDrive/DRScreen/ml/`) into `/home/boobesh/projects/FInal_year/ml/`.
   * Confirm `/home/boobesh/projects/FInal_year/ml/export_bundle/` contains:
     * `drscreen_student_fp32.onnx` (and `drscreen_student_fp16.onnx` / `drscreen_student_int8.onnx`)
     * `head_weights.json`
     * `model_metadata.json`
     * `onnx_benchmark.csv`
   * **Locked recommendation from Run #2:** Use **`drscreen_student_fp16.onnx`** (`5.71 MB`, `18.61 ms` CPU mean, `QWK = 0.9222`, `Ref-Sens = 95.64%`, `99.73%` top-1 match vs FP32). All files are well below GitHub's 100 MB limit.

2. **Initialize Git & Push Safely (Run inside `/home/boobesh/projects/FInal_year`):**
   ```bash
   cd /home/boobesh/projects/FInal_year
   git init -b main
   git status
   ```
   **Verify `git status` does NOT show `creds.txt`, `drive-download-*.zip`, or `ml/checkpoints/`.** (Our `.gitignore` already excludes them.)
   ```bash
   git add .
   git commit -m "Phase 1: Distilled DRScreen ML pipeline, IEEE benchmarks & ONNX bundle"
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
   git push -u origin main
   ```
   *(Add your friend as a Collaborator on GitHub: **Repo → Settings → Collaborators → Add people**.)*

---

## Part 2 — Your Friend's Setup (Clone, Branch & Tools)

Send your friend the GitHub repo URL. Tell him to run these exact commands once:

```bash
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
cd <YOUR_REPO_NAME>
git checkout -b feat/pwa-backend
```

### Folder Ownership Rule (Zero Merge Conflicts)
* **You own:** `ml/`
* **Your friend owns:** `pwa/` and `backend/`
* **Shared docs (read-only for friend):** `PWA_BACKEND_INTEGRATION_SPEC.md`, `FRIEND_HANDOFF_GUIDE.md`

### Prerequisites on Your Friend's Machine
* **Node.js** `>= 20` and `npm`
* **Python** `>= 3.10`
* **Free Groq API Key:** Sign up at `https://console.groq.com` → **API Keys → Create API Key** (free tier).
* **VAPID Keys (for Web Push Notifications):** Generated once via Python (`py-vapid` / `cryptography`) or `npx web-push generate-vapid-keys`.

### Skills to Use (If Your Friend Uses an AI Coding Agent)
* **Mandatory Frontend Skill (Antigravity):** Activate **`modern-web-guidance`** before writing any HTML/CSS/PWA components so responsive mobile layouts, camera inputs, and modern CSS states follow current web standards.
* **Required Context File:** Always attach or instruct the AI agent to read **`PWA_BACKEND_INTEGRATION_SPEC.md`** first before generating code.
* **Core Libraries to Use:**
  * **PWA (`pwa/`):** `react`, `react-dom`, `typescript`, `vite`, `tailwindcss`, `vite-plugin-pwa`, `workbox-window`, `dexie`, `onnxruntime-web`, `lucide-react`
  * **Backend (`backend/`):** `fastapi`, `uvicorn[standard]`, `sqlalchemy`, `aiosqlite`, `pydantic-settings`, `openai` (pointing to Groq), `reportlab`, `pywebpush`, `python-multipart`

---

## Part 3 — Copy-Paste Prompts for Your Friend (Run in Order)

Have your friend run these **5 clean, modular prompts** one by one inside the cloned repo root.

### Prompt 1 — Scaffold `pwa/` + Self-Hosted ONNX WASM + Workbox Service Worker
```text
Read PWA_BACKEND_INTEGRATION_SPEC.md carefully before starting.
If the modern-web-guidance skill is available, load and follow it for all HTML/CSS/PWA UI work.

Task: Create the offline-first PWA scaffold in `pwa/` using React 18, TypeScript, Vite, Tailwind CSS, `vite-plugin-pwa` (injectManifest strategy), `dexie`, `onnxruntime-web`, and `lucide-react`.

Requirements:
1. Inspect `ml/export_bundle/onnx_benchmark.csv` and copy the best-performing ONNX model (smallest model with QWK >= 0.90 and top1_match_vs_fp32 >= 0.98; fallback to drscreen_student_fp32.onnx) along with `head_weights.json` and `model_metadata.json` into `pwa/public/models/`.
2. Add a postinstall/setup script in `pwa/package.json` that copies all `.wasm` and `.mjs` runtime files from `node_modules/onnxruntime-web/dist/` into `pwa/public/ort/` so inference works 100% offline with zero CDN requests.
3. Configure `pwa/src/sw.ts` with Workbox precaching for all app shell assets, `/models/*`, and `/ort/*`, plus `push` and `notificationclick` listeners for Web Push triage alerts.
4. Create `pwa/manifest.webmanifest` (or vite-plugin-pwa manifest config) with standalone mobile display, theme colors, and icons, plus `pwa/.env.example` (`VITE_API_BASE_URL`, `VITE_VAPID_PUBLIC_KEY`, `VITE_ONNX_MODEL_FILE`).
5. Create a clean `pwa/capacitor.config.ts` placeholder for future Android APK packaging.
Verify `npm run build` completes with zero TypeScript or bundler errors.
```

### Prompt 2 — Exact Quality Gate, Ben Graham Preprocessing, ONNX Runner & Zero-Backprop Grad-CAM
```text
Read Sections 1 and 2 of PWA_BACKEND_INTEGRATION_SPEC.md and cross-check against `ml/src/preprocessing.py` and `ml/src/gradcam.py` so browser math matches Python 1:1.

Task: Implement the client-side ML & XAI modules inside `pwa/src/ml/`:
1. `qualityGate.ts`: Downscale image to 224x224 on an offscreen Canvas, compute luminance `Y = 0.299*R + 0.587*G + 0.114*B`, and check:
   - `retinaCoverage` (`Y > 12`) >= threshold from `model_metadata.json` (0.30)
   - `meanBrightness` inside retina mask in [25, 230] and `overexposedFrac` (`Y > 248`) <= 0.35
   - 3x3 discrete Laplacian variance >= 35.0
   Return structured pass/fail, numeric metrics, and human-readable retake tips.
2. `preprocess.ts`: Border crop (`Y > 7` bounding box), symmetric black square pad, resize to 224x224, exact separable 1D Gaussian blur (`sigma = 10.0`) + Ben Graham local contrast enhancement `clamp(round(4*orig - 4*blur + 128), 0, 255)`, and ImageNet-normalized NCHW `Float32Array(150528)`. Return both the Float32Array tensor and the preprocessed 224x224 ImageData (used as base for Grad-CAM overlay).
3. `onnxRunner.ts`: Load `model_metadata.json` and `head_weights.json`, initialize a singleton `onnxruntime-web` InferenceSession with `ort.env.wasm.wasmPaths = '/ort/'` and `ort.env.wasm.numThreads = 1` (preventing SharedArrayBuffer errors), run inference with input `"image"` (`[1,3,224,224]`), divide `"logits"` by `metadata.temperature`, compute softmax probabilities, `referableScore = probs[2]+probs[3]+probs[4]`, `isReferable = predGrade >= 2 || referableScore >= 0.5`, and return `{ predGrade, className, probs, confidence, isReferable, convFeatures, inferenceMs }`.
4. `gradcam.ts`: Compute zero-backprop CAM `[7, 7]` using `convFeatures [1,960,7,7]` and `head_weights.weights[predGrade]`, ReLU + max-normalize to `[0, 1]`, bilinearly upscale to 224x224, apply JET colormap, and blend onto the preprocessed retina image with configurable `alpha`.
Write a small Vitest unit test or dev diagnostic check verifying tensor shapes, softmax temperature scaling, and Grad-CAM output range `[0, 1]`.
```

### Prompt 3 — Offline-First Clinical PWA Screens & IndexedDB Queue
```text
Read Section 3 of PWA_BACKEND_INTEGRATION_SPEC.md. Follow modern-web-guidance for mobile-first touch UX, accessibility, and clean visual hierarchy.

Task: Build the Dexie IndexedDB layer, offline deterministic report fallback, and all PWA UI screens in `pwa/src/`:
1. `src/db/dexie.ts`: Store `ScreeningRecord` (`clientId` UUID, `patientCode`, `age`, `diabetesYears`, `eye` OD/OS, `hba1c`, `grade`, `className`, `probs`, `confidence`, `isReferable`, `qualityMetrics`, `inferenceMs`, `preprocessedImageDataUrl`, `gradcamImageDataUrl`, `offlineReport`, `ragReport`, `syncStatus` `'pending'|'synced'`, `createdAt`).
2. `src/db/offlineReport.ts`: Deterministic structured triage report generator matching KG Hospital severity management protocols (Grades 0-4) with English and Tamil (`ta`) summary toggle.
3. `src/services/syncClient.ts` & `src/services/pushClient.ts`: Auto-sync pending records to FastAPI when online, trigger local Service Worker notification immediately on offline Referable DR detection, and register VAPID PushSubscription.
4. Pages & Navigation (mobile bottom nav):
   - Top persistent clinical disclaimer banner ("Screening & Triage Support Only — Not a Replacement for Ophthalmologist Diagnosis") + Online/Offline status pill + Model Ready badge.
   - `ScreenCapture.tsx`: Anonymized patient intake (`PHC-YYYY-XXXX`), camera/gallery upload, live Quality Gate metrics card with retake advice + clinician override option, and "Analyze Offline" button.
   - `ResultView.tsx`: Color-coded DR severity badge, Referable DR alert banner, interactive Grad-CAM opacity slider (0% to 100% blend), class probability bars, clinical report card (shows Offline Template or upgraded Groq RAG report), and "Download PDF" button.
   - `HistoryQueue.tsx`: Filterable list of screenings showing Synced / Pending badges + "Sync All Now" button.
   - `Settings.tsx`: Enable Web Push Notifications button, Language toggle (`EN`/`TA`), Backend URL status, and Cache Reset.
Run `npm run build` and verify zero TypeScript errors.
```

### Prompt 4 — FastAPI Backend (`backend/`) with Groq RAG, PDF Export & VAPID Web Push
```text
Read Section 4 of PWA_BACKEND_INTEGRATION_SPEC.md.

Task: Build the FastAPI backend in `backend/`:
1. Clean structure:
   - `backend/app/main.py` (FastAPI app + CORS configured via `CORS_ORIGINS` env)
   - `backend/app/config.py` (`pydantic-settings` reading `.env`)
   - `backend/app/database.py` & `models.py` (SQLAlchemy async/sync supporting SQLite default `sqlite:///./drscreen.db` and PostgreSQL via `DATABASE_URL`)
   - `backend/app/knowledge_base.py` (Grounded ICDR + KG Hospital severity management protocol for Grades 0-4)
   - `backend/app/rag_service.py` (Uses `openai` SDK with `base_url="https://api.groq.com/openai/v1"`, `model="llama-3.3-70b-versatile"`, strict JSON clinical report generation grounded in `knowledge_base.py`, plus automatic deterministic fallback if `GROQ_API_KEY` is missing or rate-limited)
   - `backend/app/pdf_service.py` (Generates a clean 1-page clinical screening PDF with ReportLab including patient code, DR grade, confidence, referable status, grounded advice, and medical disclaimer)
   - `backend/app/push_service.py` (VAPID Web Push via `pywebpush`, storing subscriptions in DB and alerting clinics on Referable DR)
   - `backend/app/routers/` (`health.py`, `screenings.py`, `reports.py`, `push.py`) matching exact endpoints in `PWA_BACKEND_INTEGRATION_SPEC.md`.
2. Add `backend/requirements.txt`, `backend/.env.example`, `backend/README.md`, and `backend/tests/test_api.py` (using FastAPI `TestClient` covering `/health`, `/api/v1/screenings/sync`, `/api/v1/reports/generate` fallback, and `/api/v1/reports/{id}/pdf`).
Run `pytest` and verify all backend tests pass.
```

### Prompt 5 — End-to-End Integration Verification
```text
Verify the full integration between `pwa/` and `backend/`:
1. Ensure `pwa/public/models/` contains the Phase 1 ONNX model, `head_weights.json`, and `model_metadata.json`, and `pwa/public/ort/` contains the ONNX Runtime Web `.wasm`/`.mjs` files.
2. Start `backend/` (`uvicorn app.main:app --reload --port 8000`) and `pwa/` (`npm run build && npm run preview -- --port 4173`).
3. Verify:
   - Offline mode (network disabled in DevTools): PWA loads from Service Worker, runs Quality Gate + ONNX inference + Grad-CAM + saves screening to IndexedDB.
   - Online sync: Re-enable network, sync screening to `/api/v1/screenings/sync`, verify Groq RAG report (or template fallback), PDF download works, and Web Push subscription registers cleanly.
4. Fix any CORS, MIME type, WASM path, or Service Worker caching issues found and report exact test results.
```

---

## Part 4 — `.env.example` Templates

### `pwa/.env.example`
```env
VITE_API_BASE_URL=http://localhost:8000
VITE_VAPID_PUBLIC_KEY=<PASTE_VAPID_PUBLIC_KEY>
VITE_ONNX_MODEL_FILE=/models/drscreen_student_fp16.onnx
```
*(Uses the locked `5.71 MB` FP16 distilled model; `drscreen_student_fp32.onnx` is available as fallback.)*

### `backend/.env.example`
```env
DATABASE_URL=sqlite:///./drscreen.db
CORS_ORIGINS=http://localhost:5173,http://localhost:4173
GROQ_API_KEY=<PASTE_FREE_GROQ_API_KEY>
GROQ_MODEL=llama-3.3-70b-versatile
VAPID_PUBLIC_KEY=<PASTE_VAPID_PUBLIC_KEY>
VAPID_PRIVATE_KEY=<PASTE_VAPID_PRIVATE_KEY>
VAPID_SUBJECT=mailto:drscreen-team@example.com
```

### Quick One-Liner to Generate VAPID Keys
```bash
npx --yes web-push generate-vapid-keys
```
*(Prints clean URL-safe base64 `Public Key` and `Private Key` ready for both browser `pushManager.subscribe` and `pywebpush`!)*

---

## Part 5 — How Your Friend Pushes Back to GitHub Smoothly

Before committing, tell your friend to run `git status` and ensure **no** `.env`, `node_modules/`, `.venv/`, or `*.db` files appear. Then:

```bash
git add pwa/ backend/
git status
git commit -m "Phase 2: Offline-first DRScreen PWA, ONNX/Grad-CAM, FastAPI Groq RAG & Web Push"
git push -u origin feat/pwa-backend
```

Then on GitHub:
1. Click **Compare & pull request** (`feat/pwa-backend` → `main`).
2. Since your friend only touched `pwa/` and `backend/` and you only touched `ml/`, there will be **zero merge conflicts**.
3. Merge the PR into `main`, then you run `git pull origin main` locally to get the integrated project!

---

## Part 6 — Common Pitfalls Already Solved (So He Won't Need to Call You)
1. **`SharedArrayBuffer is not defined` in ONNX Runtime Web:** Fixed by setting `ort.env.wasm.numThreads = 1` and self-hosting `.wasm`/`.mjs` in `pwa/public/ort/`.
2. **Offline CDN failure:** Never load `onnxruntime-web` WASM from `jsdelivr`/`unpkg`. Always serve from `/ort/` precached by Workbox.
3. **Model predicts wrong grades on real/browser images:** Never skip Ben Graham preprocessing (`sigma=10.0`) or `model_metadata.json` ImageNet mean/std normalization, and always divide logits by `metadata.temperature` before softmax.
4. **Exposing Groq API Key in Frontend:** `GROQ_API_KEY` must stay **strictly** in `backend/.env`—never put it in `pwa/.env` (`VITE_*`).
5. **Camera testing on laptop/phone:** `navigator.mediaDevices.getUserMedia` and Service Workers require `localhost` OR `HTTPS`. On an Android phone over LAN, either deploy to free HTTPS (Vercel/Netlify for PWA + Render for FastAPI) or use Chrome's USB port-forwarding (`chrome://inspect`) to forward `localhost:4173`.
