# DRScreen — Model Architecture, PWA & Backend Integration Specification

> **For:** Phase 2 Developers (PWA Frontend + FastAPI Backend)  
> **Goal:** Zero-friction integration of the Phase 1 Distilled ONNX Model (`ml/export_bundle/`) into an offline-first PWA (convertible to Android APK via Capacitor) and a FastAPI sync backend (Groq RAG + PDF + Web Push).

---

## 1. Phase 1 Model Architecture & `export_bundle/` Contract

### 1.1 Model Summary (Knowledge-Distilled Edge CNN)
* **Teacher (Offline Training Only):** `ResNet152` (`58.15M` params, `222.75 MB`) trained on **APTOS 2019** (`QWK = 0.9073`, `Ref-Sens = 94.30%`).
* **Student (Deployed in PWA):** `mobilenetv3_large_100` (`4.21M` params) distilled via Hard Focal CE + KL Divergence (`T = 4.0`) + Cosine Feature Alignment, followed by LBFGS **Temperature Scaling** (`T = 0.9894` on Fold 0 Run #2, stored in `model_metadata.json`).
  * **APTOS Fold 0 Performance:** `QWK = 0.9222` (FP16 ONNX), `Macro-F1 = 0.7123`, `Referable DR Sensitivity (Grade ≥ 2) = 95.64%`, `Referable Specificity = 93.10%`, `Referable AUROC = 0.9849`, `ECE = 0.0344`.
* **Architectural Guarantee for Browser Grad-CAM:**
  ```
  Input [1, 3, 224, 224]
     └─► MobileNetV3-Large Backbone (forward_features)
            ├─► Output 1: conv_features [1, 960, 7, 7]   ──► Browser Grad-CAM (zero backprop)
            └─► GlobalAvgPool2d ─► [1, 960] ─► Linear(960, 5)
                   └─► Output 0: logits [1, 5] ──► softmax(logits / temperature)
  ```
  Because the classifier is a single linear layer directly after Global Average Pooling, **weighted spatial feature summation in JavaScript is mathematically identical to Grad-CAM** without requiring backward passes in the browser.

### 1.2 Files Inside `ml/export_bundle/`
Copy these files into `pwa/public/models/` (so Vite/Workbox precaches them for 100% offline use):

| File | Purpose |
| :--- | :--- |
| `drscreen_student_fp16.onnx` *(recommended)* | **Locked primary PWA model** (`5.71 MB`, `18.61 ms` CPU mean, `QWK = 0.9222`, `Ref-Sens = 95.64%`, `99.73%` FP32 parity). Fallback: `drscreen_student_fp32.onnx` (`11.34 MB`). |
| `head_weights.json` | `{"weights": float[5][960], "bias": float[5]}` used by the PWA to render Grad-CAM heatmaps offline. |
| `model_metadata.json` | Exact preprocessing, temperature, class names, and Quality Gate thresholds (single source of truth). |

### 1.3 Exact ONNX Tensor Contract
* **Input Name:** `"image"` — `float32[1, 3, 224, 224]` (NCHW, RGB, ImageNet-normalized).
* **Output 0 Name:** `"logits"` — `float32[1, 5]` (raw uncalibrated logits for classes `0..4`).
* **Output 1 Name:** `"conv_features"` — `float32[1, 960, 7, 7]` (last convolutional feature map).
* **Calibrated Probabilities:**
  $$p_c = \frac{\exp(\text{logits}_c / T)}{\sum_{j=0}^{4} \exp(\text{logits}_j / T)}, \quad T = \text{metadata.temperature}$$
* **Class Labels (`0..4`):** `["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]`.
* **Clinical Triage Rule (Sensitivity-First):**
  * `referable_score = probs[2] + probs[3] + probs[4]`
  * `is_referable = (pred_grade >= 2) || (referable_score >= 0.50)`

---

## 2. Exact Browser Preprocessing, Quality Gate & Grad-CAM Parity

> [!IMPORTANT]
> The PWA **must** execute the exact same Quality Gate and **Ben Graham preprocessing** in TypeScript/Canvas before feeding `"image"` to `onnxruntime-web`. Skipping Ben Graham normalization will cause domain mismatch and drop accuracy.

### 2.1 Step 1 — Pre-Inference Quality Gate (Canvas 2D)
Downscale captured/uploaded image to `224 × 224`, compute luminance `Y = 0.299*R + 0.587*G + 0.114*B` per pixel:
1. **Retinal FOV Coverage:** `retinaMask = Y > 12`. Reject if `fraction(retinaMask) < 0.30` (`"insufficient_retinal_fov"`).
2. **Exposure & Glare:** Compute `meanBrightness` and `overexposedFrac = fraction(Y > 248)` inside `retinaMask`.
   * Reject if `meanBrightness < 25` (`"underexposed"`).
   * Reject if `meanBrightness > 230` or `overexposedFrac > 0.35` (`"overexposed_glare"`).
3. **Focus / Motion Blur:** Compute 3×3 discrete Laplacian `[0, 1, 0; 1, -4, 1; 0, 1, 0]` over `Y`, then compute variance `var(lap)`. Reject if `lapVar < 35.0` (`"motion_or_focus_blur"`).
4. **UX Rule:** Display live pass/fail badges with actionable guidance (e.g., *"Hold steady / clean 20D lens"*), with an optional clinician override toggle ("Proceed anyway — flag low quality").

### 2.2 Step 2 — Preprocessing Pipeline (`ml/src/preprocessing.py` Parity)
1. **Border Crop (`tol = 7`):** Find bounding box `(minX, minY, maxX, maxY)` of pixels where `Y > 7`. Crop to that box.
2. **Square Black Pad:** Pad the cropped box symmetrically with `(0, 0, 0)` to `side × side` where `side = max(w, h)`.
3. **Resize:** Resize square image to `224 × 224` (Canvas `drawImage` high-quality bilinear/area).
4. **Ben Graham Local Contrast (`sigmaX = 10.0`):**
   * Compute separable 1D horizontal + vertical Gaussian blur (`sigma = 10.0`, radius `30`) on `Float32Array` R, G, B channels (< 5 ms in JS).
   * For every pixel channel: `enhanced = clamp(round(4.0 * orig - 4.0 * blurred + 128.0), 0, 255)`.
5. **NCHW Tensor (`Float32Array` length `150,528`):**
   * Mean = `[0.485, 0.456, 0.406]`, Std = `[0.229, 0.224, 0.225]`.
   * For `c in [0,1,2]`, `y in [0..223]`, `x in [0..223]`:
     `tensor[c * 224 * 224 + y * 224 + x] = (enhanced[y, x, c] / 255.0 - mean[c]) / std[c]`.

### 2.3 Step 3 — Zero-Backprop Browser Grad-CAM
Given `conv_features` (`[1, 960, 7, 7]`), `weights = head_weights.weights[targetClass]` (`960` floats), and `224 × 224` display canvas:
1. For `y = 0..6`, `x = 0..6`:
   $$\text{cam}[y][x] = \max\!\left(0,\; \sum_{c=0}^{959} \text{weights}[c] \cdot \text{conv\_features}[c \cdot 49 + y \cdot 7 + x]\right)$$
2. Min-max normalize `cam` by `max(cam)` (if `> 1e-8`) into `[0, 1]`.
3. Upscale `7 × 7 → 224 × 224` via bilinear interpolation on an offscreen Canvas.
4. Map `[0, 1]` to a JET RGB colormap and blend over the preprocessed fundus canvas with user-adjustable `alpha` (default `0.45`).

---

## 3. PWA Frontend Architecture (`pwa/`)

### 3.1 Recommended Tech Stack
* **Core:** `React 18 + TypeScript + Vite + Tailwind CSS`
* **Offline & Caching:** `vite-plugin-pwa` (Workbox `injectManifest` strategy so the custom Service Worker handles both **ONNX/WASM precaching** AND **Web Push `push` / `notificationclick` events**).
* **Edge AI:** `onnxruntime-web` (set `ort.env.wasm.wasmPaths = '/ort/'`, `ort.env.wasm.numThreads = 1` to avoid `SharedArrayBuffer` COOP/COEP header issues, and copy `.wasm`/`.mjs` files from `node_modules/onnxruntime-web/dist/` into `pwa/public/ort/` so offline execution never hits a CDN!).
* **Local Storage:** `Dexie.js` (IndexedDB) storing patient intakes, image blobs, Grad-CAM scores, offline deterministic reports, and `syncStatus: 'pending' | 'synced'`.
* **Future Native App Path:** Keep all camera/storage access behind a thin `src/services/platform.ts` interface so wrapping with **Capacitor (`@capacitor/core`, `@capacitor/camera`, `@capacitor/android`)** takes < 1 hour without changing UI or ML code.

### 3.2 Suggested `pwa/` Folder Structure
```text
pwa/
├── public/
│   ├── models/                # Drop ml/export_bundle/* here
│   ├── ort/                   # Self-hosted onnxruntime-web .wasm files
│   └── icons/                 # PWA manifest icons (192x192, 512x512)
├── src/
│   ├── ml/
│   │   ├── qualityGate.ts     # Blur, exposure, glare, retina coverage
│   │   ├── preprocess.ts      # Crop, pad, Ben Graham, NCHW Float32Array
│   │   ├── onnxRunner.ts      # Singleton InferenceSession + WebGL/WASM fallback
│   │   └── gradcam.ts         # Zero-backprop CAM + JET Canvas overlay
│   ├── db/
│   │   ├── dexie.ts           # ScreeningRecord schema & offline queue
│   │   └── offlineReport.ts   # Deterministic clinical triage fallback template
│   ├── services/
│   │   ├── syncClient.ts      # Background sync to FastAPI when navigator.onLine
│   │   └── pushClient.ts      # Service Worker PushSubscription registration
│   ├── pages/
│   │   ├── ScreenCapture.tsx  # Intake + Camera/Upload + Live Quality Gate
│   │   ├── ResultView.tsx     # Grade, Referable Alert, Grad-CAM slider, Report
│   │   ├── HistoryQueue.tsx   # Offline/Synced screenings + PDF download
│   │   └── Settings.tsx       # Language (EN/TA), Model status, Push opt-in
│   └── sw.ts                  # Workbox precache + Web Push listener
└── capacitor.config.ts        # Phase 3 Android APK wrapper config
```

### 3.3 Core Screening Flow & Safety UI
1. **Top Safety Banner:** *"Screening & Triage Support Only — Not a Replacement for Ophthalmologist Diagnosis."*
2. **Intake:** Anonymized Patient ID (e.g., `PHC-2026-0042`), Age, Diabetes Duration (yrs), Eye (`OD` / `OS`), optional HbA1c. **Avoid storing unnecessary PII** (aligns with SoI MVP ethics).
3. **Capture & Quality Gate:** `<input type="file" accept="image/*" capture="environment">` (plus live `getUserMedia` camera preview). Runs `qualityGate.ts` immediately.
4. **Offline Inference (`< 100 ms` target):** Runs `onnxRunner.ts`, saves record to Dexie immediately (with deterministic offline clinical summary), and pops local/Service Worker notification if `is_referable === true`.
5. **Auto-Sync When Online:** Sends screening JSON to FastAPI → receives **Groq RAG clinical report** + triggers **Web Push confirmation** + enables **PDF Download**.

---

## 4. Backend API Specification (`backend/`)

### 4.1 Stack
* **Framework:** `FastAPI` + `Uvicorn` + `Pydantic v2`
* **Database:** `SQLite` (zero-config local/demo via `SQLAlchemy` / `aiosqlite`) or `PostgreSQL` (`DATABASE_URL` env var)
* **LLM + RAG:** `openai` Python SDK pointed at **Groq** (`base_url="https://api.groq.com/openai/v1"`, `model="llama-3.3-70b-versatile"` or `"llama-3.1-8b-instant"`, `api_key=GROQ_API_KEY`) grounded over a local JSON/Markdown knowledge base of **ICDR grading rules + KG Hospital severity management protocols** (so zero vector DB complexity is needed for a small clinical protocol!).
* **PDF Export:** `reportlab` or `weasyprint` generating a 1-page clinical & patient summary PDF (Grade, Confidence, Referable Flag, Precautions, Follow-up window, Disclaimer).
* **Push Notifications:** `pywebpush` (VAPID public/private keys) replacing Twilio SMS for now.

### 4.2 Exact REST Endpoints

| Method | Endpoint | Request / Behavior | Response |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Service & DB check | `{"status": "ok", "rag_provider": "groq", "push_enabled": true}` |
| `POST` | `/api/v1/screenings/sync` | Idempotent upsert by `client_id` (UUID), `patient_code`, `eye`, `grade` (0–4), `probs` (`float[5]`), `referable`, `quality_metrics`, `inference_ms`, `captured_at`, optional `gradcam_thumbnail_b64` | `{"screening_id": "...", "status": "synced", "rag_report": {...}}` |
| `POST` | `/api/v1/reports/generate` | `{screening_id, language: "en" \| "ta"}` — retrieves grounded severity protocol for `grade`, calls Groq LLM with strict JSON output + deterministic fallback if Groq rate-limits/offline | `{"summary": "...", "severity_explanation": "...", "precautions": [...], "referral_window": "...", "source": "groq_rag" \| "template_fallback"}` |
| `GET` | `/api/v1/reports/{screening_id}/pdf` | Renders 1-page screening PDF | `application/pdf` binary stream |
| `POST` | `/api/v1/push/subscribe` | Stores browser `PushSubscription` (`endpoint`, `keys.p256dh`, `keys.auth`, `clinic_id`) | `{"subscribed": true}` |
| `POST` | `/api/v1/push/notify-referable` | Triggered automatically on sync if `referable === true` (or manually for test) | `{"sent": 1, "failed": 0}` |
| `GET` | `/api/v1/screenings` | Paginated camp/PHC audit list + aggregate counts by grade | `{"items": [...], "totals": {...}}` |

### 4.3 Grounded Clinical Knowledge Base (From KG Hospital Field Report)
Embed these exact severity-to-action rules directly into the RAG prompt context and the offline deterministic fallback:
* **Grade 0 (`No DR`):** Routine annual retinal screening; maintain glycemic/BP/lipid control.
* **Grade 1 (`Mild NPDR`):** Non-referable urgent; strict metabolic/HbA1c control and repeat retinal screening in **6–12 months**.
* **Grade 2 (`Moderate NPDR`):** **Referable DR** — Ophthalmologist evaluation within **4–6 weeks** (KG Hospital baseline: conservative metabolic management + 4–6 month specialist monitoring; rule out macular edema via OCT).
* **Grade 3 (`Severe NPDR`):** **Urgent Referable DR (VTDR)** — Ophthalmologist referral within **1–2 weeks** for potential pan-retinal laser photocoagulation / OCT assessment.
* **Grade 4 (`Proliferative DR`):** **Immediate Emergency Referral (VTDR)** — Urgent vitreoretinal specialist evaluation within **24–72 hours** (risk of vitreous hemorrhage / retinal detachment; laser, anti-VEGF, or vitrectomy evaluation).

---

## 5. Git Integration Workflow (You + Your Friend)

```text
Final_year/
├── ml/             <-- Your Phase 1 workspace (already built)
│   └── export_bundle/  (copy contents -> pwa/public/models/)
├── pwa/            <-- Friend's Vite + React + ONNX PWA repo/folder
├── backend/        <-- Friend's FastAPI + Groq RAG + Web Push repo/folder
├── PWA_BACKEND_INTEGRATION_SPEC.md
└── PROJECT_ACTIVITY_LOG.md
```

1. **Friend builds `pwa/` & `backend/`** against this exact spec (they can test `pwa/` immediately using `drscreen_student_fp32.onnx` or `fp16.onnx` from `ml/export_bundle/`).
2. **When integrating:**
   * Copy `ml/export_bundle/*.onnx`, `head_weights.json`, and `model_metadata.json` into `pwa/public/models/`.
   * Copy `onnxruntime-web` `.wasm` files into `pwa/public/ort/`.
   * Configure `pwa/.env` (`VITE_API_BASE_URL`, `VITE_VAPID_PUBLIC_KEY`) and `backend/.env` (`GROQ_API_KEY`, `VAPID_PRIVATE_KEY`, `VAPID_PUBLIC_KEY`, `DATABASE_URL`).
   * Verify **CORS** allows the PWA origin and test **Airplane Mode** inference + **Online Sync → Groq PDF → Web Push**.
