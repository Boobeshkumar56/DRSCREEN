# DRScreen PWA implementation and evidence

**Research scope.** This is an offline-capable screening prototype for five diabetic retinopathy grades. The saved fold-0 benchmark concerns a Python evaluation. It does not establish the operating characteristics of the complete phone workflow. References use repository-relative files and one-based working-tree lines. Binary measurements are in [tests.md](tests.md) and [run_notes.md](run_notes.md).

## Components and exact versions

| Location | Responsibility and evidence |
| --- | --- |
| `pwa/src/main.tsx:1–15`, `pwa/src/App.tsx:22–90,181–264` | React entry point, tab state, selected record, model status, queue count, persisted preferences and connectivity events. |
| `pwa/src/pages/ScreenCapture.tsx:58–76`, `ResultView.tsx:44–96`, `HistoryQueue.tsx:30–72`, `Settings.tsx:20–64` (same directory) | Intake and acquisition, results and reports, device history and queue, configuration. |
| `pwa/src/ml/types.ts:5–67`, `qualityGate.ts:24–127`, `preprocess.ts:191–260`, `onnxRunner.ts:133–185`, `gradcam.ts:8–47` | Model contract, image checks, input preparation, ONNX session and class activation maps. The three deployed model files are under `pwa/public/models/`. `ml/export_onnx.py:97–119,153–184` describes their production. |
| `pwa/src/db/dexie.ts:18–85`, `pwa/src/db/offlineReport.ts:10–165`, `pwa/src/services/platform.ts:36–61,76–123` | Local records, bilingual protocols, image handling and preferences. `pwa/src/services/` also contains sync, push and update clients. |
| `pwa/vite.config.ts:6–70,82–108`, `pwa/src/sw.ts:17–69` | Build ID, install manifest, precache, API proxy and offline navigation. |
| `backend/app/main.py:13–43`, `database.py:15–38`, `models.py:20–54`, `config.py:8–38` (same directory) | FastAPI startup, routers, SQLAlchemy, SQLite default and optional provider settings. `backend/app/routers/` hosts health, screening, report and push routes. |

**Frontend.** App version 1.0.0 is the package version (`pwa/package.json:1–15`). The visible build ID is a separate UTC timestamp compiled by Vite (`pwa/vite.config.ts:5–8`). The following exact dependency versions come from `pwa/package-lock.json`, where each reference points to the resolved version line. The declared ranges are in `pwa/package.json:17–41`.

| Group | Resolved versions and lockfile lines |
| --- | --- |
| UI | React 18.3.1 (6195), React DOM 18.3.1 (6208), lucide-react 0.460.0 (5539), Tailwind CSS 3.4.19 (6980) |
| Device | Dexie 4.4.7 (3914), onnxruntime-web 1.31.1 (5776) |
| Offline | Workbox core, precaching, routing, strategies and window 7.4.1 (9023, 9063, 9099, 9108, 9135). Current registration uses the native API in `pwa/src/services/updates.ts:35–76`. |
| Build | Vite 6.4.6 (7501), vite-plugin-pwa 0.21.2 (8090), TypeScript 5.9.3 (7346), @vitejs/plugin-react 4.7.0 (3031), PostCSS 8.5.35 (5965), Autoprefixer 10.7.1 (3290) |
| Types and testing | @types/react 18.3.33 (2996), @types/react-dom 18.3.7 (3008), Vitest 2.1.9 (8153), jsdom 25.0.1 (5369), @playwright/test 1.66.1 (2335) |

**Observed runtime.** Node 24.10.0, npm 11.6.1, Chromium 161.0.8219.4. Backend Python 3.12.10, FastAPI 0.170.2, Uvicorn 0.58.0, SQLAlchemy 2.1.10, aiosqlite 0.22.1, pydantic-settings 2.16.4, OpenAI SDK 1.109.1, ReportLab 4.5.1, pywebpush 2.5.0, python-multipart 0.0.37, pytest 8.4.2 and httpx 0.29.0. These are local observations (`paper_package/tests.md:5–15`). `backend/requirements.txt:1–12` specifies ranges. Historical training environment freeze **MISSING** at proposed `ml/results/environment.txt`. Do not infer it from these versions.

## Feature evidence and workflow

**Tested** means a named automated check or a tester observation exists for the limited behavior described. **Implemented** means code inspection only. **Partly done** identifies an unverified integration or material limitation. **Planned** refers to a documented future task. None is a clinical validation rating.

| Step and status | Behavior and source |
| --- | --- |
| 1. Intake · Implemented | Generated editable patient code, age, diabetes duration, optional HbA1c and eye. The form starts with age 54, duration 8 and OD. Verify entries before use. The analysis control requires a trimmed code of at least three characters, a selected image, quality pass or override and an idle app. `pwa/src/pages/ScreenCapture.tsx:48–76,168–174,209–235,320–399`. |
| 2. Gallery · Tested on iPhone. Live camera · Partly done | Browser camera access prefers the environment-facing camera and falls back to file capture. The live frame is encoded as JPEG. Gallery decoding can scale the long edge to 1280 and encode JPEG at 0.92, with a file-reader fallback. Retinal optics and camera acquisition performance are unverified. `pwa/src/pages/ScreenCapture.tsx:96–166,400–488`, `pwa/src/services/platform.ts:36–61`, `phone_test.md:3–16`. |
| 3. Quality · Tested on synthetic pixels. Override · Implemented | Screen the 224 × 224 canvas before model preprocessing. Failures yield retake guidance. A clinician can override and the record carries a flag. `pwa/src/ml/qualityGate.ts:24–136,144–165`, `pwa/src/pages/ScreenCapture.tsx:168–174,229–230,554–579`, `pwa/src/ml/ml.test.ts:58–99`. |
| 4. Preprocess · Tested in part | A scan capped at 512 pixels on the long side finds a luminance >7 bounding box. Map to the source, square-pad in black and smooth-resize to 224 × 224. Apply per-channel Ben Graham enhancement with σ=10, clamp and round 4×input − 4×blur + 128. Divide by 255 and normalize RGB by ImageNet means (0.485, 0.456, 0.406) and SDs (0.229, 0.224, 0.225). `pwa/src/ml/preprocess.ts:13–76,78–166,191–260`, `pwa/src/ml/types.ts:54–66`, `pwa/src/ml/ml.test.ts:110–150`. |
| 5. Inference · Tested for functionality | A singleton loads the configurable FP16 student, metadata and head weights. It checks HTTP status and rejects an HTML model. Missing metadata can fall back to defaults. ONNX Runtime Web uses local `/ort/`, one WASM thread, WASM execution and full graph optimization. Input `image` is float32 [1,3,224,224]. Outputs `logits` and `conv_features` feed probabilities and CAM. The timer brackets session.run only. `pwa/src/ml/onnxRunner.ts:32–45,110–125,133–190,205–258`, `pwa/src/ml/types.ts:5–8`, `phone_test.md:9–11`. |
| 6. Grade and referral · Tested in unit cases | Divide logits by temperature then softmax. Highest probability gives grade and confidence. A score-based flag can trigger below grade 2. See the comparison below. `pwa/src/ml/onnxRunner.ts:53–93,238–258`, `pwa/src/ml/ml.test.ts:154–199`. |
| 7. Activation overlay · Tested | Use predicted-class classifier weights over 960 channels at 7 × 7, ReLU, maximum normalization, bilinear upscaling and JET blending. The initial opacity is 45%. Without usable head weights, the preprocessed image is the fallback. The UI calls it Grad-CAM, but this is weight-based CAM without backpropagation. No lesion-localization claim. `pwa/src/ml/gradcam.ts:1–155`, `pwa/src/pages/ScreenCapture.tsx:188–204`, `pwa/src/pages/ResultView.tsx:44–96`, `pwa/src/ml/ml.test.ts:215–230`. |
| 8. Reports · Tested for deterministic EN/TA and PDF download. Live LLM · Partly done | Offline rules supply a summary, severity explanation, precautions and referral window, with a precautionary branch for flagged low grades. The result chooses an available matching-language report or regenerates a local template. Server fallback was integration tested. PDF uses the stored report or English fallback. Tamil PDF glyph coverage is unverified. `pwa/src/db/offlineReport.ts:135–166`, `pwa/src/pages/ResultView.tsx:51–62,119–140,277–351`, `backend/app/pdf_service.py:34–50,123–130,171–185`, `backend/tests/test_api.py:82–114`. |
| 9. History and synchronization · Tested | Save locally first. Online devices attempt immediate sync. The online event and manual Sync All process pending rows with an in-flight guard. History supports all, referable, pending and synced views. Backend upsert uses client ID and handles uniqueness races. A pending record requires the app to run for retry. `pwa/src/pages/ScreenCapture.tsx:212–268`, `pwa/src/pages/HistoryQueue.tsx:34–72,100–141`, `pwa/src/App.tsx:69–83`, `pwa/src/services/syncClient.ts:112–170`, `backend/app/routers/screenings.py:67–154`. |
| 10. Language, installation and updates · Tested in part | EN/TA settings and app messages are bundled. Tester confirmed offline Tamil after reopening. Settings shows the running build. Upgrade activation and record retention passed isolated desktop tests. Physical verification of the corrected build remains pending. `pwa/src/messages.ts:1–27,126–154`, `pwa/src/pages/Settings.tsx:93–130`, `pwa/src/App.tsx:251–262`, `phone_test.md:9–30`. |
| 11. Notifications · Tested in part | Tester confirmed iPhone permission, subscription, test delivery and tap. Synthetic grade tests cover automatic dispatch. Live clinical notification delivery was not tested. `phone_test.md:14–16`, `backend/tests/test_api.py:116–193`, `pwa/src/services/pushClient.test.ts:18–44`. |
| 12. Native Android packaging and device studies · Planned | Capacitor placeholder and planned device latency, quality stress and usability studies. `pwa/capacitor.config.ts:1–21`, `PROJECT_ACTIVITY_LOG.md:165–166`. |

## Which rules match the evaluation?

| Decision | Evidence and interpretation |
| --- | --- |
| Model and temperature | The PWA FP16 file, metadata and head weights match the saved export byte for byte. `ml/export_bundle/model_metadata.json:2–32` and `ml/results/ieee_ablation_table.csv:4` give T=0.9894. This matches the PWA default and metadata loader (`pwa/src/ml/types.ts:54–66,92–124`) and evaluation softmax (`ml/evaluate_ieee.py:39–54`). Distillation temperature 4.0 is a training default (`ml/src/config.py:39–41`). |
| Quality gate | Y=0.299R+0.587G+0.114B. Pixels with Y>12 must cover ≥30%. Masked mean must be 25–230 inclusive. Masked fraction with Y>248 must be ≤0.35. Laplacian variance must be ≥35. The numeric limits agree with `ml/src/preprocessing.py:78–110`. Glare uses the browser default, absent from export metadata. Canvas resampling and interior-only Laplacian differ from OpenCV. The saved validation loop does not apply this acceptance gate. `pwa/src/ml/types.ts:46–52,104–124`, `pwa/src/ml/qualityGate.ts:24–121`, `ml/src/dataset.py:113–161`, `ml/evaluate_ieee.py:244–259`. |
| Image parity | Browser bounding-box scan, JPEG conversion, canvas resampling and custom blur differ from the Python row/column mask, INTER_AREA and OpenCV blur (`ml/src/preprocessing.py:13–75`). Numerical equivalence **MISSING** at proposed `ml/results/browser_parity.csv`. |
| Referral | Evaluation defines reference positives by true grade ≥2, then calls positive when p₂+p₃+p₄ ≥0.5 (`ml/src/metrics.py:38–45,67–80`). The PWA uses that score **OR** predicted grade ≥2 (`pwa/src/ml/onnxRunner.ts:79–93`). This can add positives. The saved sensitivity and specificity cannot be attributed to that union rule. Automatic notifications instead require predicted grade ≥2 (`pwa/src/pages/ScreenCapture.tsx:251–258`, `backend/app/routers/screenings.py:141–149`). Score-only referrals can therefore appear without alerts. |

## Installation, updates and measured bytes

The Vite manifest specifies standalone display, portrait orientation, root start and scope, theme/background colors and 192/512 icons in any and maskable variants (`pwa/vite.config.ts:30–67`). The injectManifest worker caches selected files, skips unused runtime variants, rejects HTML disguised as assets and verifies the entry reference. Workbox precache routes precede CacheFirst for models/runtime. Navigation uses the cached index except excluded paths. Health and API traffic uses NetworkOnly (`pwa/vite.config.ts:10–29`, `pwa/src/sw.ts:17–69`). An initial successful download and retained browser storage are prerequisites.

Registration bypasses the HTTP cache for worker updates. Checks occur at startup, on pageshow, visibility changes, reconnect and hourly while visible. The user can activate a waiting worker. The applying tab reloads on controller change. Closing the last old client can allow natural activation (`pwa/src/services/updates.ts:24–96`, `pwa/src/App.tsx:151–169`). The app makes no guarantee against browser storage eviction.

Build `20261230T054348Z` was isolated from the running demo. The output directory contained **38 files, 115,574,165 bytes** including unused runtime variants. In a fresh Chromium profile, Cache Storage contained **11 bodies, 21,418,207 bytes** after offline reload. These figures exclude browser bookkeeping, HTTP transfer compression and IndexedDB. See [tests.md](tests.md), the production build and Chromium transcripts.

| Component | Decoded bytes |
| --- | ---: |
| ONNX FP16 | 5,991,308 |
| Head weights and metadata | 107,019 + 604 |
| WASM and its module | 14,848,852 + 24,738 |
| Application JS and CSS | 405,635 + 21,673 |
| HTML and manifest | 851 + 699 |
| Two icons | 12,764 + 4,064 |

## Persistence, endpoints and data leaving the phone

Dexie `drscreen_offline_db` v1 has a `screenings` table indexed by auto-increment ID, unique client ID, code, grade, referral flag, sync status and creation time. Rows also hold optional clinic/server IDs, demographics, eye, HbA1c, probabilities, confidence, referral score, quality/override, timing, preprocessed and overlay data URLs, optional 7×7 map, reports and last error (`pwa/src/db/dexie.ts:8–58`). Local storage holds language, clinic ID and backend address (`pwa/src/services/platform.ts:75–123`). The server defaults to SQLite with screening and subscription tables (`backend/app/config.py:16–24`, `backend/app/models.py:20–54`).

| Method and route | Data flow and status |
| --- | --- |
| GET `/health` | DB check, provider mode and push configuration. Tested. `backend/app/routers/health.py:13–21`. |
| POST `/api/v1/screenings/sync` | Sends client and clinic identifiers, patient code, age, diabetes duration, HbA1c, eye, grade, class probabilities, confidence, referral flag, quality metrics, override, timing, capture time, language **and the overlay image data URL**. That URL can hold a preprocessed image if CAM was unavailable. No separate original upload or raw CAM array appears in the body. Tested. `pwa/src/services/syncClient.ts:76–136`, `pwa/src/pages/ScreenCapture.tsx:188–236`, `backend/app/routers/screenings.py:22–42,67–154`. |
| GET `/api/v1/screenings` | Paginated server records, clinical fields, reports and totals. Tested. Local History reads Dexie separately. `backend/app/routers/screenings.py:44–65,157–190`, `backend/tests/test_api.py:60–79`. |
| POST `/api/v1/reports/generate` | Sends server screening ID and report language. Regenerated content is persisted. Optional Groq call described below. Fallback tested. `backend/app/routers/reports.py:19–45`. |
| GET `/api/v1/reports/{screening_id}/pdf` | Generates the report on the server. Filename includes patient code and eye. Download tested. `backend/app/routers/reports.py:48–60`. |
| POST `/api/v1/push/subscribe` | On user permission, device supplies endpoint, p256dh and auth material, and clinic ID. A push service also handles subscription. Tested. `pwa/src/services/pushClient.ts:66–126`, `backend/app/routers/push.py:23–65`. |
| POST `/api/v1/push/test` | Uses matching subscription details and language to request one fixed TEST message with a 30-second in-process cooldown. It creates no screening. Tested. `backend/app/routers/push.py:68–90`, `pwa/src/services/pushClient.ts:135–155`. |

**Optional language model.** Without a configured key, use deterministic templates. Otherwise the backend passes patient code, age, diabetes duration, HbA1c, eye, grade, class, confidence, referral and override flags, language instructions and grade-specific protocol text to the Groq-compatible endpoint using the OpenAI SDK. No image is included in that prompt. The default model name is `llama-3.3-70b-versatile`, sampling temperature 0.2. JSON checks and exception fallback do not validate clinical correctness. The retrieval mechanism is grade lookup, with no demonstrated vector search. `backend/app/config.py:19–21,31–35`, `backend/app/rag_service.py:83–169`.

**Alerts.** A local notification can run without a server. First sync of a qualifying grade schedules a clinic-filtered push. The server limits destination hosts, disables redirects, signs VAPID requests, sends generic text without patient codes and handles expired subscriptions. The worker displays the notification and focuses an existing client or opens the app (`pwa/src/services/pushClient.ts:21–51`, `backend/app/push_service.py:17–83`, `pwa/src/sw.ts:77–113`). A provider acknowledgment alone does not demonstrate receipt.

**Privacy and security gaps.** The app displays a screening disclaimer and encourages coded intake. The code is free text and the combination of metadata and images can be identifying. The no-PII UI label is not an enforceable guarantee (`pwa/src/messages.ts:60`, `pwa/src/pages/ScreenCapture.tsx:321–338`). Vite proxies requests and FastAPI limits CORS origins, but the reviewed routes have no user authentication or server-enforced clinic authorization (`pwa/vite.config.ts:82–108`, `backend/app/main.py:17–43`). The clinic ID comes from the client. No application-level encryption at rest, consent workflow, automatic retention policy, or secure device-access control was established in the storage code. Manual reset and clear controls exist (`pwa/src/pages/Settings.tsx:69–90,255–274`). Notification endpoints, PDF filenames, browser storage, request logs and remote LLM processing require safeguards. Restrict demos to non-patient data and review access, consent, retention and provider agreements before real use.
