# DRScreen — Project Activity & Engineering Log

> **Purpose:** Chronological engineering log recording all discovery findings, architectural decisions, files created/modified, verification checks, and experimental milestones for the Final Year Project Report, Review Presentations, and IEEE Conference Paper.

---

## Entry 01 — Workspace Audit & Clinical/Prior-Work Synthesis
* **Timestamp:** 2026-12-20 13:56 IST
* **Inputs Inspected:**
  * [DRScreen_Zeroth_Review_new.pptx](file:///home/boobesh/projects/FInal_year/DRScreen_Zeroth_Review_new.pptx) (10 slides: Team Boobesh Kumar S, Adithya S, Kishore S; Guide ManiKandan S; ResNet152 + FastAPI + Grad-CAM + LLM/RAG + Twilio scope; 4 literature citations).
  * [drive-download-20261220T074723Z-1-001.zip](file:///home/boobesh/projects/FInal_year/drive-download-20261220T074723Z-1-001.zip), including:
    * `KG HOSPITAL REPORT.docx` (visit 23.02.2026): confirmed rural mobile lens viability (₹20k–₹25k vs. ₹50k–₹1L table-mounted), asymptomatic early DR, severity-based referral protocol, and positioning of AI as triage support.
    * `LOTUS HOSPITAL REPORT.docx` (visit 25.02.2026): confirmed existing hospital app only uses conventional CV for binary DR detection without 5-grade severity classification.
    * `SOI_MVP_TEAM THIRAN_AD-P-23-27-007_02_03_2026.pptx`: documented PHC screening target (`< 2 min/case`, Sensitivity `≥ 88%`), and false-positive issues on noisy/low-light captures.
    * `GEN AI TEAM THIRAN.docx` & `DIABETIC RETINOPATHY DETECTION - RESOURCES.docx` (IDRiD dataset reference).
* **Key Gaps Identified:**
  1. Contradiction between heavy `ResNet152` (~230 MB) on FastAPI and offline mobile deployment.
  2. Single-dataset validation risk without external Indian-cohort validation or upstream image quality gating.
  3. Need for a 1-month fast-track execution plan starting from scratch.

---

## Entry 02 — Requirements Lock & Master Plan Creation
* **Timestamp:** 2026-12-20 14:05 IST
* **Artifact Created:** [DRScreen_Master_Plan.md](file:///home/boobesh/.gemini/antigravity-cli/brain/18da812c-72d3-41b1-93bf-1c68a59ceb4f/DRScreen_Master_Plan.md)
* **Decisions Confirmed by User:**
  1. **Application Architecture:** Hybrid offline-first **PWA** (`React + TypeScript + Vite + onnxruntime-web`), convertible later to native Android/iOS via **Capacitor**.
  2. **AI Novelty & Models:** Knowledge Distillation (`ResNet152` Teacher → `MobileNetV3-Large` Student) + INT8/FP16 ONNX quantization + Zero-backprop client-side Grad-CAM + Image Quality Gate.
  3. **Datasets & Compute:** Starting fresh with **APTOS 2019** (5-fold CV train/val) + **IDRiD** (zero-shot Indian-cohort external validation), trained on **Google Colab / Kaggle free GPU (T4/P100)**.
  4. **Backend, Reports & Alerts:** Optional **FastAPI** sync backend; **Groq free-tier LLM** for RAG clinical reports when online (with deterministic offline clinical template fallback); **PWA Web Push Notifications** instead of Twilio SMS.
  5. **Timeline & Execution Order:** **1-month** sprint, executed sequentially by dependency:
     * **Phase 1:** Dataset prep, Teacher + KD Student training, IEEE evaluation & ONNX export.
     * **Phase 2:** Offline-first PWA + FastAPI backend + ONNX/Groq/Web Push integration.
     * **Phase 3:** Edge latency benchmarks, Quality Gate stress tests, internal SUS usability study (`N = 10–15`), Capacitor wrapper config (no Week 3 hospital visit).
     * **Phase 4:** IEEE 2-column conference paper, Final Project Report, and Viva presentation.
* **Literature Review Verified:** Combined the 4 citations from `DRScreen_Zeroth_Review_new.pptx` (Berbar 2022, de Oliveira et al. 2023, Mahmood et al. 2023, Thanikachalam et al. 2024) with Porwal et al. 2018 (IDRiD, `10.3390/data3030025`) and Dejene et al. 2025 (KD lightweight MobileNet on APTOS, *Scientific Reports*).

---

## Entry 03 — Phase 1 ML Pipeline Implementation
* **Timestamp:** 2026-12-20 14:12 IST
* **Directory Created:** `/home/boobesh/projects/FInal_year/ml/`
* **Files Created (18 files):**
  1. [requirements.txt](file:///home/boobesh/projects/FInal_year/ml/requirements.txt) — Pinned ML, CV, ONNX, quantization, and plotting dependencies (`torch`, `timm`, `albumentations`, `onnx`, `onnxruntime`, `onnxconverter-common`, `tabulate`, etc.).
  2. [README.md](file:///home/boobesh/projects/FInal_year/ml/README.md) — Colab quickstart and CLI reproduction guide.
  3. [DRScreen_Phase1_Colab.ipynb](file:///home/boobesh/projects/FInal_year/ml/DRScreen_Phase1_Colab.ipynb) — 19-cell Google Colab T4 GPU notebook covering Drive mount, Kaggle/IDRiD setup, pre-caching, Teacher training, Student Baseline & KD training, IEEE evaluation/plots, and ONNX export.
  4. [src/__init__.py](file:///home/boobesh/projects/FInal_year/ml/src/__init__.py) — Package marker.
  5. [src/config.py](file:///home/boobesh/projects/FInal_year/ml/src/config.py) — `TrainConfig`, ImageNet normalization constants, ICDR 5-class names, KD hyperparameters (`alpha=0.4`, `beta=0.2`, `T=4.0`), and Quality Gate thresholds.
  6. [src/preprocessing.py](file:///home/boobesh/projects/FInal_year/ml/src/preprocessing.py) — `crop_image_from_gray`, `pad_to_square`, `apply_ben_graham`, `preprocess_fundus_rgb`, `normalize_for_model`, and `compute_quality_metrics` (Laplacian variance, brightness, retina FOV coverage, glare fraction).
  7. [src/dataset.py](file:///home/boobesh/projects/FInal_year/ml/src/dataset.py) — `build_aptos_5fold_splits` (Stratified 5-fold), `build_idrid_external_csv`, `compute_class_weights`, `make_weighted_sampler`, and `DRDataset`.
  8. [src/augmentations.py](file:///home/boobesh/projects/FInal_year/ml/src/augmentations.py) — Fundus-safe Albumentations pipeline (`build_train_augmentations`).
  9. [src/models.py](file:///home/boobesh/projects/FInal_year/ml/src/models.py) — `DRClassifier` (GAP + single linear head enabling exact zero-backprop CAM) and `DualOutputONNXWrapper` exporting `(logits, conv_features)`.
  10. [src/losses.py](file:///home/boobesh/projects/FInal_year/ml/src/losses.py) — `FocalCrossEntropyLoss` and `HybridDistillationLoss` (Focal CE + Temperature KL + Cosine feature alignment).
  11. [src/metrics.py](file:///home/boobesh/projects/FInal_year/ml/src/metrics.py) — `compute_all_metrics` (QWK, Accuracy, Macro-F1, Weighted-F1, ECE, Referable DR `>=2` & VTDR `>=3` Sensitivity/Specificity/PPV/NPV/AUROC, confusion matrix) and `fit_temperature_scaling` (LBFGS).
  12. [src/gradcam.py](file:///home/boobesh/projects/FInal_year/ml/src/gradcam.py) — `compute_cam_heatmap`, `overlay_cam_on_rgb`, and `evaluate_cam_against_lesion_mask` (Pointing-Game hit, energy inside lesions, top-20% IoU).
  13. [src/trainer_utils.py](file:///home/boobesh/projects/FInal_year/ml/src/trainer_utils.py) — Shared seeding, dataloaders, AMP training loop, best-QWK checkpointing, and Temperature Scaling calibration.
  14. [scripts/prepare_datasets.py](file:///home/boobesh/projects/FInal_year/ml/scripts/prepare_datasets.py) — Dataset split builder and optional `224×224` PNG pre-cacher.
  15. [train_teacher.py](file:///home/boobesh/projects/FInal_year/ml/train_teacher.py) — CLI entrypoint for Teacher (`resnet152`) training.
  16. [train_distill.py](file:///home/boobesh/projects/FInal_year/ml/train_distill.py) — CLI entrypoint for Student (`mobilenetv3_large_100`) `--mode baseline` and `--mode distill`.
  17. [evaluate_ieee.py](file:///home/boobesh/projects/FInal_year/ml/evaluate_ieee.py) — Multi-model evaluator generating `ieee_ablation_table.csv`/`.md`, confusion matrices, Referable DR ROC curves, Grad-CAM grids, and optional IDRiD lesion faithfulness JSON.
  18. [export_onnx.py](file:///home/boobesh/projects/FInal_year/ml/export_onnx.py) — Exports FP32, FP16, and dynamic INT8 dual-output ONNX models, `head_weights.json`, `model_metadata.json`, and `onnx_benchmark.csv` (with `dynamo=False` compatibility guard for PyTorch 2.5+).
* **Verification Executed:**
  * Compiled all 15 `.py` files via `python3 -m py_compile` (`0` syntax errors).
  * Validated `DRScreen_Phase1_Colab.ipynb` JSON structure (`nbformat == 4`, 19 cells).
  * Checked local Python environment: `numpy` present; GPU/DL runtime dependencies (`torch`, `timm`, `cv2`, `onnx`, `onnxruntime`, `sklearn`) intentionally deferred to Google Colab T4 execution.

---

## Entry 04 — Engineering Log Initialization
* **Timestamp:** 2026-12-20 14:16 IST
* **Action:** Created [PROJECT_ACTIVITY_LOG.md](file:///home/boobesh/projects/FInal_year/PROJECT_ACTIVITY_LOG.md) in the workspace root so all future training runs, metrics, Phase 2 PWA/Backend builds, Phase 3 benchmarks, and Phase 4 IEEE paper revisions are recorded chronologically.

---

## Entry 05 — Kaggle `KGAT_` Token Compatibility & Secret Protection
* **Timestamp:** 2026-12-20 14:31 IST
* **Finding:** User's Kaggle credential in `creds.txt` uses Kaggle's modern `KGAT_...` Personal Access Token format rather than a legacy `{"username", "key"}` JSON key. Modern `kaggle` CLI (`>= 1.8.0`) authenticates `KGAT_` tokens via `~/.kaggle/access_token` or `KAGGLE_API_TOKEN` (putting `KGAT_` inside legacy `kaggle.json` causes auth errors).
* **Actions Taken:**
  * Updated [requirements.txt](file:///home/boobesh/projects/FInal_year/ml/requirements.txt) to `kaggle>=1.8.0`.
  * Updated [DRScreen_Phase1_Colab.ipynb](file:///home/boobesh/projects/FInal_year/ml/DRScreen_Phase1_Colab.ipynb) (install & auth cells) to upgrade `kaggle` and seamlessly support uploading `creds.txt` / pasting a `KGAT_` token (sets `/root/.kaggle/access_token` + `KAGGLE_API_TOKEN`) as well as legacy `kaggle.json`.
  * Created [.gitignore](file:///home/boobesh/projects/FInal_year/.gitignore) excluding `creds.txt`, `kaggle.json`, `access_token`, `.env`, raw datasets, and model checkpoints from Git.

---

## Entry 06 — Phase 1 Colab Run #1 Results (APTOS Fold 0) & ONNX Export Fix
* **Timestamp:** 2026-12-20 15:38 IST
* **Environment:** Google Colab GPU (APTOS 2019 Fold 0 validation)
* **Observed Classification & Distillation Metrics (`APTOS_val_f0`):**
  * `Teacher_ResNet152` (58.15M params, 222.75 MB): `QWK = 0.9073`, `Acc = 0.8117`, `Macro-F1 = 0.6561`, `Ref-Sens = 0.9430`, `Ref-Spec = 0.9241`, `Ref-AUROC = 0.9816`, `ECE = 0.0349`, `Temp = 1.1305`.
  * `Student_Baseline` (`mobilenetv3_large_100`, 4.21M params, 16.27 MB): `QWK = 0.9116`, `Acc = 0.8417`, `Macro-F1 = 0.6955`, `Ref-Sens = 0.9463`, `Ref-Spec = 0.9195`, `Ref-AUROC = 0.9833`, `ECE = 0.0428`, `Temp = 1.5017`.
  * `Student_KD` (`mobilenetv3_large_100` distilled from `ResNet152`, 4.21M params): `QWK = 0.9192`, `Acc = 0.8158`, `Macro-F1 = 0.6673`, `Ref-Sens = 0.9597`, `Ref-Spec = 0.9241`, `Ref-AUROC = 0.9851`, `ECE = 0.0371`, `Temp = 1.0332`.
* **Observed ONNX Benchmark (`export_bundle/`):**
  * `drscreen_student_fp32.onnx`: `11.34 MB`, `22.23 ms` mean CPU latency (`27.63 ms` p95), `QWK = 0.9192`, `Ref-Sens = 0.9597`, `Ref-AUROC = 0.9851`, `top1_match = 1.0000` (exact PyTorch parity).
  * `drscreen_student_fp16.onnx`: Failed load due to `GlobalAveragePool` FP16/FP32 output type mismatch.
  * `drscreen_student_int8.onnx` (dynamic quantization): `3.03 MB`, `QWK` degraded to `0.7860` and CPU latency increased to `162.12 ms` due to dynamic Conv dequant overhead on MobileNetV3.
* **Fix Applied in [export_onnx.py](file:///home/boobesh/projects/FInal_year/ml/export_onnx.py):**
  * Added `op_block_list=["GlobalAveragePool", "ReduceMean", "Flatten", "Gemm"]` to FP16 conversion to eliminate the tail type mismatch.
  * Replaced uncalibrated `quantize_dynamic` with `quant_pre_process` + **QDQ Static INT8 Quantization** (`quantize_static`, `per_channel=True`) calibrated on 4 validation batches (128 images).
* **Next Action:** Re-run Cell 13 (and Cell 7b + 11 for zero-shot **IDRiD** cross-dataset metrics) if desired, or proceed to **Phase 2** using the already-verified `drscreen_student_fp32.onnx` (`11.34 MB`, `22.23 ms`, `95.97%` Referable Sensitivity) / updated FP16/QDQ INT8.

---

## Entry 07 — Phase 2 PWA & Backend Integration Specification Published
* **Timestamp:** 2026-12-21 10:05 IST
* **Decision:** Confirmed **Offline-First PWA first** (convertible to native Android APK later via Capacitor), dividing Phase 2 development so teammate builds `pwa/` + `backend/` against the locked Phase 1 ONNX contract before repository merge.
* **Artifact Created:** [PWA_BACKEND_INTEGRATION_SPEC.md](file:///home/boobesh/projects/FInal_year/PWA_BACKEND_INTEGRATION_SPEC.md)
* **Contents Specified:**
  * Exact `export_bundle/` contract (`"image"` `float32[1,3,224,224]` → `"logits"` `float32[1,5]` + `"conv_features"` `float32[1,960,7,7]`, `head_weights.json`, `model_metadata.json` with `T = 1.0332`).
  * 1:1 Browser Canvas Quality Gate (`coverage >= 0.30`, brightness `[25, 230]`, glare `<= 0.35`, Laplacian blur `>= 35.0`) and Ben Graham (`sigmaX = 10.0`) + ImageNet normalization specs.
  * Zero-backprop browser Grad-CAM formula (`7×7` weighted feature sum + JET overlay).
  * Offline-first PWA architecture (`React + Vite + Tailwind + vite-plugin-pwa + Dexie + onnxruntime-web` with self-hosted `.wasm` + Capacitor wrapper readiness).
  * FastAPI REST contract (`/health`, `/api/v1/screenings/sync`, `/api/v1/reports/generate` via Groq free-tier RAG grounded in KG Hospital severity guidelines, `/api/v1/reports/{id}/pdf`, `/api/v1/push/subscribe`, `/api/v1/push/notify-referable`).

---

## Entry 08 — End-to-End Friend Handoff Guide & Gitignore Hardening
* **Timestamp:** 2026-12-21 10:08 IST
* **Actions Taken:**
  * Hardened [.gitignore](file:///home/boobesh/projects/FInal_year/.gitignore) to also ignore `.env.*` (keeping `!.env.example`), `pwa/node_modules/`, `pwa/dist/`, `.venv/`, `*.db`/`*.sqlite3`.
  * Added `ort.env.wasm.numThreads = 1` requirement to [PWA_BACKEND_INTEGRATION_SPEC.md](file:///home/boobesh/projects/FInal_year/PWA_BACKEND_INTEGRATION_SPEC.md) to avoid `SharedArrayBuffer` COOP/COEP errors across static hosts.
  * Created [FRIEND_HANDOFF_GUIDE.md](file:///home/boobesh/projects/FInal_year/FRIEND_HANDOFF_GUIDE.md) containing:
    * Step-by-step GitHub `init`/`push` instructions for `main` and branch-isolated PR workflow (`feat/pwa-backend`) for zero merge conflicts.
    * Required skills (`modern-web-guidance` for frontend/PWA) and exact npm/pip dependencies.
    * 5 modular, copy-pasteable AI prompts covering PWA scaffold, exact Quality Gate + Ben Graham + ONNX + Grad-CAM, offline clinical UI + Dexie, FastAPI + Groq RAG + ReportLab PDF + VAPID Web Push, and end-to-end verification.
    * `.env.example` templates, VAPID key generation command, and common offline/mobile pitfall fixes.

---

## Entry 09 — Phase 1 Colab Run #2 ONNX Export & Quantization Benchmark (Locked Deployment Model)
* **Timestamp:** 2026-12-21 10:53 IST
* **Observed ONNX Benchmark (`export_bundle/onnx_benchmark.csv`):**
  * `drscreen_student_fp32.onnx`: `11.34 MB` | `19.84 ms` mean (`28.41 ms` p95) | `QWK = 0.9221` | `Acc = 0.8417` | `Ref-Sens = 0.9564` | `Ref-AUROC = 0.9850` | `top1_match = 1.0000`.
  * **`drscreen_student_fp16.onnx` (Selected PWA Model):** **`5.71 MB`** | **`18.61 ms` mean (`22.61 ms` p95)** | **`QWK = 0.9222`** | `Acc = 0.8417` | `Ref-Sens = 0.9564` | `Ref-AUROC = 0.9849` | `top1_match = 0.9973` (`max_logit_diff = 0.0252`).
  * `drscreen_student_int8.onnx` (Calibrated Static QDQ): `3.29 MB` | `34.72 ms` mean (`45.49 ms` p95) | `QWK = 0.8179` | `Acc = 0.7517` | `Ref-Sens = 0.9564` | `Ref-AUROC = 0.9808` | `top1_match = 0.8104`.
* **Decision:** Lock **`drscreen_student_fp16.onnx`** (`5.71 MB` — ~39× smaller than `ResNet152` 222.75 MB checkpoint) as the primary Phase 2 PWA model, and retain all 3 ONNX variants in `onnx_benchmark.csv` as an IEEE deployment precision ablation study.

---

## Entry 10 — Local Extraction & Verification of `export_bundle/` and `results/`
* **Timestamp:** 2026-12-21 10:59 IST
* **Actions Taken:**
  * Extracted `ml/export_bundle-20261221T052618Z-1-001.zip` and `ml/results-20261221T052649Z-1-001.zip` into `/home/boobesh/projects/FInal_year/ml/export_bundle/` and `/home/boobesh/projects/FInal_year/ml/results/`, and removed the temporary zip archives.
  * Verified `model_metadata.json` (`backbone: mobilenetv3_large_100`, `img_size: 224`, `temperature: 0.9894`, `use_ben_graham: true`) and `head_weights.json` (`weights: 5 x 960`, `bias: 5`).
  * Recorded Run #2 `ieee_ablation_table.csv` (`APTOS_val_f0`):
    * `Teacher_ResNet152`: `QWK = 0.9029`, `Acc = 0.8090`, `Macro-F1 = 0.6569`, `Ref-Sens = 0.9597`, `Ref-Spec = 0.9172`, `Ref-AUROC = 0.9810`, `ECE = 0.0477`.
    * `Student_Baseline`: `QWK = 0.9208`, `Acc = 0.8472`, `Macro-F1 = 0.6932`, `Ref-Sens = 0.9597`, `Ref-Spec = 0.9287`, `Ref-AUROC = 0.9818`, `ECE = 0.0203`.
    * `Student_KD`: `QWK = 0.9221`, `Acc = 0.8417`, `Macro-F1 = 0.7123`, `Ref-Sens = 0.9564`, `Ref-Spec = 0.9310`, `Ref-AUROC = 0.9850`, `ECE = 0.0344`.
  * Visually verified `gradcam_Student_KD.png` and `cm_Student_KD_APTOS_val_f0.png`.
  * Updated [PWA_BACKEND_INTEGRATION_SPEC.md](file:///home/boobesh/projects/FInal_year/PWA_BACKEND_INTEGRATION_SPEC.md) with exact Run #2 `T = 0.9894` and Macro-F1/Specificity metrics.

---

## Entry 11 — Phase 2 `pwa/` + `backend/` + ONNX Model Integration Audit & Verification
* **Timestamp:** 2026-12-21 19:52 IST
* **Verified Components:**
  * **Model Bundle Parity:** Confirmed `pwa/public/models/drscreen_student_fp16.onnx` (`5.71 MB`) is byte-for-byte identical to `ml/export_bundle/drscreen_student_fp16.onnx`, alongside `head_weights.json`, `model_metadata.json`, and `onnx_benchmark.csv`.
  * **Live WASM ONNX Runtime Test:** Verified `onnxruntime-web/wasm` (`numThreads = 1`) loads `drscreen_student_fp16.onnx` and outputs `logits [1, 5]` and `conv_features [1, 960, 7, 7]` cleanly (`291.01 ms` single-thread Node WASM smoke run).
  * **PWA Unit Tests, Typecheck & Production Build (`pwa/`):**
    * `npm ci` copied 26 ORT runtime files to `pwa/public/ort/`.
    * `npm test` (Vitest): **10 / 10 tests passed** (`qualityGate`, `preprocess`, `onnxRunner math`, `gradcam`).
    * `npm run typecheck` (`tsc --noEmit`): **0 errors**.
    * `npm run build`: succeeded (`dist/sw.js` generated via Workbox `injectManifest`, precaching **51 entries / 25,030.45 KiB**).
  * **Backend Fix & Pytest Suite (`backend/`):**
    * Caught `ModuleNotFoundError: No module named 'app'` when running bare `pytest`; added [pyproject.toml](file:///home/boobesh/projects/FInal_year/backend/pyproject.toml) (`pythonpath = ["."]`, `testpaths = ["tests"]`).
    * `.venv/bin/pytest -v`: **5 / 5 integration tests passed** (`test_health_endpoint`, `test_sync_idempotency_and_listing`, `test_generate_report_fallback_en_and_ta`, `test_pdf_download`, `test_push_subscribe_and_notify`).
* **Remaining Runtime Setup (User Action):**
  * Create `backend/.env` and `pwa/.env` from `.env.example` with a free `GROQ_API_KEY` and generated VAPID keys (`npx --yes web-push generate-vapid-keys`) to enable live Groq RAG + Web Push (deterministic fallback & offline screening already work without keys).

---

## Entry 12 — First Review PPT & IEEE / $0-APC Journal Research Document Generated
* **Timestamp:** 2026-12-21 20:50 IST
* **Actions Taken:**
  * Created [IEEE_RESEARCH_DOCUMENT.md](file:///home/boobesh/projects/FInal_year/IEEE_RESEARCH_DOCUMENT.md) containing a ready-to-use Abstract, Index Terms, KG & Lotus Hospital clinical workflow grounding, 6-paper Literature Review Matrix, exact math formulations (Focal CE, Hybrid KD, Temperature Scaling, Zero-Backprop Grad-CAM, Ben Graham & Quality Gate), verified Phase 1 Tables I–III, Phase 2 software verification results, and a submission checklist for IEEE Conferences vs. $0-APC Hybrid Journals.
  * Generated [DRScreen_First_Review.pptx](file:///home/boobesh/projects/FInal_year/DRScreen_First_Review.pptx) (13 slides) preserving the `DRScreen_Zeroth_Review_new.pptx` theme/layout, updating Slides 1–10 with Phase 1 & Phase 2 progress, and adding Slides 11–13 with ablation/ONNX tables and embedded ROC, Confusion Matrix, and Grad-CAM figures.

---

## Entry 13 — Official `TEAM 1.pptx` Template Filled & IEEE Word Manuscript (`.docx`) Generated
* **Timestamp:** 2026-12-21 20:53 IST
* **Actions Taken:**
  * Filled the official 28-slide KGiSL Institute of Technology template ([ml/TEAM 1.pptx](file:///home/boobesh/projects/FInal_year/ml/TEAM%201.pptx)) into [TEAM_1_DRScreen_Review_I.pptx](file:///home/boobesh/projects/FInal_year/TEAM_1_DRScreen_Review_I.pptx) (1.6 MB), populating all 28 slides: Title, Problem Statement, Objectives, 10-paper Literature Review (Slides 4–6), Existing vs. Proposed Methodology, System Architecture, Workflow, Implementation, 3 Module Descriptions, Results & Analysis (Ablation Table, ONNX Benchmark Table, ROC Curve, Confusion Matrices, Grad-CAM Grid, Full-Stack Software Verification), Clinical Grounding, Capacitor APK Migration, Advantages/Applications, Conclusion, Future Works, Publication Plan, and References.
  * Generated [DRScreen_IEEE_Research_Paper.docx](file:///home/boobesh/projects/FInal_year/DRScreen_IEEE_Research_Paper.docx) (1.3 MB) with Times New Roman academic formatting, 4 styled tables (Literature Review, Ablation, ONNX Benchmark, Confusion Matrix), and 3 embedded publication figures (`roc_referable_APTOS_val_f0.png`, `cm_Student_KD_APTOS_val_f0.png`, `gradcam_Student_KD.png`).

---

## Entry 14 — 3-Person Speaker Notes & Plain-English Viva Glossary Created
* **Timestamp:** 2026-12-22 07:52 IST
* **Actions Taken:**
  * Inspected all 28 slides of [TEAM 1 — DRScreen Review I (Updated).pptx](file:///home/boobesh/projects/FInal_year/TEAM%201%20%E2%80%94%20DRScreen%20Review%20I%20(Updated).pptx).
  * Created [SPEAKER_NOTES_AND_GLOSSARY.md](file:///home/boobesh/projects/FInal_year/SPEAKER_NOTES_AND_GLOSSARY.md) containing balanced slide-by-slide speaker scripts for all 3 presenters (Boobesh Kumar S, Adithya S, Kishore S) plus a plain-English viva glossary covering Knowledge Distillation, Focal CE, KL Divergence, Cosine Alignment, QWK, Temperature Scaling/ECE, Quality Gate/Laplacian Variance, Ben Graham enhancement, Zero-Backprop Grad-CAM, ONNX FP32/FP16/INT8, PWA/Workbox/IndexedDB, Groq RAG, VAPID Web Push, and Capacitor.

---

## Upcoming Log Template (To Be Appended As Executed)

### [Pending] Entry 05 — Phase 1 Colab Training & Benchmark Results
* **Run Environment:** Google Colab T4 GPU
* **Metrics to Record Once Run Completes:**
  * Teacher (`resnet152`, Fold 0): QWK, Acc, Ref-Sens, Ref-AUROC, ECE, Model Size
  * Student Baseline (`mobilenetv3_large_100`, no KD): QWK, Acc, Ref-Sens, Ref-AUROC, ECE
  * Student KD (`mobilenetv3_large_100`, distilled): QWK, Acc, Ref-Sens, Ref-AUROC, Fitted Temp $T$, ECE before/after
  * Zero-Shot IDRiD External Validation metrics
  * ONNX Parity & Latency (`fp32`, `fp16`, `int8`: Size MB, CPU ms, Top-1 match)

### [Pending] Entry 06 — Phase 2 PWA + FastAPI + Groq RAG + Web Push Integration
### [Pending] Entry 07 — Phase 3 Device Latency, Quality Gate Stress Test & SUS Usability Study
### [Pending] Entry 08 — Phase 4 IEEE Manuscript & Final Viva Submission
