# DRScreen — 3-Person Speaker Notes & Viva Technical Glossary

**Presentation Deck:** [TEAM 1 — DRScreen Review I (Updated).pptx](file:///home/boobesh/projects/FInal_year/TEAM%201%20%E2%80%94%20DRScreen%20Review%20I%20(Updated).pptx) (28 Slides)  
**Target Duration:** ~12–15 minutes total (~25–35 seconds per slide)

---

## Speaker Role Split (3 Presenters)

* **Speaker 1 — Boobesh Kumar S (ML & Knowledge Distillation Lead):**
  * **Owns:** Slides `1–3` (Intro, Problem, Objectives), `8` (Methodology), `11–12` (Implementation & Module 1), `15–19` (ML Results, ONNX, ROC/CM, Grad-CAM), `24–26` (Conclusion, Future Work, Publication).
* **Speaker 2 — Adithya S (Clinical Grounding, Literature & PWA Edge Lead):**
  * **Owns:** Slides `4–7` (Literature Review & Existing System), `9–10` (System Architecture & Workflow), `13` (Module 2: Offline PWA, Quality Gate & Grad-CAM), `21–22` (KG & Lotus Hospital Alignment, Capacitor APK).
* **Speaker 3 — Kishore S (Backend, RAG, Web Push & Verification Lead):**
  * **Owns:** Slides `14` (Module 3: FastAPI, Groq RAG, PDF & Web Push), `20` (Full-Stack Verification), `23` (Advantages & Applications), `27–28` (References & Thank You / Q&A Handoff).

*(Tip: Alternate smoothly at the section breaks—Speaker 1 opens → Speaker 2 handles Literature & PWA Architecture → Speaker 1 presents ML/Results → Speaker 3 covers Backend/Verification → Speaker 1 closes.)*

---

## Part 1 — Slide-by-Slide Speaker Notes (Slides 1–28)

### Slide 1 — Title Slide *(Speaker 1: Boobesh)*
> "Good morning/afternoon respected panel members and our guide Mr. ManiKandan sir. I am Boobesh Kumar, along with my teammates Adithya and Kishore from the Department of CSE. Today we present **DRScreen** — an explainable, offline-first mobile AI system for Diabetic Retinopathy triage."

### Slide 2 — Problem Statement *(Speaker 1: Boobesh)*
> "Diabetic Retinopathy is a leading cause of preventable blindness, and as confirmed in our KG Hospital field visit, early-to-moderate stages are asymptomatic—patients don't notice vision loss until damage is severe. Rural primary health centers lack ₹50k–₹1L tabletop fundus cameras and ophthalmologists. Meanwhile, standard deep learning models like ResNet152 are over 220 MB and need cloud GPUs, which fails when rural clinics have poor internet or noisy mobile lens captures."

### Slide 3 — Project Objectives *(Speaker 1: Boobesh)*
> "To solve this, we set four clear objectives: first, classify retinal images into all five ICDR severity grades (0 to 4) and flag referable cases (Grade ≥ 2); second, compress a heavy ResNet152 teacher into a 5.71 MB FP16 model that runs 100% offline in a mobile browser; third, add a pre-inference Quality Gate and zero-backprop Grad-CAM heatmaps for visual trust; and fourth, generate immediate offline triage reports with optional online Groq RAG and Web Push sync."

### Slides 4, 5 & 6 — Literature Review (1/3, 2/3, 3/3) *(Speaker 2: Adithya)*
> *(Slide 4)* "We reviewed 10 key peer-reviewed studies from 2018 to 2025. Early works like IDRiD [2018] gave us standardized Indian clinical benchmarks, while Berbar [2022] used hand-crafted LBP features which lack deep lesion representation, and de Oliveira [2023] validated smartphone retinal capture without on-device AI."
> *(Slide 5)* "Recent CNN studies from 2023–2024—such as Mahmood in *Heliyon* and Thanikachalam in *BMC Medical Imaging*—achieved strong accuracy but rely on heavy cloud models unsuitable for offline smartphones."
> *(Slide 6)* "Most recently, calibration studies [2024] highlighted temperature scaling, and Dejene et al. [2025] applied knowledge distillation to MobileNet. However, none combine distilled FP16 browser inference, a pre-inference quality gate, zero-backprop Grad-CAM, and grounded clinical reporting in one offline-first PWA."

### Slide 7 — Existing System *(Speaker 2: Adithya)*
> "From our hospital audits, existing systems have three major gaps: at Lotus Eye Hospital, the existing conventional CV tool only outputs binary DR present or absent—no 5-grade severity. At KG Hospital, rural camp images still wait for manual specialist grading. And typical cloud AI tools fail completely offline and offer no blur/glare rejection or visual explanation."

### Slide 8 — Proposed Methodology *(Speaker 1: Boobesh)*
> "Our methodology has four tightly linked stages: first, a deterministic Quality Gate checks retinal field-of-view, brightness, glare, and Laplacian blur before preprocessing with Ben Graham contrast enhancement; second, Hybrid Knowledge Distillation transfers knowledge from ResNet152 to MobileNetV3-Large; third, dual-output FP16 ONNX enables zero-backprop Grad-CAM right in the browser; and fourth, an offline-first PWA syncs with FastAPI when online."

### Slide 9 — System Architecture *(Speaker 2: Adithya)*
> "Here is our two-layer architecture. **Layer 1** runs 100% offline inside the mobile PWA using React, Vite, Workbox, and IndexedDB: the image passes the Quality Gate, Ben Graham preprocessing, and our 5.71 MB FP16 ONNX model via ONNX Runtime Web, producing the DR grade and Grad-CAM overlay locally. **Layer 2** is our optional FastAPI backend that syncs queued records when internet returns to generate Groq RAG reports, PDFs, and clinic Web Push alerts."

### Slide 10 — System Workflow *(Speaker 2: Adithya)*
> "In the clinic workflow: the health worker enters an anonymized PHC patient code—no PII is stored—captures or uploads the retinal image, and gets instant Quality Gate feedback if it's blurry or overexposed. Once accepted, local inference runs in milliseconds, saves the Grad-CAM and English/Tamil triage report offline in IndexedDB, and auto-syncs whenever the device goes online."

### Slide 11 — Implementation Details *(Speaker 1: Boobesh)*
> "For implementation: Phase 1 ML training was run on Google Colab T4 GPU using PyTorch and `timm` on APTOS 2019 (3,662 images, Fold 0 validation N=733) with weighted sampling and Focal Cross-Entropy to handle class imbalance. We exported dual-output ONNX (opset 17) to FP16 and INT8. Phase 2 built the React/Workbox PWA with self-hosted WASM files and the FastAPI + SQLAlchemy + Groq + ReportLab + `pywebpush` backend."

### Slide 12 — Module 1: Dataset, Distillation & ONNX Export *(Speaker 1: Boobesh)*
> "Module 1 handles the AI pipeline. We built deterministic 5-fold stratified splits and 224×224 Ben Graham pre-caching. We fine-tuned a 58.15M-parameter ResNet152 teacher, then distilled it into a 4.21M-parameter MobileNetV3-Large student using both soft-label KL divergence and cosine feature alignment. Finally, LBFGS temperature scaling (T=0.9894) calibrated confidence and `export_onnx.py` produced our 5.71 MB FP16 bundle."

### Slide 13 — Module 2: Offline PWA, Quality Gate & Grad-CAM *(Speaker 2: Adithya)*
> "Module 2 ensures browser math matches Python 1:1. `qualityGate.ts` rejects bad captures using Laplacian blur (< 35) and exposure/glare checks. `preprocess.ts` performs tight border cropping and separable Gaussian Ben Graham enhancement. `onnxRunner.ts` runs single-threaded WASM offline with zero CDN calls, and `gradcam.ts` multiplies the `[1, 960, 7, 7]` feature map by `head_weights.json` to render the interactive opacity heatmap."

### Slide 14 — Module 3: FastAPI, RAG, PDF & Web Push *(Speaker 3: Kishore)*
> "Module 3 is our online sync layer. `/api/v1/screenings/sync` performs idempotent upserts using client UUIDs so retries never create duplicates. When `GROQ_API_KEY` is active, `rag_service.py` uses Groq `llama-3.3-70b-versatile` strictly grounded in ICDR and KG Hospital referral rules—with automatic deterministic fallback if offline or rate-limited. ReportLab generates a 1-page A4 clinical PDF, and `pywebpush` sends VAPID Web Push alerts for Referable DR."

### Slide 15 — Results: Knowledge Distillation Ablation *(Speaker 1: Boobesh)*
> "Looking at Table 1 on APTOS 2019 Fold 0 (N=733): our distilled MobileNetV3-Large student has **13.8× fewer parameters** than the ResNet152 teacher (4.21M vs. 58.15M) and yet **outperforms the teacher** on QWK (**0.9221** vs. 0.9029), Macro-F1 (**0.7123** vs. 0.6569), and Referable AUROC (**0.9850** vs. 0.9810), while improving Macro-F1 by +0.0191 over the non-distilled student baseline."

### Slide 16 — Results: ONNX Edge Export & Precision *(Speaker 1: Boobesh)*
> "In our ONNX deployment benchmark across all 733 validation images: **FP16** cuts the model size in half from 11.34 MB down to **5.71 MB**—39× smaller than the 222.75 MB teacher checkpoint—while running in **18.61 ms** mean CPU latency and keeping **99.73%** top-1 agreement with FP32 (QWK **0.9222**). Static QDQ INT8 shrank to 3.29 MB but dropped QWK to 0.8179 due to depthwise convolution sensitivity, proving FP16 is the optimal edge format."

### Slide 17 — Results: ROC Curve & Confusion Matrix *(Speaker 1: Boobesh)*
> "On the left, the Referable DR (Grade ≥ 2) ROC curve shows **0.985 AUROC** for our distilled student. On the right, the confusion matrix shows a crucial clinical safety result: out of **298 Referable DR cases (G2–G4)**, **zero were misclassified as No DR (G0)**—only 14 fell into Mild (G1), giving 95.30% argmax sensitivity, and **95.64% sensitivity** (`285/298`) under our clinical `P(G2..G4) >= 0.50` triage rule."

### Slide 18 — Results: Teacher & Baseline Matrices *(Speaker 1: Boobesh)*
> "Comparing the Teacher and Baseline confusion matrices side-by-side explains why Macro-F1 rose to 0.7123: Knowledge Distillation strengthened diagonal recall on the minority Severe (G3) and Proliferative (G4) grades where class imbalance normally hurts lightweight models."

### Slide 19 — Results: Zero-Backprop Grad-CAM *(Speaker 1: Boobesh)*
> "Slide 19 shows our client-compatible Grad-CAM overlays across Grades 0 to 4. Notice how the red high-activation regions highlight retinal lesions like exudates and hemorrhages rather than black borders—computed in the browser without backpropagation. As noted, these are qualitative class-attribution maps rather than pixel-level segmentation."

### Slide 20 — Results: Full-Stack Verification *(Speaker 3: Kishore)*
> "We verified the entire integrated software stack: all **10/10 Vitest unit tests** pass for Quality Gate, Ben Graham preprocessing, softmax calibration, and Grad-CAM; the Vite + Workbox production build passes with **0 TypeScript errors** and precaches **51 offline assets (25.03 MB)**; single-thread WASM execution of the FP16 ONNX model succeeded; and **5/5 FastAPI Pytest** integration tests pass."

### Slide 21 — Clinical Workflow Alignment *(Speaker 2: Adithya)*
> "Every design decision maps back to our February 2026 Coimbatore hospital visits: KG Hospital's ₹20k–₹25k smartphone attachment feasibility and severity-based referral windows (Routine 12 months, Mild 6–12 months, Moderate 4–6 weeks, Severe 1–2 weeks, PDR 24–72 hours), and Lotus Eye Hospital's need to upgrade from binary CV detection to 5-grade severity with visual explanations."

### Slide 22 — PWA to Native Android APK Migration *(Speaker 2: Adithya)*
> "Because the PWA is built in React, TypeScript, and Vite with a clean `platform.ts` abstraction and `capacitor.config.ts` already in place, converting to an installable Android APK via **Capacitor** requires zero UI or ML rewrite—and lets us add `@capacitor/camera` for fine torch/autofocus control with 20D lenses."

### Slide 23 — Advantages & Applications *(Speaker 3: Kishore)*
> "In summary, DRScreen's key advantages are its 5.71 MB offline footprint, 95.64% Referable DR sensitivity, zero-backprop Grad-CAM transparency, and bilingual English/Tamil clinical reports. Its primary applications are rural Primary Health Centres, community diabetic screening camps, and tele-ophthalmology triage prioritization."

### Slide 24 — Conclusion *(Speaker 1: Boobesh)*
> "To conclude, DRScreen proves that Hybrid Knowledge Distillation and FP16 ONNX quantization can deliver specialist-grade 5-class DR triage (0.9222 QWK, 0.9849 AUROC) completely offline inside an ordinary smartphone browser, backed by a verified Quality Gate, Grad-CAM, and Groq RAG sync pipeline."

### Slide 25 — Future Work *(Speaker 1: Boobesh)*
> "Our immediate next steps for Phase 3 and 4 are: running zero-shot cross-dataset evaluation on **IDRiD** (including Grad-CAM overlap against expert lesion masks), completing 5-fold cross-validation mean ± SD, benchmarking real Android smartphone latency, conducting an N=10–15 SUS usability study, and packaging the Capacitor Android APK."

### Slide 26 — Publication Plan *(Speaker 1: Boobesh)*
> "Our research manuscript is drafted in IEEE two-column format (`DRScreen_IEEE_Research_Paper.pdf`). After adding the Zero-Shot IDRiD benchmark, we plan to submit to an IEEE healthcare/edge-AI conference and/or $0-fee hybrid subscription journals such as Springer *Health Information Science and Systems*, *Journal of Imaging Informatics in Medicine*, or Elsevier *Biomedical Signal Processing and Control*."

### Slide 27 & 28 — References & Thank You *(Speaker 3: Kishore)*
> "These are our 20 peer-reviewed references covering DR prevalence, ICDR grading, smartphone fundus imaging, knowledge distillation, calibration, and RAG. Thank you for your time—we are now open to your questions and feedback."

---

## Part 2 — Plain-English Viva Glossary (What Every Term Means & What We Did)

Use this cheat sheet if panel members ask *"What does X mean?"* or *"Why did you choose Y?"*

### 1. AI & Knowledge Distillation Terms
* **Transfer Learning / Fine-Tuning:** Instead of training a CNN from random weights, we started with **ImageNet-pretrained** weights (which already know edges, textures, and shapes) and fine-tuned all layers on **APTOS 2019** retinal fundus images.
* **Teacher–Student Knowledge Distillation (KD):**
  * *What it means:* A training technique where a large, accurate neural network (**Teacher**, `ResNet152`, 58.15M params, 222.75 MB) teaches a small, mobile-friendly network (**Student**, `MobileNetV3-Large`, 4.21M params) to mimic its predictions and internal feature representations.
  * *What we did:* Trained `ResNet152` first, froze it, and trained `MobileNetV3-Large` using three combined signals:
    1. **Hard-Label Focal Cross-Entropy ($\alpha=0.4$, $\gamma=1.5$):** Focuses training on hard/minority DR grades (Severe G3, Proliferative G4) so the model doesn't just memorize majority Grade 0.
    2. **Soft-Label KL Divergence ($T_{\text{kd}}=4.0$):** Softens the Teacher's logits with temperature 4.0 so the Student learns subtle inter-class relationships (e.g., *"this Moderate image has some Severe-like features"*).
    3. **Cosine Feature Alignment ($\beta=0.2$):** Uses a linear projection ($960 \to 2048$) so the Student's pooled feature vector points in the same direction as the Teacher's.
* **Why did `Student_KD` beat `Teacher_ResNet152` (QWK 0.9221 vs. 0.9029)?**
  * On a 3,662-image dataset, a huge 58M-param model can overfit slightly, whereas the compact 4.21M-param MobileNetV3 regularized by soft Teacher targets + Focal CE generalizes better on unseen validation images.

### 2. Evaluation & Calibration Metrics
* **QWK (Quadratic Weighted Kappa = `0.9222`):** The standard competition metric for 5-grade DR. Unlike plain accuracy, QWK penalizes **distant errors quadratically**—predicting Grade 0 for a Grade 4 eye is penalized 16× more heavily than predicting Grade 3 for Grade 4.
* **Referable DR (Grade ≥ 2) Sensitivity (`95.64%`) & AUROC (`0.9849`):**
  * *What it means:* Grades 2, 3, and 4 require an ophthalmologist referral. **Sensitivity** = % of true referable patients correctly flagged. In medical screening, missing a sick patient (false negative) is far worse than an extra checkup, so we prioritize high sensitivity (**95.64%**, with **0/298** referable cases missed as Grade 0).
* **Temperature Scaling ($T = 0.9894$) & ECE (`0.0344`):**
  * *What it means:* Neural networks can be overconfident (saying 99% when wrong). **ECE (Expected Calibration Error)** measures how well confidence matches actual accuracy (lower is better; `0.0344` = ~3.4% gap). **Temperature Scaling** divides raw logits by a learned scalar $T$ (`0.9894`) before softmax so displayed confidence percentages are trustworthy.

### 3. Preprocessing, Quality Gate & Explainable AI (XAI)
* **Image Quality Gate:** A fast pre-check before AI runs:
  * **Retina FOV Coverage (`>= 30%`):** Ensures the circular retina isn't tiny or missing.
  * **Brightness `[25, 230]` & Glare (`<= 35%`):** Rejects pitch-dark or flash-washed captures.
  * **Laplacian Variance (`>= 35.0`):** Measures edge sharpness (2nd derivative); blurry images have smooth transitions and low Laplacian variance, triggering a retake prompt.
* **Ben Graham Preprocessing ($\sigma=10.0$):** Subtracting a Gaussian-blurred copy (`4*I - 4*blur + 128`) removes uneven camera lighting/color tint and makes retinal blood vessels, hemorrhages, and exudates pop out uniformly across different cameras.
* **Zero-Backprop Grad-CAM:**
  * *What it means:* Normal Grad-CAM requires running a backward pass (gradients) to find which image regions mattered. Because our model ends in Global Average Pooling + a single Linear layer, multiplying the `[1, 960, 7, 7]` conv feature map directly by the predicted class's `960` linear weights (`head_weights.json`) is **mathematically identical to Grad-CAM**—with zero backpropagation, making it instant in a mobile browser.

### 4. Edge Deployment, PWA & Backend Terms
* **ONNX & Quantization (`FP32` vs `FP16` vs `INT8`):**
  * **ONNX:** Open Neural Network Exchange—a portable model format that runs in browsers via **ONNX Runtime Web (WASM)** without PyTorch.
  * **FP32 (`11.34 MB`):** Full 32-bit floating point.
  * **FP16 (`5.71 MB`):** Half-precision 16-bit floats—**50% smaller, faster (`18.61 ms` CPU), `0.9222` QWK** (our selected PWA model).
  * **Static QDQ INT8 (`3.29 MB`):** 8-bit integer quantization—dropped QWK to `0.8179` because MobileNetV3's depthwise convolutions lose precision when quantized to 8-bit.
* **PWA (Progressive Web App) + Workbox + IndexedDB (Dexie):**
  * A web app that installs on a phone home screen like a native app. **Workbox** (`sw.ts`) caches all 51 files (including the 5.71 MB model and `.wasm` runtime) so it works in **Airplane Mode**, and **IndexedDB** stores patient screenings locally until internet returns.
* **Groq RAG (`llama-3.3-70b-versatile`) + Fallback:**
  * **RAG (Retrieval-Augmented Generation):** Instead of letting an LLM hallucinate medical advice, we feed it the exact ICDR + KG Hospital severity protocol for that patient's grade so its explanation and referral window stay grounded. When offline, our deterministic template provides the exact same protocol instantly.
* **VAPID Web Push:** Standards-based browser push notifications (`pywebpush` + Service Worker) that alert clinic staff when a Referable DR case syncs—replacing paid Twilio SMS for now.
* **Capacitor:** A lightweight native wrapper that packages our exact React/Vite PWA into an installable **Android `.apk`** without rewriting the UI or AI code.
