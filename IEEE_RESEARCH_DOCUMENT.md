# DRScreen: Knowledge-Distilled, Explainable Offline-First Mobile AI for Diabetic Retinopathy Triage

**Document Type:** Complete IEEE Conference & $0-APC Hybrid Journal Manuscript Reference  
**Authors:** Boobesh Kumar S, Adithya S, Kishore S (Dept. of CSE, B.E. Final Year Project, 2026–2027)  
**Guide:** ManiKandan S, Dept. of CSE  
**Clinical Workflow Grounding:** KG Hospital (23 Feb 2026) & Lotus Eye Hospital and Institute (25 Feb 2026), Coimbatore, Tamil Nadu

---

## 1. Paper Title Options (Pick Based on Target Venue)
1. **IEEE Conference / J-BHI:** *"DRScreen: Knowledge-Distilled, Zero-Backprop Explainable Diabetic Retinopathy Triage in an Offline-First Mobile PWA"*
2. **Medical Imaging / Biomedical Journal:** *"Cross-Architecture Knowledge Distillation and Calibrated Edge Quantization for Accessible 5-Grade Diabetic Retinopathy Screening"*

---

## 2. Structured Abstract (Ready for IEEE Two-Column Template)

Diabetic Retinopathy (DR) is a leading cause of preventable blindness, yet routine screening at primary health centers (PHCs) in rural and resource-limited settings remains severely constrained by the cost of tabletop fundus cameras, shortage of ophthalmologists, and unreliable internet connectivity. Existing deep learning models such as ResNet152 achieve strong diagnostic performance but exceed 220 MB in checkpoint footprint and require cloud GPU servers, while conventional computer vision tools deployed in clinics often support only binary screening without severity grading or visual explanations. In this work, we present **DRScreen**, an offline-first Progressive Web Application (PWA) and optional clinical sync system for automated 5-grade DR triage (ICDR Grades 0–4). To bridge accuracy and edge deployability, we employ **Hybrid Knowledge Distillation**—transferring soft-label probability distributions and cosine-aligned intermediate representations from a fine-tuned `ResNet152` teacher (58.15M parameters, 222.75 MB) into a compact `MobileNetV3-Large` student (4.21M parameters). Post-training LBFGS temperature scaling ($T = 0.9894$) calibrates predictive confidence, and dual-output FP16 ONNX quantization compresses the deployable model to **5.71 MB** (~39× smaller than the teacher checkpoint) while preserving **0.9222 Quadratic Weighted Kappa (QWK)**, **95.64% Referable DR sensitivity ($\ge$ Grade 2)**, and **0.9849 AUROC** on APTOS 2019 Fold 0 validation (`18.61 ms` mean CPU latency). By exporting both classification logits and final spatial convolutional maps (`[1, 960, 7, 7]`), DRScreen renders exact **zero-backpropagation Grad-CAM** heatmaps directly inside the browser alongside a deterministic **pre-inference Image Quality Gate** (retinal FOV, illumination, glare, and Laplacian blur checks). When connectivity is restored, an optional FastAPI backend synchronizes screening records to generate grounded clinical triage reports (via Groq LLM RAG over ICDR and KG Hospital referral protocols), 1-page PDF summaries, and VAPID Web Push alerts.

**Index Terms:** Diabetic Retinopathy, Knowledge Distillation, Edge AI, ONNX Runtime Web, Explainable AI, Grad-CAM, Offline-First PWA, Clinical Triage.

---

## 3. Clinical Motivation & Literature Review Matrix

### 3.1 Field Workflow Findings (Coimbatore, Feb 2026)
* **KG Hospital (23 Feb 2026):** Confirmed that early-to-moderate DR is largely asymptomatic, smartphone-integrated fundus lens attachments (₹20,000–₹25,000) are significantly more affordable than tabletop fundus cameras (₹50,000–₹1,00,000), and clinicians require severity-stratified triage (routine vs. 4–6 week OCT/specialist referral vs. urgent laser/vitrectomy) rather than raw binary alerts.
* **Lotus Eye Hospital and Institute (25 Feb 2026):** Audited an existing retinal screening tool relying on conventional computer vision (binary DR present/absent only), confirming the clinical need for automated **5-grade severity classification** and structured immediate reporting.

### 3.2 Related Work & Research Gap Table

| Ref | Study | Method | Key Strength | Limitation Addressed by DRScreen |
| :--- | :--- | :--- | :--- | :--- |
| **[R1]** | Berbar (2022), *Health Info. Sci. Syst.* (`10.1007/s13755-022-00181-z`) | Encoded Local Binary Pattern (LBP) features for DR grading | Low compute footprint | Hand-crafted features; lacks deep lesion representations and visual explainability |
| **[R2]** | de Oliveira et al. (2023), *Acta Diabetologica* (`10.1007/s00592-023-02105-z`) | Clinical validation of smartphone-based retinal camera | Proves smartphone retinal capture feasibility | Capture-focused; no offline on-device AI severity grading |
| **[R3]** | Mahmood et al. (2023), *Heliyon* (`10.1016/j.heliyon.2023.e19625`) | Hybrid deep feature extraction for DR | Strong benchmark classification | Heavy architecture; unsuitable for offline browser/smartphone execution |
| **[R4]** | Thanikachalam et al. (2024), *BMC Medical Imaging* (`10.1186/s12880-024-01406-1`) | Optimized deep CNN for DR and DME | Multi-stage retinal pathology capture | High parameter/FLOP cost; no edge quantization or offline PWA |
| **[R5]** | Dejene et al. (2025), *Scientific Reports* | Knowledge distillation into lightweight MobileNet on APTOS | Transfers teacher accuracy to mobile CNN | Lacks zero-backprop browser Grad-CAM, quality gate, and clinical RAG triage pipeline |
| **[R6]** | Porwal et al. (2018), *Data* (`10.3390/data3030025`) | IDRiD Indian DR benchmark with pixel-level lesion masks | Gold-standard Indian cohort & lesion masks | Enables external zero-shot validation and Grad-CAM lesion faithfulness testing |

---

## 4. Methodology & Mathematical Formulation

### 4.1 Preprocessing & Pre-Inference Quality Gate (1:1 Python–Browser Parity)
To prevent domain drift between PyTorch training and browser inference, both pipelines execute identical deterministic steps (`ml/src/preprocessing.py` and `pwa/src/ml/qualityGate.ts`, `preprocess.ts`):
1. **Quality Gate (224×224 luminance $Y = 0.299R + 0.587G + 0.114B$):**
   * Retinal FOV Coverage: $\text{fraction}(Y > 12) \ge 0.30$
   * Exposure Window (within retina mask): $\bar{Y} \in [25, 230]$ and glare fraction $\text{fraction}(Y > 248) \le 0.35$
   * Sharpness (3×3 discrete Laplacian variance): $\text{Var}(\nabla^2 Y) \ge 35.0$
2. **Preprocessing:** Foreground bounding-box border crop ($Y > 7$), symmetric black square padding, resize to $224 \times 224$, **Ben Graham local contrast enhancement** ($\sigma_x = 10.0$):
   $$I_{\text{enh}} = \text{clip}\!\left(4 I - 4 G_{\sigma=10}(I) + 128,\; 0,\; 255\right)$$
   followed by ImageNet channel normalization ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).

### 4.2 Teacher–Student Hybrid Knowledge Distillation
* **Teacher:** ImageNet-pretrained `ResNet152` ($58.15\text{M}$ params, $d_T = 2048$ pooled channels) fine-tuned for 18 epochs on APTOS 2019 Fold 0 using `WeightedRandomSampler` and class-weighted **Focal Cross-Entropy** ($\gamma = 1.5$, label smoothing $= 0.05$).
* **Student:** ImageNet-pretrained `mobilenetv3_large_100` ($4.21\text{M}$ params, $d_S = 960$ pooled channels) with a linear projection head $P \in \mathbb{R}^{2048 \times 960}$ used *only* during training to align feature spaces.
* **Hybrid Distillation Objective:**
  $$\mathcal{L}_{\text{total}} = \alpha\,\mathcal{L}_{\text{FocalCE}}(y, z_S) + (1 - \alpha)\,T_{\text{kd}}^2\,\text{KL}\!\left(\sigma(z_T / T_{\text{kd}}) \,\|\, \sigma(z_S / T_{\text{kd}})\right) + \beta\left(1 - \cos\!\big(P f_S,\, f_T\big)\right)$$
  with $\alpha = 0.4$, $\beta = 0.2$, and $T_{\text{kd}} = 4.0$, trained for 22 epochs (`AdamW`, `lr = 4e-4`, cosine annealing).
* **Post-Training Calibration:** Optimal softmax temperature $T = 0.9894$ fitted on validation logits via LBFGS NLL minimization.

### 4.3 Dual-Output ONNX & Zero-Backprop Client-Side Grad-CAM
Because the student architecture ends in Global Average Pooling (GAP) followed directly by a single linear classifier $W \in \mathbb{R}^{5 \times 960}$, the Class Activation Map (CAM) for predicted grade $c$ over spatial feature map $A \in \mathbb{R}^{960 \times 7 \times 7}$ is mathematically equivalent to Grad-CAM without requiring backward gradients:
$$\text{CAM}_c(y, x) = \text{ReLU}\!\left(\sum_{k=0}^{959} W_{c,k}\,A_{k,y,x}\right), \quad y,x \in \{0,\dots,6\}$$
Exporting both `logits [1, 5]` and `conv_features [1, 960, 7, 7]` in `drscreen_student_fp16.onnx` (`5.71 MB`) plus `head_weights.json` (`105 KB`) enables instant offline JET heatmap rendering in the browser.

### 4.4 Sensitivity-First Clinical Triage & Hybrid RAG Sync
* **Referable DR Rule:** $\text{is\_referable} = (\hat{y} \ge 2) \lor \left(\sum_{c=2}^{4} p_c \ge 0.50\right)$.
* **Offline-to-Online Sync:** Screenings are persisted in IndexedDB (`Dexie.js`) with an immediate English/Tamil deterministic clinical protocol (`offlineReport.ts`). When online, FastAPI (`/api/v1/screenings/sync`) upgrades the report via **Groq LLM (`llama-3.3-70b-versatile`) RAG** grounded in ICDR + KG Hospital referral windows (Routine 12 mo / Mild 6–12 mo / Moderate 4–6 wk / Severe 1–2 wk / PDR 24–72 hr), generates a 1-page ReportLab PDF, and dispatches VAPID Web Push alerts.

---

## 5. Verified Experimental Results (APTOS 2019 Fold 0)

*Dataset:* **APTOS 2019 Blindness Detection** (`3,662` images, 5-fold stratified split; Fold 0 validation = `733` images: `361` Grade 0, `74` Grade 1, `200` Grade 2, `39` Grade 3, `59` Grade 4; `298` Referable DR cases).

### Table I — Teacher vs. Student Baseline vs. Knowledge-Distilled Student (`ml/results/ieee_ablation_table.csv`)

| Model | Params (M) | Ckpt Size (MB) | Fitted Temp ($T$) | QWK | Acc (%) | Macro-F1 | Ref-Sens ($\ge$ G2) | Ref-Spec | Ref-AUROC | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Teacher_ResNet152` | 58.15 | 222.75 | 1.1214 | 0.9029 | 80.90 | 0.6569 | **0.9597** | 0.9172 | 0.9810 | 0.0477 |
| `Student_Baseline` (`MobileNetV3-L`) | **4.21** | 16.27 | 1.3994 | 0.9208 | **84.72** | 0.6932 | **0.9597** | 0.9287 | 0.9818 | **0.0203** |
| **`Student_KD` (`MobileNetV3-L` + KD)** | **4.21** | 23.77 | 0.9894 | **0.9221** | 84.17 | **0.7123** | 0.9564 | **0.9310** | **0.9850** | 0.0344 |

*Key Observation:* Knowledge distillation improved Student **Macro-F1** (`0.6932 → 0.7123`, `+1.91%`), **Referable Specificity** (`92.87% → 93.10%`), and **Referable AUROC** (`0.9818 → 0.9850`), while outperforming the `13.8×` larger `ResNet152` teacher on QWK (`+0.0192`) and Macro-F1 (`+0.0554`).

### Table II — ONNX Precision & Deployment Benchmark (`ml/export_bundle/onnx_benchmark.csv`)

| ONNX Variant | Size (MB) | CPU Mean (ms) | CPU p95 (ms) | QWK | Acc (%) | Ref-Sens | Ref-AUROC | Top-1 Match vs FP32 | Max Logit Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `drscreen_student_fp32.onnx` | 11.34 | 19.84 | 28.41 | 0.9221 | 84.17 | 0.9564 | 0.9850 | 1.0000 | 0.0000 |
| **`drscreen_student_fp16.onnx` (Selected)** | **5.71** | **18.61** | **22.61** | **0.9222** | **84.17** | **0.9564** | **0.9849** | **0.9973** | **0.0252** |
| `drscreen_student_int8.onnx` (Static QDQ) | 3.29 | 34.72 | 45.49 | 0.8179 | 75.17 | 0.9564 | 0.9808 | 0.8104 | 4.7750 |

*Key Observation:* FP16 conversion (keeping `GlobalAveragePool`/`Gemm` tail in FP32) halved disk footprint (`11.34 → 5.71 MB`) and reduced p95 latency (`28.41 → 22.61 ms`) with **zero QWK loss** (`0.9222`). Conversely, Static QDQ INT8 degraded QWK (`0.8179`) due to quantization sensitivity in MobileNetV3 depthwise-separable convolutions, validating FP16 as the optimal edge deployment format.

### Table III — Confusion Matrix Breakdown (`Student_KD` on `APTOS_val_f0`, $N = 733$)
*Observed from `ml/results/cm_Student_KD_APTOS_val_f0.png`:*
* **G0 (`n=361`):** `353` G0, `7` G1, `1` G2, `0` G3, `0` G4
* **G1 (`n=74`):** `1` G0, `46` G1, `27` G2, `0` G3, `0` G4
* **G2 (`n=200`):** `0` G0, `13` G1, `162` G2, `21` G3, `4` G4
* **G3 (`n=39`):** `0` G0, `0` G1, `10` G2, `22` G3, `7` G4
* **G4 (`n=59`):** `0` G0, `1` G1, `16` G2, `8` G3, `34` G4
* **Clinical Safety Highlight:** **0 out of 298** Referable DR cases (Grades 2–4) were misclassified as `Grade 0 (No DR)`.

### Available Publication Figures (`ml/results/`)
* `roc_referable_APTOS_val_f0.png` — Referable DR ($\ge$ G2) ROC comparison (Teacher vs. Baseline vs. KD)
* `cm_Teacher_ResNet152_APTOS_val_f0.png`, `cm_Student_Baseline_APTOS_val_f0.png`, `cm_Student_KD_APTOS_val_f0.png`
* `gradcam_Student_KD.png`, `gradcam_Teacher_ResNet152.png`, `gradcam_Student_Baseline.png`

### System & Software Verification Results (Verified Dec 21, 2026)
* **PWA Unit Tests (`Vitest`):** `10 / 10` passed (`qualityGate`, `preprocess`, `onnxRunner math`, `gradcam`).
* **PWA Build (`Vite + Workbox injectManifest`):** `tsc --noEmit` 0 errors; `dist/sw.js` precaches `51` entries (`25,030.45 KiB`) for full airplane-mode execution.
* **Browser Runtime Smoke Check (`onnxruntime-web/wasm`, single-thread):** `drscreen_student_fp16.onnx` executed in `291.01 ms` (Node WASM) returning `logits [1, 5]` and `conv_features [1, 960, 7, 7]`.
* **Backend Integration Tests (`pytest`):** `5 / 5` passed (`/health`, idempotent `/api/v1/screenings/sync`, `/api/v1/reports/generate` EN/TA fallback, `/api/v1/reports/{id}/pdf`, `/api/v1/push/subscribe` & `/notify-referable`).

---

## 6. Checklist Before Final Submission (IEEE Conference vs. $0-APC Hybrid Journal)

| Item | Required for IEEE Conference | Required for $0-APC Hybrid Journal (e.g., J-BHI / TBME / BSPC) | Current Status |
| :--- | :---: | :---: | :--- |
| APTOS Fold 0 Ablation & ONNX Quantization Tables | Yes | Yes | **Done** |
| Zero-Backprop Grad-CAM & Working PWA/Backend | Yes | Yes | **Done** |
| **Zero-Shot IDRiD External Validation** (Colab Cell 7b + 11) | Strongly Recommended | **Mandatory** | Pending (~2 min Colab run) |
| **Real Android Chrome Latency & Quality Gate Stress Test** | Recommended | **Mandatory** | Pending (Phase 3) |
| **SUS Usability Study ($N = 10\text{–}15$)** | Optional | Recommended | Pending (Phase 3) |
| **5-Fold Cross-Validation Mean ± SD** | Optional | **Mandatory** | Pending (run folds 1–4 if targeting journal) |
