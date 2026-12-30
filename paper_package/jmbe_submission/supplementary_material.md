# DRScreen Supplementary Material (JMBE Submission, Journal ID 40846)

## Supplementary Note S1: Statistical & Bootstrap Methodology and Commands

All confidence intervals and two-sided $p$-values used **2,000 bootstrap replicates (`seed = 42`)** computed with scripts archived in [`scripts/`](scripts/):

1. **APTOS 2019 Internal 5-Fold Out-of-Fold ($N = 3,662$):**
   - Command: `ml/.venv/bin/python paper_package/jmbe_submission/scripts/compute_aptos_stats.py`
   - Unit of resampling: unique image rows ($N = 3,662$ across `outer_fold` 0--4 in `splits.csv`); exact McNemar tests and paired bootstrap $\Delta$ compare `Student_KD` vs `Student_Baseline`, `Teacher_ResNet152`, `Student_LogitOnly`, and `Student_FeatOnly`.
   - Outputs: [`tables/aptos_verified_stats.json`](tables/aptos_verified_stats.json), [`tables/aptos_paired_comparisons.csv`](tables/aptos_paired_comparisons.csv).

2. **IDRiD External Zero-Shot ($N = 516$ distinct images; $516 \times 5 = 2,580$ image-fold evaluations):**
   - Command: `ml/.venv/bin/python paper_package/jmbe_submission/scripts/compute_idrid_clustered_stats.py`
   - Positional key handling: Because `IDRiD_001`--`IDRiD_103` exist in both `a. Training Set` (413 rows) and `b. Testing Set` (103 rows), images are uniquely keyed positionally (`0..412` Train, `413..515` Test). No valid patient identifiers exist in public IDRiD metadata.
   - Cluster resampling: Each bootstrap replicate draws 516 image clusters with replacement and retains all 5 fold predictions per sampled image ($2,580$ rows per draw) so within-image correlation across folds is preserved. Deployed Fold-0 `Student_KD` ($N = 516$) and the exploratory 5-fold ensemble ($N = 516$) are analyzed separately.
   - MD5 duplicate sensitivity check: 6 exact byte-identical pairs exist across the 516 IDRiD files (`510` unique MD5s, including 3 discordant official grade pairs: `train:021 G1 == train:391 G2`, `train:028 G4 == train:327 G3`, `train:118 G0 == test:064 G3`). On `510` unique files ($2,550$ evals), `Student_KD` QWK = `0.7462` (vs `0.7444` full 516), AUROC = `0.9435` (vs `0.9427`), and unified sensitivity = `0.8906` (vs `0.8879`).
   - Outputs: [`tables/idrid_clustered_bootstrap_stats.json`](tables/idrid_clustered_bootstrap_stats.json), [`tables/idrid_clustered_bootstrap_stats.csv`](tables/idrid_clustered_bootstrap_stats.csv), [`tables/idrid_paired_comparisons_clustered.csv`](tables/idrid_paired_comparisons_clustered.csv).

3. **DeepDRiD Image Quality Gate ($N = 2,000$; 500 disjoint patients):**
   - Command: `ml/.venv/bin/python paper_package/jmbe_submission/scripts/eval_deepdrid_quality_gate.py`
   - Unit of resampling: **patient-clustered bootstrap** (`500` disjoint patients, 2,000 replicates, `seed = 42`), retaining all images belonging to each sampled patient. Browser `<canvas>` checks ran live via `/usr/bin/google-chrome` (`159.0.8154.112`) + [`scripts/canvas_quality_gate_bridge.mjs`](scripts/canvas_quality_gate_bridge.mjs).
   - Outputs: [`tables/deepdrid_quality_gate_summary.json`](tables/deepdrid_quality_gate_summary.json), [`tables/deepdrid_quality_gate_predictions.csv`](tables/deepdrid_quality_gate_predictions.csv).

4. **IDRiD Quantitative CAM Localization ($N = 81$ `A. Segmentation`):**
   - Command: `ml/.venv/bin/python paper_package/jmbe_submission/scripts/eval_idrid_cam_quant.py`
   - Fix applied: `IDRiD_81_EX.tif` (4-channel BGRA `[0,0,0,255]`) loaded using color channels `m[:, :, :3].max(axis=2) > 0`. Baselines computed using uniform spatial chance and 500 random $7\times 7$ ReLU maps (`seed = 42`).
   - Outputs: [`tables/idrid_cam_quant_summary.json`](tables/idrid_cam_quant_summary.json), [`tables/idrid_cam_segmentation_81.csv`](tables/idrid_cam_segmentation_81.csv).

5. **Post-Fix Referral Replay:**
   - Command: `ml/.venv/bin/python paper_package/jmbe_submission/scripts/replay_referral_contract.py`
   - Outputs: [`tables/referral_contract_before_after_replay.csv`](tables/referral_contract_before_after_replay.csv), [`tables/referral_contract_before_after_replay.json`](tables/referral_contract_before_after_replay.json).

---

## Supplementary Note S2: Controlled Distortion Sweeps on `IDRiD_028` (Software Verification Only)

> **Important:** Controlled synthetic distortions verify heuristic code thresholds and Python-vs-Canvas numerical divergence only; they **do not** establish clinical image-quality validation (which is reported in main Section 4.4 on DeepDRiD $N=2,000$ and non-fundus controls $N=61$). Full 49-row table archived in [`tables/quality_gate_controlled_sweeps.csv`](tables/quality_gate_controlled_sweeps.csv).

| Condition | Parameter | Python `INTER_AREA` LapVar | Python Pass | JS Bilinear LapVar | JS Pass | Discordant Reasons |
|---|---|---|---|---|---|---|
| Baseline `IDRiD_028` | `none` | 74.57 | True (`ok`) | 241.72 | True (`ok`) | --- |
| Blurred copy on disk | `blurred_file` | 14.15 | False (`motion_or_focus_blur`) | 16.40 | False (`motion_or_focus_blur`) | --- |
| Gaussian blur | `sigma=6.0` | 41.31 | True (`ok`) | 58.84 | True (`ok`) | --- |
| Gaussian blur | `sigma=8.0` | 30.02 | False (`motion_or_focus_blur`) | 38.41 | True (`ok`) | **Boundary divergence** |
| Gaussian blur | `sigma=10.0` | 22.05 | False (`motion_or_focus_blur`) | 25.75 | False (`motion_or_focus_blur`) | --- |
| Brightness gain | `gain=0.5` | 20.08 | False (`motion_or_focus_blur`) | 61.25 | True (`ok`) | **Boundary divergence** |
| Brightness gain | `gain=0.75` | 42.89 | True (`ok`) | 136.37 | True (`ok`) | --- |
| Glare spot | `frac=0.33` | 287.14 (`glare=0.3236`) | True (`ok`) | 823.46 (`glare=0.3297`) | True (`ok`) | --- |
| Glare spot | `frac=0.38` | 304.76 (`glare=0.3726`) | False (`overexposed_glare`) | 865.16 (`glare=0.3796`) | False (`overexposed_glare`) | --- |
| FOV vignette | `keep=0.45` | `cov=0.3146` | True (`ok`) | `cov=0.3107` | True (`ok`) | --- |
| FOV vignette | `keep=0.35` | `cov=0.2450` | False (`insufficient_retinal_fov`) | `cov=0.2422` | False (`insufficient_retinal_fov`) | --- |
| Synthetic non-fundus | Checkerboard / Noise / Text (3) | 15,318 / 2,725 / 6,156 | **True (FAR 3/3)** | 15,483 / 2,725 / 6,267 | **True (FAR 3/3)** | High-frequency non-retinal patterns pass |

---

## Supplementary Note S3: Complete Superseded Repository Files vs Current Verified Package

For full provenance transparency (pre-fix commit `ea877a6c808163752dab4ccb47c7ebfc3395ebec` before approved Step 4 referral/telemetry patches):
1. **Legacy single-fold (`APTOS_val_f0`) exports & docs (`sha256:08aa918b...`, $T=0.9894$, omitting `referable_threshold`):** `ml/export_bundle/drscreen_student_{fp16,fp32,int8}.onnx`, `ml/export_bundle/model_metadata.json`, `ml/results/ieee_ablation_table.{csv,md}`, `paper_package/results_report.md`, `paper_package/metrics/*`, and pre-audit root notes. **Strictly excluded from all manuscript claims.**
2. **Superseded 413-row pooled-ID IDRiD prediction sets:** `paper_package/fold0_release/idrid_results/` and `ablations_idrid_results/` (superseded by 516-row positionally keyed `/tmp/idrid_fixed/results_idrid_fixed/` and verified by independent Fold-0 FP16 ONNX reproduction matching 516/516 rows).
3. **Internal `"RAG"` identifiers vs grounded protocol implementation:** Backend endpoints (`/api/v1/reports/generate`) and schema fields (`rag_report`, `groq_rag`) retain API compatibility names for deterministic per-grade `SEVERITY_PROTOCOLS` lookup + optional Groq `llama-3.3-70b-versatile` rephrasing, while user-facing PWA labels now display `"Clinical Report"` / `"AI Clinical Report"`.
4. **Legacy hospital-specific strings:** Prior `"KG Hospital"` protocol references in `pwa/src/db/offlineReport.ts`, `backend/app/knowledge_base.py`, and `backend/app/rag_service.py` were generalized to `"clinical/ophthalmology referral protocol"`.

---

## Supplementary Note S4: Discordant Python-vs-PWA Cases (`9 / 31,210` Prior to Unification)

All 9 historical cases across `31,210` evaluations (`18,310` APTOS + `12,900` IDRiD) where Python union (`argmax >= 2 OR sum(p2..p4) >= t`) flagged referable whereas legacy `onnxRunner.ts` (`sum(p2..p4) >= t` alone when $t$ existed) returned `false` (archived in [`tables/discordant_py_vs_pwa_cases.json`](tables/discordant_py_vs_pwa_cases.json)):

| Dataset | Model | Fold | IDRiD / Image ID | True Grade | Pred Grade | `referable_score` | Threshold $t$ |
|---|---|---|---|---:|---:|---:|---:|
| APTOS | `Student_Baseline` | 0 | `16f1406acd87f865f95b29f6` | 2 | 2 | 0.441569 | 0.517134 |
| APTOS | `Student_FeatOnly` | 1 | `23c3d3ac442af30b1b7e897a` | 1 | 4 | 0.449585 | 0.488365 |
| IDRiD | `Student_Baseline` | 0 | `IDRiD_030` | 0 | 3 | 0.503558 | 0.517134 |
| IDRiD | `Student_FeatOnly` | 0 | `IDRiD_199` | 0 | 2 | 0.416966 | 0.470691 |
| IDRiD | `Student_FeatOnly` | 0 | `IDRiD_303` | 2 | 2 | 0.468313 | 0.470691 |
| IDRiD | `Student_FeatOnly` | 0 | `IDRiD_070` | 0 | 2 | 0.374861 | 0.470691 |
| IDRiD | `Student_FeatOnly` | 1 | `IDRiD_252` | 2 | 2 | 0.480564 | 0.488365 |
| **IDRiD** | **`Student_KD`** | **0** | **`IDRiD_248`** | **2** | **2** | **0.443806** | **0.493593** |
| **IDRiD** | **`Student_KD`** | **0** | **`IDRiD_386`** | **0** | **2** | **0.416125** | **0.493593** |

After implementing Eq. (3) in `pwa/src/ml/onnxRunner.ts`, `ScreenCapture.tsx`, `pushClient.ts`, `backend/app/routers/screenings.py`, `push_service.py`, and `rag_service.py`, discordances across Python, PWA, Push, and Reports fell to **0**.

---

## Supplementary Note S5: Artifact Inventory & Environment Locks

- Full SHA-256 checksums: [`tables/verified_file_hashes.csv`](tables/verified_file_hashes.csv), [`tables/dataset_manifests_and_hashes.json`](tables/dataset_manifests_and_hashes.json)
- Locked runtime dependency lists: [`env_lock/ml_venv_freeze.txt`](env_lock/ml_venv_freeze.txt) (30 packages), [`env_lock/backend_venv_freeze.txt`](env_lock/backend_venv_freeze.txt) (57 packages), `pwa/package.json`, `pwa/package-lock.json`
- Additional diagnostic plots: [`figures/fig_idrid_all_models_cm.png`](figures/fig_idrid_all_models_cm.png), [`figures/fig_idrid_error_calibration.png`](figures/fig_idrid_error_calibration.png), [`figures/fig_quality_gate_sweeps.png`](figures/fig_quality_gate_sweeps.png), [`figures/fig_cam_idrid028_verification.png`](figures/fig_cam_idrid028_verification.png)
