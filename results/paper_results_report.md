# DRScreen — Verified Experimental Results Report

**Branch:** `paper-experiments`  
**Seed:** `42` | **Input:** `224 × 224` (Ben Graham $\sigma = 10.0$, crop tolerance `7`) | **Optimizer:** `AdamW` (`weight_decay = 1e-4`), `CosineAnnealingLR` (`eta_min = 1e-6`), `FocalCrossEntropyLoss` ($\gamma = 1.5$, `label_smoothing = 0.05`), `WeightedRandomSampler` (`power = 0.5`).

---

## 1. Dataset & Duplicate-Aware 5-Fold Splits (APTOS 2019)

- **Total images:** `3,662` (`Grade 0: 1,805`, `Grade 1: 370`, `Grade 2: 999`, `Grade 3: 193`, `Grade 4: 295`)
- **Duplicate detection rule:** `MD5 match OR (phash_dist <= 4 AND SSIM >= 0.98)` computed on border-cropped, square-padded, `224 × 224` `INTER_AREA` plain grayscale images (non-Ben Graham).
  - **Confirmed duplicate pairs:** `148` (`134` exact MD5 + `14` cropped pHash+SSIM)
  - **Multi-image duplicate groups:** `131` (`139` redundant images, **max group size `4`**)
  - **Conflicting-label groups:** `37` (original labels preserved unchanged)
  - **Missed-duplicate check (`d <= 8`, `0.95 <= SSIM < 0.98`):** `0` non-MD5 pairs
- **Leakage verification:** `0` image leaks and `0` duplicate-group leaks across all 5 folds (`StratifiedGroupKFold`).

| Fold | `train` | `selection` | `calibration` | `test` | Total |
|---|---:|---:|---:|---:|---:|
| `fold0` | 2,343 | 293 | 293 | 733 | 3,662 |
| `fold1` | 2,343 | 294 | 293 | 732 | 3,662 |
| `fold2` | 2,343 | 293 | 293 | 733 | 3,662 |
| `fold3` | 2,344 | 293 | 293 | 732 | 3,662 |
| `fold4` | 2,344 | 293 | 293 | 732 | 3,662 |

- **Split protocol:** Best checkpoints selected strictly on `selection` (QWK). Temperature $T$ and referral threshold $t$ fitted strictly on `calibration` (highest $t$ achieving $\ge 0.95$ referable sensitivity under `argmax >= 2 OR (p2 + p3 + p4) >= t`). Outer `test` evaluated once.

---

## 2. APTOS 2019 — 5-Fold Cross-Validation Results (Mean ± SD)

### 2.1 Overall & Referral Metrics (Uncalibrated vs. Calibrated)

| Model | Params | Stage | Temp | Ref `t` | QWK | Acc | Macro-F1 | Ref-Sens (`t`) | Ref-Spec (`t`) | Ref-Sens (`0.5`) | Ref-Spec (`0.5`) | Ref-AUROC | ECE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Teacher_ResNet152** | 58.15M | uncal | 1.0000 | 0.5000 | 0.8820 ± 0.0142 | 0.8045 ± 0.0222 | 0.6476 ± 0.0303 | 0.8870 ± 0.0505 | 0.9494 ± 0.0051 | 0.8870 ± 0.0505 | 0.9494 ± 0.0051 | 0.9802 ± 0.0073 | 0.0530 ± 0.0125 |
| **Teacher_ResNet152** | 58.15M | cal | 1.0216 ± 0.1241 | 0.3069 ± 0.0949 | 0.8820 ± 0.0142 | 0.8045 ± 0.0222 | 0.6476 ± 0.0303 | 0.9415 ± 0.0148 | 0.9186 ± 0.0230 | 0.8863 ± 0.0500 | 0.9499 ± 0.0052 | 0.9802 ± 0.0073 | 0.0476 ± 0.0175 |
| **Student_Baseline** | 4.21M | uncal | 1.0000 | 0.5000 | 0.8941 ± 0.0226 | 0.8160 ± 0.0308 | 0.6674 ± 0.0521 | 0.9045 ± 0.0302 | 0.9494 ± 0.0118 | 0.9045 ± 0.0302 | 0.9494 ± 0.0118 | 0.9811 ± 0.0061 | 0.0619 ± 0.0253 |
| **Student_Baseline** | 4.21M | cal | 1.2758 ± 0.2176 | 0.3587 ± 0.1113 | 0.8941 ± 0.0226 | 0.8160 ± 0.0308 | 0.6674 ± 0.0521 | 0.9462 ± 0.0140 | 0.9264 ± 0.0249 | 0.9079 ± 0.0249 | 0.9471 ± 0.0111 | 0.9811 ± 0.0063 | **0.0416 ± 0.0044** |
| **Student_LogitOnly** | 4.21M | uncal | 1.0000 | 0.5000 | 0.8919 ± 0.0186 | 0.8154 ± 0.0289 | 0.6667 ± 0.0432 | 0.8863 ± 0.0630 | 0.9558 ± 0.0030 | 0.8863 ± 0.0630 | 0.9558 ± 0.0030 | **0.9849 ± 0.0080** | 0.0455 ± 0.0129 |
| **Student_LogitOnly** | 4.21M | cal | 0.9499 ± 0.1376 | 0.3048 ± 0.0755 | 0.8919 ± 0.0186 | 0.8154 ± 0.0289 | 0.6667 ± 0.0432 | 0.9522 ± 0.0131 | **0.9296 ± 0.0142** | 0.8850 ± 0.0623 | **0.9563 ± 0.0028** | **0.9849 ± 0.0081** | 0.0468 ± 0.0155 |
| **Student_FeatOnly** | 4.21M | uncal | 1.0000 | 0.5000 | 0.8887 ± 0.0114 | 0.8151 ± 0.0120 | 0.6606 ± 0.0343 | 0.9159 ± 0.0119 | 0.9374 ± 0.0210 | 0.9159 ± 0.0119 | 0.9374 ± 0.0210 | 0.9809 ± 0.0066 | 0.0495 ± 0.0077 |
| **Student_FeatOnly** | 4.21M | cal | 1.2154 ± 0.1599 | 0.3826 ± 0.0923 | 0.8887 ± 0.0114 | 0.8151 ± 0.0120 | 0.6606 ± 0.0343 | 0.9482 ± 0.0197 | 0.9177 ± 0.0241 | **0.9207 ± 0.0090** | 0.9365 ± 0.0205 | 0.9810 ± 0.0066 | **0.0311 ± 0.0065** |
| **Student_KD (Hybrid)** | 4.21M | uncal | 1.0000 | 0.5000 | **0.8964 ± 0.0180** | **0.8217 ± 0.0208** | **0.6764 ± 0.0362** | 0.9206 ± 0.0372 | 0.9411 ± 0.0134 | 0.9206 ± 0.0372 | 0.9411 ± 0.0134 | 0.9826 ± 0.0068 | 0.0516 ± 0.0157 |
| **Student_KD (Hybrid)** | 4.21M | cal | 0.9747 ± 0.1424 | 0.3885 ± 0.0866 | **0.8964 ± 0.0180** | **0.8217 ± 0.0208** | **0.6764 ± 0.0362** | **0.9523 ± 0.0083** | 0.9269 ± 0.0129 | 0.9206 ± 0.0372 | 0.9411 ± 0.0134 | 0.9826 ± 0.0068 | 0.0416 ± 0.0104 |

### 2.2 Per-Grade Recall (APTOS 5-Fold Mean ± SD)

| Model | Grade 0 (No DR) | Grade 1 (Mild) | Grade 2 (Moderate) | Grade 3 (Severe) | Grade 4 (PDR) |
|---|---:|---:|---:|---:|---:|
| **Teacher_ResNet152** | 0.9812 ± 0.0053 | 0.6730 ± 0.0293 | 0.6946 ± 0.0885 | 0.4142 ± 0.1690 | 0.5153 ± 0.0257 |
| **Student_Baseline** | 0.9750 ± 0.0178 | 0.6757 ± 0.0765 | 0.7267 ± 0.0749 | 0.3835 ± 0.1558 | **0.6034 ± 0.0948** |
| **Student_LogitOnly** | **0.9817 ± 0.0054** | **0.7162 ± 0.0496** | 0.7066 ± 0.1034 | 0.4416 ± 0.1840 | 0.5356 ± 0.0618 |
| **Student_FeatOnly** | 0.9773 ± 0.0108 | 0.6027 ± 0.1141 | **0.7568 ± 0.0717** | 0.4356 ± 0.1783 | 0.5356 ± 0.0918 |
| **Student_KD (Hybrid)** | 0.9795 ± 0.0086 | 0.6270 ± 0.0609 | 0.7537 ± 0.0604 | **0.4825 ± 0.0814** | 0.5526 ± 0.0715 |

### 2.3 Pooled Out-of-Fold 95% Group-Bootstrap CIs (`N = 3,662`, `n_boot = 2,000` by `dup_group_id`)

| Model | QWK [95% CI] | Acc [95% CI] | Macro-F1 [95% CI] | Ref-Sens (`t`) [95% CI] | Ref-Spec (`t`) [95% CI] | Ref-AUROC [95% CI] | ECE [95% CI] |
|---|---|---|---|---|---|---|---|
| **Teacher_ResNet152** | 0.8821 [0.8706, 0.8936] | 0.8045 [0.7914, 0.8179] | 0.6488 [0.6268, 0.6692] | 0.9415 [0.9293, 0.9536] | 0.9186 [0.9066, 0.9307] | 0.9798 [0.9760, 0.9833] | 0.0301 [0.0248, 0.0441] |
| **Student_Baseline** | 0.8943 [0.8836, 0.9049] | 0.8159 [0.8025, 0.8293] | 0.6694 [0.6477, 0.6900] | 0.9462 [0.9342, 0.9572] | 0.9264 [0.9151, 0.9375] | 0.9809 [0.9773, 0.9844] | 0.0158 [0.0141, 0.0313] |
| **Student_LogitOnly** | 0.8921 [0.8810, 0.9033] | 0.8154 [0.8022, 0.8287] | 0.6681 [0.6472, 0.6893] | 0.9523 [0.9413, 0.9625] | 0.9297 [0.9182, 0.9406] | 0.9844 [0.9813, 0.9875] | 0.0348 [0.0272, 0.0470] |
| **Student_FeatOnly** | 0.8888 [0.8771, 0.8996] | 0.8151 [0.8027, 0.8281] | 0.6643 [0.6426, 0.6852] | 0.9482 [0.9360, 0.9593] | 0.9177 [0.9050, 0.9298] | 0.9805 [0.9769, 0.9839] | 0.0149 [0.0132, 0.0301] |
| **Student_KD (Hybrid)** | 0.8965 [0.8859, 0.9068] | 0.8217 [0.8086, 0.8346] | 0.6760 [0.6546, 0.6966] | 0.9523 [0.9410, 0.9626] | 0.9269 [0.9150, 0.9388] | 0.9822 [0.9787, 0.9856] | 0.0276 [0.0219, 0.0406] |

### 2.4 Paired Significance Tests (`Student_KD` vs. `Student_Baseline` on Pooled `N = 3,662`)

- **Paired Group-Bootstrap $\Delta$QWK:** `+0.0023` (`95% CI: [-0.0070, 0.0111]`, two-sided $p = 0.624$)
- **Paired Group-Bootstrap $\Delta$Ref-AUROC:** `+0.0012` (`95% CI: [-0.0012, 0.0037]`, two-sided $p = 0.327$)
- **McNemar's Test (5-Class Accuracy):** `Baseline-only = 189`, `KD-only = 210`, $\chi^2 = 1.0025$, $p_{\text{exact}} = 0.3167$
- **McNemar's Test (Referral at `t`):** `Baseline-only = 77`, `KD-only = 87`, $\chi^2 = 0.4939$, $p_{\text{exact}} = 0.4823$
- **McNemar's Test (Referral at `0.5`):** `Baseline-only = 87`, `KD-only = 93`, $\chi^2 = 0.1389$, $p_{\text{exact}} = 0.7095$

---

## 3. IDRiD External Zero-Shot Evaluation (`N = 516`: 413 Train + 103 Test, Unique Paths Verified)

**Class distribution:** `Grade 0: 168`, `Grade 1: 25`, `Grade 2: 168`, `Grade 3: 93`, `Grade 4: 62`.  
Evaluated across all 5 fold models using APTOS-fitted $T$ and $t$ (no training, selection, or calibration on IDRiD).

| Model | Stage | QWK | Acc | Macro-F1 | Ref-Sens (`t`) | Ref-Spec (`t`) | Ref-Sens (`0.5`) | Ref-Spec (`0.5`) | Ref-AUROC | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Teacher_ResNet152** | uncal | 0.7326 ± 0.0353 | 0.4957 ± 0.0149 | 0.4326 ± 0.0108 | 0.8211 ± 0.0284 | **0.9171 ± 0.0306** | 0.8211 ± 0.0284 | 0.9171 ± 0.0306 | 0.9382 ± 0.0120 | 0.2062 ± 0.0311 |
| **Teacher_ResNet152** | cal | 0.7326 ± 0.0353 | 0.4957 ± 0.0149 | 0.4326 ± 0.0108 | 0.8749 ± 0.0360 | 0.8414 ± 0.0480 | 0.8229 ± 0.0298 | 0.9192 ± 0.0297 | 0.9382 ± 0.0119 | 0.2001 ± 0.0244 |
| **Student_Baseline** | uncal | 0.7054 ± 0.0141 | 0.4740 ± 0.0344 | 0.4148 ± 0.0210 | 0.8477 ± 0.0089 | 0.8539 ± 0.0558 | 0.8477 ± 0.0089 | 0.8539 ± 0.0558 | 0.9287 ± 0.0121 | 0.2639 ± 0.0466 |
| **Student_Baseline** | cal | 0.7054 ± 0.0141 | 0.4740 ± 0.0344 | 0.4148 ± 0.0210 | 0.8873 ± 0.0275 | 0.7793 ± 0.0679 | 0.8514 ± 0.0076 | 0.8518 ± 0.0536 | 0.9293 ± 0.0117 | 0.2096 ± 0.0294 |
| **Student_LogitOnly** | uncal | 0.7308 ± 0.0236 | 0.4984 ± 0.0126 | 0.4358 ± 0.0214 | 0.8303 ± 0.0243 | 0.9160 ± 0.0221 | 0.8303 ± 0.0243 | 0.9160 ± 0.0221 | 0.9372 ± 0.0072 | 0.2073 ± 0.0408 |
| **Student_LogitOnly** | cal | 0.7308 ± 0.0236 | 0.4984 ± 0.0126 | 0.4358 ± 0.0214 | 0.8867 ± 0.0091 | 0.8259 ± 0.0203 | 0.8309 ± 0.0248 | **0.9212 ± 0.0239** | 0.9371 ± 0.0073 | 0.2196 ± 0.0215 |
| **Student_FeatOnly** | uncal | 0.7130 ± 0.0229 | 0.5012 ± 0.0266 | 0.4288 ± 0.0225 | **0.8656 ± 0.0226** | 0.8394 ± 0.0667 | **0.8656 ± 0.0226** | 0.8394 ± 0.0667 | 0.9298 ± 0.0081 | 0.2240 ± 0.0585 |
| **Student_FeatOnly** | cal | 0.7130 ± 0.0229 | 0.5012 ± 0.0266 | 0.4288 ± 0.0225 | **0.8960 ± 0.0189** | 0.7668 ± 0.0761 | **0.8675 ± 0.0217** | 0.8383 ± 0.0684 | 0.9302 ± 0.0082 | **0.1792 ± 0.0251** |
| **Student_KD (Hybrid)** | uncal | **0.7441 ± 0.0097** | **0.5202 ± 0.0132** | **0.4658 ± 0.0092** | 0.8601 ± 0.0224 | 0.9016 ± 0.0267 | 0.8601 ± 0.0224 | 0.9016 ± 0.0267 | **0.9439 ± 0.0088** | **0.1846 ± 0.0381** |
| **Student_KD (Hybrid)** | cal | **0.7441 ± 0.0097** | **0.5202 ± 0.0132** | **0.4658 ± 0.0092** | 0.8879 ± 0.0171 | **0.8560 ± 0.0517** | 0.8588 ± 0.0235 | 0.9016 ± 0.0264 | **0.9438 ± 0.0088** | 0.1924 ± 0.0097 |

### 3.1 IDRiD 5-Fold Ensemble Analysis (Separate from Per-Fold Means, Probabilities Averaged per Image, `N = 516`)

| Model | QWK | Acc | Macro-F1 | Ref-AUROC | ECE |
|---|---:|---:|---:|---:|---:|
| **Teacher_ResNet152** | **0.7758** | 0.5426 | **0.4838** | 0.9475 | 0.1064 |
| **Student_Baseline** | 0.7421 | 0.5097 | 0.4403 | 0.9383 | 0.1245 |
| **Student_LogitOnly** | 0.7406 | 0.5233 | 0.4658 | 0.9437 | 0.1513 |
| **Student_FeatOnly** | 0.7449 | 0.5252 | 0.4509 | 0.9428 | **0.0950** |
| **Student_KD (Hybrid)** | 0.7638 | **0.5446** | 0.4834 | **0.9502** | 0.1249 |

- **Paired Image Bootstrap (`Student_KD` vs. `Student_Baseline`, `n_boot = 2,000`, `seed = 42`):**
  - **$\Delta$QWK:** `+0.0218` (`95% CI: [-0.0012, 0.0442]`, two-sided $p = 0.068$)
  - **$\Delta$Ref-AUROC:** `+0.0118` (`95% CI: [0.0054, 0.0190]`, two-sided $p < 0.0005$ / `0.0` in 2,000 resamples)

---

## 4. Deployment & Preprocessing Parity (Fold 0 `Student_KD`)

### 4.1 ONNX Export & CPU Latency Benchmark (`intra_op_num_threads = 4`, `APTOS_test_f0`)

| ONNX Variant | Size (MB) | CPU Mean (ms) | CPU p95 (ms) | QWK | Acc | Ref-Sens (`t`) | Ref-AUROC | Top-1 Match vs FP32 | Max Logit Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `drscreen_student_fp32.onnx` | 11.34 | 30.95 | 42.37 | 0.9109 | 0.8267 | 0.9530 | 0.9857 | 1.0000 | 0.0000 |
| `drscreen_student_fp16.onnx` | 5.71 | 68.11 | 79.62 | 0.9113 | 0.8281 | 0.9530 | 0.9857 | 0.9986 | 0.0297 |
| `drscreen_student_int8.onnx` | 3.29 | 44.69 | 60.69 | 0.8735 | 0.7926 | 0.9765 | 0.9799 | 0.8322 | 3.5206 |

### 4.2 Python vs. TypeScript Preprocessing Parity (50 Non-IDRiD APTOS Images)

| Metric (50 APTOS Images) | Node (Before Fix) | Node (After Fix) | Real Chromium FP16 (Playwright, Built PWA) |
|---|---:|---:|---:|
| Pixel max abs diff (0–255) | 255 | **4** | **4** |
| Pixel mean abs diff | 6.2777 | **0.0734** | **0.0734** |
| Pixel exact-match fraction | 0.7895 | **0.9816** | **0.9816** |
| Tensor max abs diff | 4.464286 | **0.070028** | **0.070028** |
| Tensor mean abs diff | 0.108673 | **0.001271** | **0.001271** |
| ONNX logit max abs diff | 1.127477 | **0.114354** (FP32) | **0.114258** (FP16) |
| Top-1 grade agreement | 98.00% (49/50) | 98.00% (49/50) | **98.00% (49/50)** |
| Referral-flag agreement | — | 98.00% (49/50) | **98.00% (49/50)** |

- **Single disagreeing image (`00e4ddff966a`):**
  - Python: `pred = 1` (Mild), `referral_flag = False`, `probs = [0.0113, 0.4987, 0.4777, 0.0046, 0.0076]`
  - TypeScript: `pred = 2` (Moderate), `referral_flag = True`, `probs = [0.0107, 0.4837, 0.4939, 0.0044, 0.0073]`
- **Android device checklist:** See `results/phone_test.md` (blank template ready for physical device measurements).
