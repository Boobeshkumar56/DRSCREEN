# IDRiD External Zero-Shot Error, Undergrading & Calibration Analysis (JMBE Task 3)

- **Evaluation Dataset:** Full IDRiD external cohort (`N = 516` distinct images: `413` official Training Set + `103` official Testing Set; Grades `[168, 25, 168, 93, 62]`, zero overlap with APTOS 2019 training/calibration/thresholding).
- **Primary Sources:** `/tmp/idrid_fixed/results_idrid_fixed/predictions/*.csv`, `metrics_idrid_summary_fixed.csv`, `idrid_ensemble_metrics.csv`, `idrid_ensemble_analysis.json`, and computed outputs [`tables/external_error_analysis_summary.json`](tables/external_error_analysis_summary.json), [`tables/idrid_severe_pdr_undergrading.csv`](tables/idrid_severe_pdr_undergrading.csv), [`tables/idrid_single_vs_ensemble.csv`](tables/idrid_single_vs_ensemble.csv).
- **Command:** `ml/.venv/bin/python paper_package/jmbe_submission/scripts/audit_and_analyze.py` & `python3 paper_package/jmbe_submission/scripts/plot_idrid_analysis.py`

---

## 1. Per-Grade Five-Class Confusion Matrices

Visual comparison for all five architectures (both 5-fold single-model pooled $N=2,580$ and 5-fold probability-averaged ensemble $N=516$) is rendered in [`figures/fig_idrid_all_models_cm.png`](figures/fig_idrid_all_models_cm.png), with CSVs for every model saved in `tables/idrid_cm_*.csv`.

### Deployed Model Architecture: `Student_KD` (5-Fold Pooled, $N = 2,580$)
Source: [`tables/idrid_cm_Student_KD_5fold_pooled_2580.csv`](tables/idrid_cm_Student_KD_5fold_pooled_2580.csv)

| True \ Pred | G0 (No DR) | G1 (Mild) | G2 (Mod.) | G3 (Severe) | G4 (PDR) | Total | Row Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **G0** | 444 | 321 | 59 | 4 | 12 | 840 | 52.86% |
| **G1** | 32 | 85 | 8 | 0 | 0 | 125 | 68.00% |
| **G2** | 28 | 182 | 531 | 64 | 35 | 840 | 63.21% |
| **G3** | 0 | 18 | 210 | 168 | 69 | 465 | 36.13% |
| **G4** | 0 | 13 | 77 | 106 | 114 | 310 | 36.77% |

### Baseline Comparison: `Student_Baseline` (5-Fold Pooled, $N = 2,580$)
Source: [`tables/idrid_cm_Student_Baseline_5fold_pooled_2580.csv`](tables/idrid_cm_Student_Baseline_5fold_pooled_2580.csv)

| True \ Pred | G0 (No DR) | G1 (Mild) | G2 (Mod.) | G3 (Severe) | G4 (PDR) | Total | Row Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **G0** | 422 | 310 | 83 | 11 | 14 | 840 | 50.24% |
| **G1** | 38 | 62 | 24 | 1 | 0 | 125 | 49.60% |
| **G2** | 29 | 194 | 508 | 89 | 20 | 840 | 60.48% |
| **G3** | 1 | 20 | 250 | 101 | 93 | 465 | 21.72% |
| **G4** | 1 | 11 | 102 | 66 | 130 | 310 | 41.94% |

### Exploratory Five-Fold Ensembles ($N = 516$): `Student_KD` vs. `Student_Baseline`
Sources: [`tables/idrid_cm_Student_KD_ensemble_516.csv`](tables/idrid_cm_Student_KD_ensemble_516.csv) & [`tables/idrid_cm_Student_Baseline_ensemble_516.csv`](tables/idrid_cm_Student_Baseline_ensemble_516.csv)

- **`Student_KD` Ensemble (`[True x Pred]`):** G0 `[90, 66, 9, 1, 2]` (53.57%), G1 `[7, 17, 1, 0, 0]` (68.00%), G2 `[5, 34, 120, 7, 2]` (71.43%), G3 `[0, 4, 43, 31, 15]` (33.33%), G4 `[0, 2, 17, 20, 23]` (37.10%).
- **`Student_Baseline` Ensemble (`[True x Pred]`):** G0 `[91, 62, 12, 0, 3]` (54.17%), G1 `[7, 13, 5, 0, 0]` (52.00%), G2 `[6, 36, 115, 8, 3]` (68.45%), G3 `[0, 3, 55, 16, 19]` (17.20%), G4 `[0, 2, 19, 13, 28]` (45.16%).

---

## 2. Normal-to-Mild Grading Errors vs. Binary Referral False Positives

A critical domain-shift signature on IDRiD is systematic **Grade 0 $\to$ Grade 1 over-grading** (visualized across models in `fig_idrid_all_models_cm.png`):
- Across 5-fold pooled evaluations (`840` true G0 eye-folds), `Student_KD` called **`321` (`38.21%`)** Grade 0 eyes **Grade 1 (Mild NPDR)** (`Student_Baseline`: `310/840 = 36.90%`; `Teacher_ResNet152`: `281/840 = 33.45%`; `Student_LogitOnly`: `335/840 = 39.88%`).
- In the 5-fold ensemble ($N=516$), `Student_KD` called **`66/168` (`39.29%`)** Grade 0 eyes as Grade 1.
- Because binary referral targets $\ge\text{Grade 2}$, Grade 0 $\to$ Grade 1 shifts are **five-grade severity errors**, **not** binary referral false positives. Genuine `argmax >= 2` false positives on G0 eyes occurred in **`75/840` (`8.93%`)** pooled (`12/168 = 7.14%` ensemble) for `Student_KD`, while probability-threshold lowering (`sum >= t`) increased pooled `Student_KD` non-referable false positives from **`83` (`argmax >= 2`)** to **`139` (`Python_Union`) / `138` (`PWA_Threshold`)** out of `965` G0–G1 eye-folds (see [`referral_rule_comparison.csv`](referral_rule_comparison.csv)).

---

## 3. Severe (G3) & Proliferative DR (G4) Undergrading Analysis

Source: [`tables/idrid_severe_pdr_undergrading.csv`](tables/idrid_severe_pdr_undergrading.csv) and [`figures/fig_idrid_error_calibration.png`](figures/fig_idrid_error_calibration.png)a.

| Model | Scope ($N$) | G3 Undergraded Any ($\le$G2) | G3 $\to$ G2 | G3 Missed Ref ($\le$G1) | G4 Undergraded Any ($\le$G3) | G4 $\to$ G3 | G4 $\to$ G2 | G4 Missed Ref ($\le$G1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Teacher_ResNet152` | Pooled (2,580) | 238/465 (51.18%) | 208 | 30 | 177/310 (57.10%) | 94 | 69 | 14 |
| `Student_Baseline` | Pooled (2,580) | 271/465 (58.28%) | 250 | 21 | 180/310 (58.06%) | 66 | 102 | 12 |
| `Student_LogitOnly` | Pooled (2,580) | 251/465 (53.98%) | 231 | 20 | 220/310 (70.97%) | 119 | 89 | 12 |
| `Student_FeatOnly` | Pooled (2,580) | 232/465 (49.89%) | 216 | 16 | 216/310 (69.68%) | 115 | 90 | 11 |
| `Student_KD` | Pooled (2,580) | **228/465 (49.03%)** | 210 | 18 | 196/310 (63.23%) | 106 | 77 | 13 |
| `Student_KD` | Ensemble (516) | 47/93 (50.54%) | 43 | 4 | 39/62 (62.90%) | 20 | 17 | 2 |

**Clinical risk interpretation:** Most Severe NPDR (`G3`) and PDR (`G4`) errors compress toward **Grade 2 (Moderate NPDR)**—still capturing a referral in the binary screen, yet understating urgency (e.g., PDR missed completely to $\le\text{G1}$ in `13/310 = 4.19%` of pooled `Student_KD` `argmax` calls; still `4/310` false negatives even after APTOS threshold lowering). Notice also a clear baseline trade-off: `Student_Baseline` retains slightly higher pooled PDR recall (`41.94%` vs `36.77%`) whereas `Student_KD` improves Severe NPDR recall (`36.13%` vs `21.72%`).

---

## 4. False-Negative Referral Breakdown by True Grade (Pooled $N = 2,580$, 1,615 Referable Eye-Folds)

Source: [`tables/external_error_analysis_summary.json`](tables/external_error_analysis_summary.json)

| Model | Python Union FN (`G2` / `G3` / `G4`) | Total Python Union FN | Backend Push (`argmax >= 2`) FN (`G2` / `G3` / `G4`) | Total Push FN |
|---|---|---|---|---:|
| `Teacher_ResNet152` | `179` / `17` / `6` | 202 (Sens `87.49%`) | `263` / `30` / `14` | 307 (Sens `80.99%`) |
| `Student_Baseline` | `165` / `12` / `5` | 182 (Sens `88.73%`) | `223` / `21` / `12` | 256 (Sens `84.15%`) |
| `Student_LogitOnly` | `168` / `6` / `9` | 183 (Sens `88.67%`) | `248` / `20` / `12` | 280 (Sens `82.66%`) |
| `Student_FeatOnly` | `159` / `6` / `3` | 168 (Sens `89.60%`) | `198` / `16` / `11` | 225 (Sens `86.07%`) |
| `Student_KD` | `167` / `10` / `4` | 181 (Sens `88.79%`) | `210` / `18` / `13` | 241 (Sens `85.08%`) |

Under the deployed Fold-0–Fold-4 `Student_KD` threshold (`PWA_Threshold`: 182 FN; `Python_Union`: 181 FN), `92.3%` (`167/181`) of missed referrals are Moderate NPDR (`G2`), while `10` Severe (`G3`) and `4` PDR (`G4`) cases are missed outright.

---

## 5. Representative Correctly and Incorrectly Classified Examples (`Student_KD` Fold 0)

Source: `Student_KD_fold0_IDRiD_ZeroShot.csv` via [`tables/external_error_analysis_summary.json`](tables/external_error_analysis_summary.json) & [`tables/discordant_py_vs_pwa_cases.json`](tables/discordant_py_vs_pwa_cases.json).

| Category | IDRiD ID (RowIdx / Split) | True $\to$ Pred | Max Prob | Ref Score ($p_{2\text{--}4}$) | Python Ref | PWA Ref | Class Probabilities $[p_0, p_1, p_2, p_3, p_4]$ |
|---|---|---:|---:|---:|---:|---:|---|
| Correct G0 | `IDRiD_264` (`263`, Train) | 0 $\to$ 0 | 0.9868 | 0.0061 | 0 | 0 | `[0.9868, 0.0071, 0.0033, 0.0017, 0.0011]` |
| Correct G1 | `IDRiD_304` (`303`, Train) | 1 $\to$ 1 | 0.8373 | 0.1120 | 0 | 0 | `[0.0508, 0.8373, 0.1083, 0.0019, 0.0017]` |
| **Correct G2 (Image on disk)** | **`IDRiD_028` (`440`, Test)** | **2 $\to$ 2** | **0.9519** | **0.9704** | **1** | **1** | `[0.0004, 0.0292, 0.9519, 0.0150, 0.0036]` |
| Correct G3 | `IDRiD_035` (`34`, Train) | 3 $\to$ 3 | 0.8907 | 0.9988 | 1 | 1 | `[0.0004, 0.0008, 0.0983, 0.8907, 0.0098]` |
| Correct G4 | `IDRiD_007` (`6`, Train) | 4 $\to$ 4 | 0.9326 | 0.9857 | 1 | 1 | `[0.0028, 0.0114, 0.0423, 0.0108, 0.9326]` |
| FN Severe G3$\to$G1 | `IDRiD_064` (`476`, Test) | 3 $\to$ 1 | 0.8427 | 0.1488 | **0** | **0** | `[0.0085, 0.8427, 0.1451, 0.0016, 0.0021]` |
| FN Severe G3$\to$G1 | `IDRiD_108` (`107`, Train) | 3 $\to$ 1 | 0.5297 | 0.4619 | **0** | **0** | `[0.0084, 0.5297, 0.4474, 0.0094, 0.0050]` |
| Rescued PDR G4$\to$G1 | `IDRiD_111` (`110`, Train) | 4 $\to$ 1 | 0.3556 | 0.5822 | **1** | **1** | `[0.0622, 0.3556, 0.3424, 0.0659, 0.1740]` |
| Undergraded PDR G4$\to$G2 | `IDRiD_246` (`245`, Train) | 4 $\to$ 2 | 0.8103 | 0.9844 | 1 | 1 | `[0.0019, 0.0137, 0.8103, 0.1254, 0.0487]` |
| Overcalled G0$\to$G1 | `IDRiD_078` (`490`, Test) | 0 $\to$ 1 | 0.8672 | 0.0789 | 0 | 0 | `[0.0539, 0.8672, 0.0747, 0.0020, 0.0021]` |
| False Pos G0$\to$G2 | `IDRiD_094` (`506`, Test) | 0 $\to$ 2 | 0.8026 | 0.9000 | 1 | 1 | `[0.0071, 0.0928, 0.8026, 0.0763, 0.0211]` |
| **Discordant Py vs PWA** | **`IDRiD_248` (`247`, Train)** | **2 $\to$ 2** | 0.4263 | **0.4438** | **1** | **0** | `[0.2443, 0.3119, 0.4263, 0.0092, 0.0083]` |
| **Discordant Py vs PWA** | **`IDRiD_386` (`385`, Train)** | **0 $\to$ 2** | 0.3712 | **0.4161** | **1** | **0** | `[0.2857, 0.2982, 0.3712, 0.0273, 0.0176]` |

*(Only `IDRiD_028` raw fundus JPEG exists in the local workspace; other IDRiD examples reflect prediction CSV records rather than visual file inspection.)*

---

## 6. Confidence, Overconfidence, and Calibration

Source: [`tables/external_error_analysis_summary.json`](tables/external_error_analysis_summary.json) & [`figures/fig_idrid_error_calibration.png`](figures/fig_idrid_error_calibration.png)b–c.

- **Systematic Overconfidence on Single-Model External Shifts:** On pooled `Student_KD`, mean confidence reached `0.7104` overall (`0.7513` when correct vs `0.6660` when wrong). Among predictions with $\max p \ge 0.80$ (`863/2,580 = 33.4%`), **`278` (`32.21%`) were wrong** (for `Student_Baseline`: **`270/698 = 38.68%` wrong**; for `Student_LogitOnly`: **`333/885 = 37.63%` wrong**).
- **10-Bin Reliability Profile (`Student_KD` Pooled vs. Ensemble):**
  - Pooled single models in `[0.8, 0.9]` (`N=439`) averaged confidence `0.8488` while achieving only `0.5308` accuracy (`gap = +0.3181`), and in `[0.9, 1.0]` (`N=424`) averaged `0.9516` vs `0.8302` accuracy (`gap = +0.1214`), driving 15-bin scalar ECE to `0.1902` (`0.1924` fold mean).
  - Five-fold probability averaging sharply curbed high-confidence errors (`[0.8, 0.9]`: `N=53`, `0.8463` conf vs `0.7170` acc; `[0.9, 1.0]`: `N=54`, `0.9561` conf vs `0.8889` acc; total $\ge 0.80$ error rate cut from `32.21%` to **`19.63%`**, scalar 15-bin ECE reduced from `0.1902` to `0.1249`).

---

## 7. Single-Model vs. Five-Fold Ensemble Comparison

Full numerical comparison saved in [`tables/idrid_single_vs_ensemble.csv`](tables/idrid_single_vs_ensemble.csv). Key takeaway:
- Every model improved in QWK (`+0.0098` to `+0.0432`), accuracy (`+2.4` to `+4.7` pp), Macro-F1 (`+2.2` to `+5.1` pp), AUROC (`+0.0064` to `+0.0126`), ECE (`-0.067` to `-0.094`), and high-confidence error rate when averaged across 5 folds.
- However, the **deployed PWA runs a single model (Fold 0 `Student_KD`)**, not an ensemble, so ensemble gains remain exploratory and out-of-scope for single-model mobile inference claims without bundling multiple fold checkpoints (`~5.71 MB` per FP16 model).
