# Image Quality-Gate Validation Report (`DeepDRiD` + Non-Fundus + Canvas Consistency)

**Frozen Quality-Gate Thresholds (`pwa/public/models/model_metadata.json` & `ml/src/preprocessing.py`):**
- `min_retina_coverage`: `0.30` (`Y > 12`)
- `min_brightness`: `25.0`, `max_brightness`: `230.0`
- `max_overexposed_frac`: `0.35` (`Y > 248`)
- `min_blur_var`: `35.0` ($3\times 3$ Laplacian variance on $224\times 224$)

> **Disposition:** Per author approval (A2), these thresholds remain frozen as-evaluated and were **not** tuned on external DeepDRiD data.

---

## 1. Expert-Labeled Clinical Quality Validation: DeepDRiD ($N = 2,000$, 500 Disjoint Patients)

**Dataset:** `DeepDRiD` Regular Fundus (`CC-BY-SA-4.0`, Liu et al., *Patterns* 2022, DOI: `10.1016/j.patter.2022.100512`):
- **Splits:** `regular-fundus-training` (`1,200`, 300 pts: `624 OQ=0`, `576 OQ=1`), `regular-fundus-validation` (`400`, 100 pts: `218 OQ=0`, `182 OQ=1`), `Online-Challenge1&2-Evaluation` (`400`, 100 pts: `220 OQ=0`, `180 OQ=1`). Total: **`1,062` ungradable (`OQ=0`) / `938` gradable (`OQ=1`)**.
- **Bootstrap:** `n_boot = 2,000`, `seed = 42`, **patient-clustered** across `500` disjoint patients.

| Implementation | Sens (Ungrad.) [95% CI] | Spec (Grad.) [95% CI] | FAR [95% CI] | FRR [95% CI] | Balanced Acc [95% CI] | Reject Reasons |
|---|---|---|---|---|---|---|
| **Python `cv2.INTER_AREA`** | **3.67%** `[2.33%, 5.14%]` (`39/1,062`) | **99.25%** `[98.62%, 99.79%]` (`931/938`) | **96.33%** `[94.86%, 97.67%]` | **0.75%** `[0.21%, 1.38%]` | 0.5146 `[0.5076, 0.5221]` | `fov=1, blur=46, under=2, glare=0` |
| **Chrome HTML5 `<canvas>` (`high`)** | **4.61%** `[2.97%, 6.53%]` (`49/1,062`) | **98.08%** `[96.67%, 99.24%]` (`920/938`) | **95.39%** `[93.47%, 97.03%]` | **1.92%** `[0.76%, 3.33%]` | 0.5135 `[0.5028, 0.5242]` | `fov=1, blur=67, under=2, glare=0` |

**Severely Ungradable Subgroups (`OQ = 0`):**
- Low Clarity ($\le 4$, $n=178$): Python reject `10.67%`, Canvas reject `13.48%`
- Severe Artifact ($\ge 6$, $n=469$): Python reject `6.82%`, Canvas reject `7.68%`
- Low Field ($\le 4$, $n=53$): Python reject `9.43%`, Canvas reject `7.55%`

---

## 2. Non-Fundus Control Rejection ($N = 61$ Deduplicated Scenes)

Full results archived in [`tables/nonfundus_quality_gate_results.csv`](tables/nonfundus_quality_gate_results.csv) & [`tables/nonfundus_quality_gate_summary.json`](tables/nonfundus_quality_gate_summary.json):
- **Python `INTER_AREA`:** Rejected `15 / 61` (`24.6%`); **False Acceptance Rate (FAR) = `46 / 61` (`75.4%`)**.
- **Chrome HTML5 `<canvas>` (`high`):** Rejected `19 / 61` (`31.1%`); **FAR = `42 / 61` (`68.9%`)**.
- **By Category:** UI screenshots rejected `4/4`, camera phantoms `4/5`, natural scenes `6/12` (both), objects/portraits `1/39` (Py) / `5/39` (Canvas), document phantom `0/1`.

---

## 3. Canvas vs Python Downsampling Consistency ($N = 2,000$)

- **Pass/Fail Agreement:** `97.75%` (`1,955 / 2,000`), Cohen's $\kappa = 0.5906$, McNemar exact $p = 0.00246$ (`33` Canvas-only blur rejects vs `12` Python-only rejects).
- **Metric Parity (`Chrome <canvas>` vs `INTER_AREA`):**
  - `mean_brightness`: $r = 0.99994$ (`mean abs diff = 1.27`)
  - `retina_coverage`: $r = 0.9984$ (`mean abs diff = 0.0013`)
  - `overexposed_frac`: $r = 0.99998$ (`mean abs diff = 0.000037`)
  - **`laplacian_var` diverges:** **$r = 0.8599$** (`mean abs diff = 54.53`, `max abs diff = 362.47`). Root cause isolated to Chromium Skia mipmap step-down on $w = 1,976\text{-px}$ images ($n = 660$, $1976/224 = 8.82\times$, median Canvas/Python ratio **`0.613x`**, `95.00%` agreement) vs non-1,976 widths ($n = 1,340$, median ratio `1.232x`, `99.07%` agreement).
- **Controlled Distortion Sweeps:** Preserved in [`supplementary_material.md`](supplementary_material.md) and [`tables/quality_gate_controlled_sweeps.csv`](tables/quality_gate_controlled_sweeps.csv) strictly as software threshold verification.
- **Visual Artifact:** [`figures/fig_quality_gate_deepdrid.png`](figures/fig_quality_gate_deepdrid.png).
