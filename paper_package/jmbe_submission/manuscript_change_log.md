# JMBE Manuscript Change Log (`paper/main.tex` + `paper/title_page.tex`)

This log tracks all revisions made between the pre-audit repository manuscript draft and the final JMBE pre-submission validation package (Springer Nature, *Journal of Medical and Biological Engineering*, Journal ID `40846`).

---

## 1. Double-Anonymous Peer Review & Formatting Compliance
- **Title Page Separation:** Moved author names (`Boobesh Kumar S`, `Adithya S`, `Kishore S`, `ManiKandan S`), KGiSL Institute of Technology affiliation, `[CONFIRM]` emails/ORCIDs, CRediT roles, funding, COI, and observational hospital notes into standalone [`paper/title_page.tex`](../../paper/title_page.tex) (`1` page, `0` warnings).
- **Anonymized Main Manuscript:** Replaced identifiable author, university, email (`TODO@*`), and GitHub URL blocks in [`paper/main.tex`](../../paper/main.tex) with double-anonymous placeholders; generalized UI/protocol `"KG Hospital"` and `"RAG"` strings.
- **Structured Abstract Length:** Condensed structured abstract (`Purpose / Methods / Results / Conclusions`) under the JMBE 250-word cap (`<= 240` words verified programmatically) with 6 keywords.
- **Binary / Decimal Unit Correction:** Audited `ml/evaluate_ieee.py` and `ml/export_onnx.py` (`size / 1024**2`) and corrected all mislabeled `MB` checkpoint/ONNX figures to `MiB` (giving both `5.71 MiB / 5.99 MB` for `drscreen_student_fp16.onnx`, `104.59 KiB / 107.10 KB` for `head_weights.json`, and exact `MiB` in Table 8 & Fig. 1).

## 2. External Statistical Analysis & Single-Model vs Ensemble Separation (Section 4.2, Tables 3–5)
- Replaced naive pooled IDRiD treating of `2,580` predictions with explicit **image-clustered bootstrap CIs (`516` distinct clusters, `n=2,000, seed=42`)** preserving 5-fold non-independence, plus an explicit 510-unique-MD5 sensitivity check (`QWK 0.7462 vs 0.7444`).
- Separated **deployed Fold-0 `Student_KD` single model (`N=516`)** cleanly into Table 3 & Table 4 (`QWK 0.7320 [0.6847, 0.7735]`, `AUROC 0.9507`, `Sens 0.8978`, `Spec 0.8912`, `PDR recall 0.2581`), alongside independent ONNX FP16 reproduction matching archived predictions in `516/516` (`100%`).
- Recomputed paired comparisons and explicitly retained **all non-significant findings**:
  - APTOS `Student_KD` vs `Student_Baseline`: `QWK p=0.588`, `AUROC p=0.339`, `Sens p=0.333`, `Spec p=0.946`, `ECE p=0.147`, McNemar `p=0.3167, 0.4823`.
  - IDRiD image-clustered `Student_KD` vs `Student_Baseline`: `Sens +0.0006 (p=0.967)` and `ECE -0.0180 (p=0.113)` non-significant; `Student_KD` vs `Teacher_ResNet152`: `QWK p=0.333`, `AUROC p=0.074`, `ECE p=0.454` non-significant.
  - IDRiD exploratory 5-fold ensemble kept strictly exploratory in Table 5 (`QWK +0.0218, p=0.068`).

## 3. Unified Referral Contract, Regression Replay & `118 vs 116` Resolution (Section 3.3, Section 4.3, Table 6)
- Added exact before-and-after referral replay table (`Table 6`) confirming legacy alert omissions: `APTOS: 94/3,662 = 2.57%` (`94/1,575 = 5.97%` of PWA referrals); `IDRiD: 116/2,580 = 4.50%` (`116/1,571 = 7.38%` of legacy PWA referrals) and resolved the `118` vs `116` master ledger mismatch (`116` Python-vs-Push + `2` legacy-PWA-dropped Grade-2 `IDRiD_248` & `IDRiD_386` = `118` PWA-vs-Push).
- Documented the approved unified contract implementation (`predGrade >= 2 OR sum(p2..p4) >= t`) across PWA, local notifications, FastAPI sync (`notification_eligible` vs `push_delivery_enabled`), VAPID push, and clinical report prompt grounding, reaching `0` discordances post-fix.

## 4. DeepDRiD Quality Gate, Non-Fundus Controls & Quantitative CAM (Sections 4.4–4.5, Tables 7–8, Figs. 6–7)
- Replaced earlier missing-dataset placeholder with full frozen quality-gate validation on **DeepDRiD ($N=2,000$, 500 patients)** (`FAR 96.33%` Py / `95.39%` Canvas; `Spec 99.25%` / `98.08%`), **non-fundus controls ($N=61$)** (`FAR 75.4%` / `68.9%`), Canvas-vs-Python Laplacian divergence ($r=0.8599, p=0.00246$, $w=1,976$-px mipmap $0.613\times$ drop), Chrome `1,280`-px pre-resize flip on `IDRiD_248`, and added **Figure 6** (`fig_quality_gate_deepdrid.png`).
- Moved controlled synthetic distortion sweeps into [`supplementary_material.md`](supplementary_material.md).
- Added quantitative zero-backprop CAM evaluation across **all 81 IDRiD `A. Segmentation` images** (`Pointing-Game 16.05%` vs `1.60%` random; `Lesion Energy 5.40%` vs `2.22%` uniform; `Top-20% IoU 5.84%` vs `1.88%`; Optic Disc confounder `2.21%` energy / `4.94%` hits; `MA 0.18%`), updated **Figure 7** (`fig7_activation_maps_quant.png`), and updated **Figure 1** (`fig1_pipeline.png`) to match `T=1.0336`, `t=0.4936`, `5.71 MiB`, and unified sync/push triggers.

## 5. Mobile Benchmarking Separation, Verified References & Declarations
- Explicitly separated verified desktop headless Chrome latency (`370.4 / 874.7 ms` JS preprocess, `103.9 / 160.1 ms` WASM FP16) from unmeasured physical smartphones (`[PENDING PHYSICAL DEVICE BENCHMARK]` via `mobile_benchmark_kit/`).
- Added verified BibTeX references (`liu2022deepdrid`, `tejani2024claim`, `kazeminezhad2025idrid`) checked against Crossref/DataCite DOIs with 0 undefined/BibTeX warnings.
- Updated Backmatter Declarations (clinical disclaimers, AI assistance disclosure, missing historical checkpoints/logs explicitly listed as `MISSING`).
