# DRScreen Manuscript Submission & Verification Checklist

**Target Venue:** *Journal of Medical and Biological Engineering* (Springer Nature, Journal ID `40846`, `sn-jnl` template with `sn-vancouver`, `Numbered`, `iicol`)
**Repository Provenance:** Branch `paper-experiments`, commit `ea877a6` (`ea877a6c808163752dab4ccb47c7ebfc3395ebec`)
**Deliverables:**
- Manuscript source: `paper/main.tex`
- Bibliography: `paper/refs.bib` (29 online-verified references; retrieval reference removed)
- Figures: `paper/figures/fig1_pipeline.png` through `paper/figures/fig7_activation_maps.png`
- Compiled PDF: `paper/main.pdf` (8 pages, A4 two-column; pdfTeX `1.40.29` + BibTeX `0.99e`; `0` errors, `0` BibTeX warnings, `0` overfull hboxes; all 8 rendered pages inspected at high resolution)

---

## 1. Pre-Submission TODOs (Action Required Before Submission)

- [ ] **Author Emails & Corresponding Author:** Replace `TODO@author1`, `TODO@author2`, `TODO@author3`, and `TODO@mentor` in `paper/main.tex` and remove the editorial TODO note on page 1 once corresponding author designation is confirmed (`Boobesh Kumar S`, `Kishore S`, `Adithya S`, `ManiKandan S`).
- [ ] **Competing Interests:** Replace `TODO: Authors to confirm competing interests prior to submission.` in `Declarations` with final author conflict-of-interest statement.
- [ ] **Public Repository Release Verification:** Confirm public accessibility of `https://github.com/Boobeshkumar56/DRSCREEN` aligned with `paper-experiments` commit `ea877a6`.
- [ ] **Complete Physical Android Device Benchmarks (`results/phone_test.md`):** Sections for Samsung/Redmi cold-start load, warm inference latency, memory, offline sync, push latency, and 10-image phone-vs-Python parity remain blank in `results/phone_test.md`.
- [ ] **Retest Physical iPhone 13 on Current Build:** Functional iPhone 13 tests were reported on an earlier build and earlier model prior to fold-0 deployment.
- [ ] **Rerun 50-Image Chromium Browser Parity on Fold-0 Build (`ea877a6`):** Recorded `49/50` top-1/referral agreement (`max logit diff 0.114258` in `playwright_fp16_parity_report.md`) was measured on an earlier build.

---

## 2. Verification & Content Guardrails Summary

- [x] **Corrected 516-Image IDRiD Results Integrated (`results_idrid_fixed-20261230T071715Z-1-001.zip`):** Verified `516` distinct evaluations (`0` colliding logits across `IDRiD_001`--`IDRiD_103`), fold-by-fold CSV (`metrics_idrid_5fold_fixed.csv`), 5-fold summary (`metrics_idrid_summary_fixed.csv`), ensemble metrics & bootstrap (`idrid_ensemble_metrics.csv`, `idrid_ensemble_analysis.json`), per-grade recalls (`Recall_G0`..`Recall_G4`) verified directly from `predictions/*_IDRiD_ZeroShot.csv`, and all 4 confusion matrix PNGs (`Fig. 5`).
- [x] **Figures Updated (`fig1`--`fig7`):** Simplified `Fig. 1` (`fig1_pipeline.png`) with large text; kept zero-hospital-copy `Fig. 2` (`fig2_app_screenshots.png`); split old Fig. 3 into `Fig. 3` (`fig3_aptos_cm.png`, tight-cropped 3+2 matrices) and separate `Fig. 4` (`fig4_aptos_roc.png`); added `Fig. 5` (`fig5_idrid_cm.png`, all 4 IDRiD confusion matrices); updated `Fig. 6` (`fig6_idrid_roc_cal.png`) with both plot titles and caption explicitly labeling **five-fold ensemble** ROC (`0.9383` vs `0.9502`) and **ensemble** calibration (`ECE 0.1245` vs `0.1249`); kept `Fig. 7` (`fig7_activation_maps.png`).
- [x] **Technical & Editorial Fixes Applied:** Added 3 explicitly marked hypotheses for why `Teacher_ResNet152` underperformed students on APTOS; corrected Discussion to distinguish Grade 0 $\to$ Grade 1 shifts (`38.2%` pooled / `39.3%` ensemble for `Student_KD`) as five-grade grading errors rather than binary referral false positives; removed retrieval/`[30]` claims (fixed grade-specific protocol context only); shortened parity debugging history; cited branch `paper-experiments` commit `ea877a6` and listed disagreeing repository files; removed all mentions of `CHECKLIST.md`, `local checkout`, `missing` artifacts, earlier cache bugs, `"As mentioned"`, hospital names, and `0.6288`.
- [x] **Strict Compliance:** Exact 8-page two-column PDF (`182`-word structured abstract <= 250 words), 29 verified DOIs/URLs, zero edits to `ml/`, `pwa/`, or `backend/`, zero training runs, no git push.

---

## 3. Numbers & Figures Source Traceability

| Paper Location | Content | Authoritative Source(s) |
|---|---|---|
| Abstract, Table 1, Sec. 3.1 | Datasets (`3,662` APTOS; `516` IDRiD), 148 dup pairs (`134` MD5, `14` pHash+SSIM), `131` groups, `37` label-conflict groups | `results/paper_results_report.md`, `results/run_notes.md`, `paper_package.zip -> facts.md` |
| Sec. 3.2--3.4, Eq. (1)--(2) | Model architectures, params (`58.15M`/`4.21M`), hyperparameters (`T_kd=4.0, alpha=0.4, beta=0.2`), ONNX opset 17 / `model_metadata.json` | `ml/src/{config,losses,models,augmentations,trainer_utils,metrics}.py`, `ml/export_onnx.py`, `paper_package/fold0_release/model_metadata.json`, `pwa/scripts/replay-fold0.mjs` |
| Sec. 4, Fig. 2, Table 6 | 11 precached PWA assets (`21,418,207 B`), quality gate, Node/Chromium parity, Vitest `16`, pytest `5`, Playwright `3`, ONNX CPU benchmark (`APTOS_test_f0`, 4 threads), grade-specific protocol context | `pwa/src/ml/{qualityGate,preprocess,onnxRunner}.ts`, `backend/app/{knowledge_base,rag_service}.py`, `paper_package/fold0_release/{export_bundle/onnx_benchmark.csv,preprocessing_match_report.md,playwright_fp16_parity_report.md}`, `results/phone_test.md` |
| Tables 2--3, Figs. 3--4, Sec. 5.1 | APTOS 5-fold mean $\pm$ SD, pooled $N=3,662$ bootstrap CIs, per-grade recalls, paired bootstrap & McNemar tests, CMs, ROC | `paper_package/fold0_release/aptos_results/{metrics_summary.csv,pooled_bootstrap_cis.csv,significance_tests.json,cm_*.png,roc_*.png}`, `ablations_aptos_results/{metrics_summary.csv,pooled_bootstrap_cis.csv,cm_*.png}` |
| Tables 3--5, Figs. 5--6, Sec. 5.2 | IDRiD (`N=516`) 5-fold mean $\pm$ SD, fold range (`0.7320`--`0.7558`), computed per-grade recalls (5-fold & ensemble), 4 IDRiD CMs, ensemble metrics (`ECE 0.1245/0.1249`, `AUROC 0.9383/0.9502`), paired bootstrap | `results_idrid_fixed-20261230T071715Z-1-001.zip -> results_idrid_fixed/{metrics_idrid_5fold_fixed.csv,metrics_idrid_summary_fixed.csv,idrid_ensemble_metrics.csv,idrid_ensemble_analysis.json,predictions/*.csv,cm_*.png}` |
| Fig. 1 & Fig. 7 | Simplified pipeline (`fig1_pipeline.png`) & fold-0 `Student_KD` CAMs (`fig7_activation_maps.png`) | Rendered from `ml/`/`pwa/`/`backend/` architecture; `paper_package/fold0_release/aptos_results/gradcam_Student_KD_f0.png` |
