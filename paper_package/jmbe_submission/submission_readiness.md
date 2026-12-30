# JMBE Final Submission Readiness Report (Journal ID 40846)

- **Manuscript Deliverables:**
  - Blinded Double-Anonymous Manuscript: [`paper/main.pdf`](../../paper/main.pdf) (`10` pages, Springer `sn-vancouver` `iicol`, `249`-word structured abstract, `6` keywords, `0` LaTeX/BibTeX/overfull warnings, `31` verified references).
  - Separate Unblinded Title Page: [`paper/title_page.pdf`](../../paper/title_page.pdf) (`1` page, `0` warnings; contains author affiliation, CRediT roles, hospital observational note, and `[CONFIRM]` placeholders).
  - Supplementary Material: [`supplementary_material.md`](supplementary_material.md).
  - CLAIM 2024 Checklist (44 items): [`claim_2024_checklist.md`](claim_2024_checklist.md).
  - Manual Pre-Upload Checklist: [`MANUAL_ACTIONS_REQUIRED.md`](MANUAL_ACTIONS_REQUIRED.md).

> **Explicit Scope Statement:** This validation package establishes software correctness, cross-stack referral alignment, honest external error characterization, external heuristic quality-gate blind spots, and quantitative CAM localization bounds. It **does not claim** algorithmic superiority of distillation, standalone diagnostic accuracy, clinical readiness, or guaranteed journal acceptance.

---

## 1. Completed JMBE Pre-Submission Requirements

1. **Production Referral Unification & Notification Eligibility (Approved A1/A4):**
   - Implemented `predGrade >= 2 OR sum(p2..p4) >= referableThreshold` uniformly across `pwa/src/ml/onnxRunner.ts`, `ScreenCapture.tsx`, `pushClient.ts`, `backend/app/routers/screenings.py`, `push_service.py`, and `rag_service.py`.
   - Exposed `notification_eligible` and `push_delivery_enabled` separately from `/api/v1/screenings/sync`; verified duplicate-sync idempotency; generalized `"KG Hospital"` and UI `"RAG"` strings.
   - Reconciled legacy alert omissions (`APTOS: 94/3,662 = 2.57%` / `94/1,575 = 5.97%`; `IDRiD: 116/2,580 = 4.50%` / `116/1,571 = 7.38%`) and the `118` vs `116` ledger discrepancy (`0` discordances post-fix).
2. **Clustered External Statistical Analysis (516 Distinct IDRiD Clusters):**
   - Computed `n_boot=2,000, seed=42` image-clustered bootstrap 95% CIs across `516` IDRiD images (`2,580` pooled fold evaluations), separated deployed Fold-0 `Student_KD` single model (`N=516`, QWK `0.7320`, AUROC `0.9507`), isolated exploratory 5-fold ensemble (`QWK 0.7638`), audited MD5 duplicates (`510` unique), and preserved all non-significant & negative results.
3. **External Frozen Quality-Gate Validation (`DeepDRiD N=2,000` + Non-Fundus `N=61`):**
   - Evaluated frozen heuristic thresholds (Approved A2): DeepDRiD patient-clustered (`500` pts) Python `FAR=96.33%` (`Sens=3.67%`, `Spec=99.25%`), Chrome `<canvas>` `FAR=95.39%` (`Sens=4.61%`, `Spec=98.08%`); Non-fundus `FAR=75.4%` Py / `68.9%` Canvas; isolated Chrome `w=1,976`-px mipmap Laplacian drop (`r=0.8599`, `p=0.00246`, `0.613x` ratio) and Chrome `IDRiD_248` 1,280-px pre-resize flip.
4. **Quantitative CAM Evaluation (`IDRiD A. Segmentation`, `N=81`):**
   - Evaluated deployed FP16 ONNX + GAP weights vs random $7\times 7$ & uniform baselines (`Pointing-Game 16.05%` vs `1.60%`, `Energy 5.40%` vs `2.22%`, `Top-20% IoU 5.84%` vs `1.88%`, Optic Disc confounder `2.21%` energy / `4.94%` hits, MA `0.18%`).
5. **Physical Mobile Benchmarking Kit & Non-Invasive PWA Telemetry (Approved A3):**
   - Added opt-in per-stage timing capture & JSON run/history export to `pwa/src/` and packaged `mobile_benchmark_kit/` (`13` CC-BY retinal images + `benchmark_collector.html`) for Android Chrome & iOS Safari execution.
6. **Reproducibility Audit, Verification Suites & Final Archive:**
   - Reproduced `516/516` (`100%`) deployed Fold-0 FP16 ONNX IDRiD predictions; locked dependencies; compiled LaTeX cleanly; passed all backend (`7/7`), ML (`3/3`), TypeScript, Vitest (`16/16`), Vite build, Chrome E2E (`3/3` scenarios), and referral replay checks; assembled `DRScreen_JMBE_Final_Submission_Package.zip`.

---

## 2. Explicit `MISSING` & Pending Items (Zero Fabrication)

- **`MISSING` Historical Training Artifacts:** Original PyTorch `.pt`/`.pth` 5-fold checkpoints, Colab per-epoch training logs, APTOS `duplicate_report.csv`, standalone 5-fold Fold-0 `fp32.onnx` / `int8.onnx` binaries, raw APTOS Kaggle JPEG files, and multi-rater inter-grader annotation matrices.
- **`PENDING` Author Confirmations:** Legal names/ORCIDs/corresponding emails on `title_page.pdf`, IRB/permission decision for Coimbatore hospital observational visits (KG Hospital / Lotus Eye Hospital), exact funding & COI statements, public camera-ready repository/Zenodo release link.
- **`[PENDING PHYSICAL DEVICE BENCHMARK]`:** Real physical Android Chrome and iOS Safari hardware timings & mobile thermal/offline restart numbers (desktop Chromium emulation is never substituted).
