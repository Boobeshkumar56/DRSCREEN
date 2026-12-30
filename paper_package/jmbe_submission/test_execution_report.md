# DRScreen Final Verification & Test Execution Report

All automated checks below were executed cleanly **after** the final production code, manuscript, figure, and script edits. Zero failures and zero skipped tests occurred across all executed suites.

---

## 1. Execution Summary Table

| # | Suite / Check | Exact Command Executed | Result | Observed Details |
|---|---|---|---|---|
| **1** | **Backend FastAPI Pytest** | `cd backend && .venv/bin/pytest -v` | **7 / 7 PASSED** (`3.89 s`, 1 httpx deprecation warning) | `test_health_endpoint`, `test_sync_idempotency_and_listing`, `test_generate_report_fallback_en_and_ta`, `test_pdf_download`, `test_synthetic_device_and_referral_push`, `test_notification_eligibility_distinguished_from_push_delivery`, `test_groq_grounded_prompt_respects_referable_override` |
| **2** | **ML Pytest** | `cd ml && .venv/bin/pytest -v` | **3 / 3 PASSED** (`28.31 s`, 1 sklearn FutureWarning) | `test_python_ts_preprocessing_parity_50_images`, `test_no_image_or_duplicate_group_crosses_splits`, `test_unified_referral_rule_and_threshold_fitting` |
| **3** | **PWA TypeScript Typecheck** | `cd pwa && npm run typecheck` (`tsc --noEmit`) | **PASSED** (`0` type errors) | Clean strict TypeScript pass across all PWA source and test modules |
| **4** | **PWA Vitest Unit Tests** | `cd pwa && npm test` (`vitest run`) | **16 / 16 PASSED** (`2` test files, `10.18 s`) | `src/services/pushClient.test.ts` (`3` passed: iOS guidance, permission reuse, unified `grade >= 2 OR referable=true` alerts); `src/ml/ml.test.ts` (`13` passed: preprocessing parity, calibration metadata, inclusive cutoff & union boundary tests, Grad-CAM) |
| **5** | **PWA Production Build** | `cd pwa && npm run build` (`copy-ort.mjs && tsc -b && vite build`) | **PASSED** | `1593` modules transformed cleanly, Service Worker compiled via `vite-plugin-pwa` (`26` ORT runtime assets copied cleanly) |
| **6** | **Online & Offline Browser E2E + Referral Sync Regression** | `node paper_package/jmbe_submission/scripts/run_pwa_browser_tests.mjs` | **ALL 3 SCENARIOS PASSED** (`tables/pwa_browser_e2e_report.json`) | Google Chrome `159.0.8154.112` + live uvicorn FastAPI test DB: `viewport_offline_360x800` PASS, `viewport_offline_412x915` PASS (`0` overflow, `0` console errors, offline SW reload), `offline_screening_language_sync_dedup_e2e` PASS (`IDRiD_028` offline capture + telemetry card + EN/TA offline persistence + online dedup sync `synced_rows=1`; plus live WASM `IDRiD_111` Grade 1 -> `Score 56.8%` `Precautionary Referable Flag`, `IDRiD_003` Grade 2 `Referable`, `IDRiD_138` Grade 0 `Non-Referable`; total `4` synced rows / `3` referable) |
| **7** | **Unified Referral Dataset Replay** | `ml/.venv/bin/python paper_package/jmbe_submission/scripts/replay_referral_contract.py` | **PASSED** (`0` post-fix discordances) | Confirmed `APTOS` `94/3,662` (`2.57%`) / `94/1,575` (`5.97%`) and `IDRiD` `116/2,580` (`4.50%`) / `116/1,571` (`7.38%`) legacy alert gaps + `118` vs `116` ledger explanation |
| **8** | **LaTeX & BibTeX Compilation** | `cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex x2 && pdflatex title_page.tex x2` | **PASSED** (`0` errors, `0` warnings) | `main.pdf`: **10 pages**, `4,437,549` bytes, `0` Undefined/Multiply/Overfull/LaTeX warnings, BibTeX clean, abstract `249` words; `title_page.pdf`: **1 page**, `133,820` bytes, `0` warnings; all pages visually inspected |

---

## 2. Independent Experimental Scripts Executed in Package Validation

- [`scripts/compute_aptos_stats.py`](scripts/compute_aptos_stats.py): Exit `0` (2,000 paired bootstraps, exact McNemar across `N = 3,662`).
- [`scripts/compute_idrid_clustered_stats.py`](scripts/compute_idrid_clustered_stats.py): Exit `0` (2,000 image-clustered bootstraps across `516` distinct IDs, separated Fold-0 & exploratory ensemble, 510-unique MD5 sensitivity audit).
- [`scripts/eval_deepdrid_quality_gate.py`](scripts/eval_deepdrid_quality_gate.py): Exit `0` (`N = 2,000` DeepDRiD across `500` disjoint patients, Python `INTER_AREA` + live Chrome `<canvas>`).
- [`scripts/eval_nonfundus_quality_gate.py`](scripts/eval_nonfundus_quality_gate.py): Exit `0` (`N = 61` deduplicated non-fundus controls).
- [`scripts/eval_idrid_cam_quant.py`](scripts/eval_idrid_cam_quant.py): Exit `0` (`N = 81` IDRiD Segmentation masks, fixed `IDRiD_81_EX.tif` BGRA handling, vs uniform & 500 random $7\times 7$ ReLU baselines).
- [`scripts/verify_idrid_fold0_repro.py`](scripts/verify_idrid_fold0_repro.py): Exit `0` (`516/516` independent ONNX FP16 reproduction match on IDRiD raw images).
- [`scripts/build_mobile_benchmark_pack.py`](scripts/build_mobile_benchmark_pack.py): Exit `0` (`13` diverse public retinal images packaged with exact Python FP16 references).
- [`scripts/plot_deepdrid_and_cam_jmbe.py`](scripts/plot_deepdrid_and_cam_jmbe.py): Exit `0` (`fig7_activation_maps_quant.png` & `fig_quality_gate_deepdrid.png`, visually inspected).

*(No automated test failed or was skipped in the final post-edit verification pass. Physical Android Chrome and iOS Safari hardware benchmarks remain unexecuted and marked `[PENDING PHYSICAL DEVICE BENCHMARK]`.)*
