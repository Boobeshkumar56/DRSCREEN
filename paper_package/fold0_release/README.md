# Fold 0 Student_KD release

The source is the supplied Drive folder under `paper_experiments`. The FP16 model, head, metadata and benchmark in `export_bundle/` matched their copies in `drscreen_results.zip` byte for byte. Archive SHA-256 is `a8dac989e73afd19dfbae8a97a3c4b6be47094c26d64fcef7fdc2865e1ea6406`. The Chromium report and CSV came separately from the Drive export folder.

| PWA asset under pwa/public/models | SHA-256 at import |
|---|---|
| drscreen_student_fp16.onnx | ca00c12c5b235f899a628bbcfaac432871da3d7ef95d10a7f5e04ecebb44fe0c |
| head_weights.json | 22e708350ef9386da0b49333f710c02407cdb853615f3a1c5b2ed912f51fa693 |
| model_metadata.json | 8c9fcb52792ad32e83932ba4b7217b2ad0e3c34f5d534022ff67e46f3cf7b3da |

## Calibration and results

The [fold 0 table](aptos_results/metrics_fold0.csv) calibrated Student_KD row agrees with the [export metadata](export_bundle/model_metadata.json). The saved split assigns 2,343 training, 293 selection, 293 calibration and 733 test images. No refitting or threshold search was performed. The PWA computes softmax(logits / 1.0336) and refers when p2 + p3 + p4 ≥ 0.493593. Grade-based push notifications remain a separate rule.

The [FP16 ONNX benchmark](export_bundle/onnx_benchmark.csv) reports QWK 0.9113, accuracy 0.8281 and top-1 agreement 0.9986 against FP32. The [five-fold table](aptos_results/metrics_summary.csv) reports mean calibrated Student_KD QWK 0.8964. The [pooled paired analysis](aptos_results/significance_tests.json) reports a QWK difference of 0.0023 versus baseline, 95% interval [−0.0070, 0.0111], two-sided p = 0.624. The separate ablation significance JSON is empty. Ablation significance results are **MISSING** at `ablations_aptos_results/significance_tests.json`.

See [source run notes](run_notes.md) and the four results directories for APTOS, IDRiD and ablations. IDRiD results are the archive version. Pooled figures and the fold 0 KD Grad-CAM panel are supplied evaluation figures. Prediction, split and parity tables use the first 24 hex characters of SHA-256 of UTF-8 `DRScreen research:` plus the image ID as a join key. Split paths, digests and other identifying columns were omitted. No raw dataset or phone records are included.

## Local verification

Production build `20261230T062423Z` used an isolated output directory. The live preview was left unchanged. Screenshots show Chromium mobile emulation with a fresh profile.

| Command or check | Observed |
|---|---|
| pwa / npm.cmd run typecheck | passed |
| pwa / npm.cmd test | 16 passed |
| pwa / npm.cmd run build -- --outDir node_modules/.cache/fold0-review-9272/build | passed, 11 precache entries |
| backend / python -m pytest -v -p no:cacheprovider --tb=short | 5 passed, Starlette httpx deprecation warning |
| Playwright mobile-e2e.spec.ts against isolated preview on 4197 | 3 passed, including offline reload |
| Chromium 161.0.8219.4 offline fetch of FP16 | SHA-256 matched the imported ONNX above |
| pwa / node scripts/replay-fold0.mjs | 733/733 grades and 733/733 referral flags matched saved test logits |

The replay exercises the PWA softmax and decision functions. It bypasses image preprocessing and ONNX inference. The [supplied Chromium report](export_bundle/playwright_fp16_parity_report.md) records 49/50 grade and 49/50 referral agreement. The separate preprocessing report is a different comparison.

**MISSING** — original 50 APTOS images expected at `.local-validation/fold0/images/<image_id>.png`, historical loaded-model digest expected in `paper_experiments/export_bundle/playwright_fp16_parity_report.md`, and new image parity output expected at `export_bundle/playwright_fp16_parity_rerun.csv`. Both available model hashes are excluded as proof of the earlier run. No physical-device result was added.
