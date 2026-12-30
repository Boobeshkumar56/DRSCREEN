# Fold 0 Student_KD deployment

The current FP16 model, head, benchmark and metadata are a matched set from Drive paper_experiments/export_bundle. See [hashes and verification](../../../paper_package/fold0_release/README.md). Keep them together when rebuilding. The FP16 runner requires calibrated metadata.

## Legacy Phase 1 reference

Place the exported Phase 1 artifacts from `ml/export_bundle/` here:

1. Best `.onnx` model from `onnx_benchmark.csv` (smallest file with `QWK >= 0.90` and `top1_match_vs_fp32 >= 0.98`; safe fallback: `drscreen_student_fp32.onnx`)
2. `head_weights.json` (`{"weights": float[5][960], "bias": float[5]}`)
3. `model_metadata.json` (`temperature`, preprocessing constants, class names, Quality Gate thresholds)

Keep `VITE_ONNX_MODEL_FILE` in `pwa/.env` aligned with the chosen `.onnx` filename.
Once placed, run `npm run build` so Vite + Workbox precache `/models/*` for offline use.
