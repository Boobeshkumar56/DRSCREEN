# Run notes and provenance

## Which record to use

`PROJECT_ACTIVITY_LOG.md:85–102` describes an earlier run. Use the later Run 2 record (`PROJECT_ACTIVITY_LOG.md:129–149`) and the saved CSVs for this report. The later log identifies the selected FP16 artifact and its temperature. These are historical results. During packaging no Phase 1 training, tuning, export, quantization, calibration fitting or prediction was run.

## What the code establishes

1. `ml/scripts/prepare_datasets.py:43–71` calls the stratified five-fold builder (`ml/src/dataset.py:27–49`). The default seed is 42. Only `APTOS_val_f0` appears in the supplied ablation CSV. Fold 0 has 733 observations from the plotted counts. The script stratifies on diagnosis. It does not establish patient grouping.
2. Defaults in `ml/src/config.py:21–50` include batch size 32, ResNet-152 teacher, MobileNetV3-Large student, 18 and 22 epochs respectively, learning rates 0.0002 and 0.0004, weight decay 0.0001 and label smoothing 0.05. These are **defaults**, not verified executed settings. The original command transcript, best epochs and environment freeze are **MISSING** at paths in [missing.md](missing.md).
3. `ml/train_distill.py:47–107` distinguishes baseline training from a frozen teacher and projected feature alignment. `ml/src/losses.py:63–74` combines hard loss, temperature-scaled KL and a cosine feature term. Defaults are α=0.4, β=0.2 and training T=4.0. The post-training temperature is a separate quantity.
4. `ml/src/trainer_utils.py:166–222` selects by validation QWK, reloads the selected checkpoint and fits temperature on validation logits. `ml/evaluate_ieee.py:39–54,229–259` evaluates the requested fold with the stored temperature. The same data can influence model selection, calibration and reported validation performance. There is no basis here for describing a held-out test cohort.
5. `ml/export_onnx.py:94–119` uses opset 17 and two outputs, preserves I/O types in FP16 conversion and excludes selected tail operators. The static quantization reader takes up to four validation batches (`ml/export_onnx.py:120–149`). CPU benchmarking uses four intra-op threads, five warm-ups and 30 timed calls on a random batch-one tensor. Validation metrics use separate images (`ml/export_onnx.py:23–70`). Only saved numbers are reproduced.
6. Byte comparisons during packaging matched the FP16 model, head weights, metadata and ONNX benchmark between `ml/export_bundle/` and `pwa/public/models/`. The isolated PWA build output had 38 files totaling 115,574,165 bytes by recursive file-size sum. The worker cache was measured separately (`tests.md`). The build was written to an ignored directory, leaving the existing preview on 4174 and its public origin intact.

## Derived checks and files

- `metrics/ieee_ablation_table.csv` and its Markdown companion were copied from `ml/results/`. `metrics/onnx_benchmark.csv` came from `ml/export_bundle/`. The untouched physical notes came from repository-root `phone_test.md`.
- `metrics/confusion_counts.csv` was transcribed from the annotated saved figures. Rows are actual grades and columns predicted grades. Support is the row sum. Recall is diagonal divided by support. For each matrix the check used accuracy = trace / N, class F1 = 2 × diagonal / (row total + column total) and QWK = 1 − observed squared-distance sum / expected squared-distance sum under the product of the two marginals.
- The isolated PWA verification build was `20261230T054348Z`. The previous live demo build recorded in the device notes is `20261230T052743Z`. The screenshots show the isolated build.
- [Figures](figures.md) document how the aggregate plots were packaged. No paired observations were generated from marginal counts.
