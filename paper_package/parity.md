# Parity evidence

**Available** — `ml/export_bundle/onnx_benchmark.csv:2–4` compares ONNX precision variants against ONNX FP32 on the validation loader. In `ml/export_onnx.py:184–199` top-1 match is mean argmax agreement and maximum logit difference is the largest absolute element difference.

| Variant | Top-1 match vs FP32 | Maximum absolute logit difference |
| --- | ---: | ---: |
| FP32 self-reference | 1.0000 | 0.0000 |
| FP16 | 0.9973 | 0.0252 |
| INT8 | 0.8104 | 4.7750 |

The FP32 self-reference supplies no independent PyTorch comparison. Equal rounded accuracy does not require identical predictions. Matching exported files on disk establishes asset identity only.

**MISSING** — aligned PyTorch versus ONNX outputs at proposed `ml/results/pytorch_onnx_parity.csv`, phone reference predictions at `ml/results/expected_results.csv`, browser comparison at `ml/results/browser_parity.csv` and downscaling comparison at `ml/results/downscale_1280_parity.csv`. `phone_test.md` specifies the reference filename only. These proposed locations do not imply the files were ever created.

Sources of possible disagreement include Canvas versus OpenCV resampling, image decoding, JPEG recompression, the 1280-pixel limit, scan resolution, crop boundaries, blur kernels and referral policy. The PWA flags either an argmax grade ≥2 or a summed score ≥0.5. The evaluation metrics use the score alone. See [PWA facts](pwa_facts.md). Browser model readiness and synthetic tensor tests cannot establish image-level parity.
