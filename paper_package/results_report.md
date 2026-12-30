# DRScreen · Saved validation results

**The distilled student had the highest recorded quadratic weighted kappa, macro-F1 and referral AUROC on APTOS validation fold 0.** The baseline student had higher accuracy, lower expected calibration error and higher referral sensitivity. The comparisons are descriptive. The available evidence is one validation fold, also used by the code for checkpoint selection and temperature fitting.

## Five-grade evaluation

Values come from [the saved ablation CSV](metrics/ieee_ablation_table.csv), rows 2–4. QWK denotes quadratic weighted kappa. ECE denotes expected calibration error, where lower values indicate a smaller average calibration gap. All metrics are proportions or unitless scores.

| Model | Temperature | QWK | Accuracy | Macro-F1 | Referral sensitivity | Specificity | AUROC | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-152 teacher | 1.1214 | 0.9029 | 0.8090 | 0.6569 | 0.9597 | 0.9172 | 0.9810 | 0.0477 |
| MobileNetV3 baseline | 1.3994 | 0.9208 | 0.8472 | 0.6932 | 0.9597 | 0.9287 | 0.9818 | 0.0203 |
| MobileNetV3 distilled | 0.9894 | 0.9221 | 0.8417 | 0.7123 | 0.9564 | 0.9310 | 0.9850 | 0.0344 |

The distilled student gained 0.0191 macro-F1 over the baseline and lost 0.0055 accuracy. Grade support was uneven. The three saved matrices each contain 733 images, including 361 grade 0 and 39 grade 3 images. Correct grade 3 assignments increased from 15 to 22, while correct grade 2 assignments fell from 173 to 162. These counts describe exact five-class predictions. A grade error need not change the referral decision.

The [matrix transcription](metrics/confusion_counts.csv) preserves the 25 cells for each model. Diagonal totals are 593, 621 and 617 respectively. Accuracy, unweighted mean of the five class F1 values and QWK recomputed from the matrices match the saved CSV to four decimal places. These checks establish aggregate consistency. The original fold roster and image-level outputs are **MISSING** (see [evidence inventory](missing.md)).

![Distilled student confusion matrix](figures/cm_Student_KD_APTOS_val_f0.png)

## Referral discrimination and calibration

The evaluator defines referable ground truth as grade 2–4. It sums those class probabilities and thresholds at 0.5 for sensitivity and specificity. The ROC traces the score over thresholds (`ml/src/metrics.py:38–80`, `ml/evaluate_ieee.py:75–97`). The deployed PWA adds an OR condition on the predicted grade. Its referral operating point has not been measured on this fold. Comparing the saved table directly with phone referral decisions would conflate two rules.

![Saved referral ROC](figures/roc_referable_APTOS_val_f0.png)

ECE uses 15 equal-width bins on maximum five-class confidence, weighted by bin frequency (`ml/src/metrics.py:18–35`). It does not measure calibration of the binary referral score. The chart uses the three saved ECE values. A binned reliability curve and independent calibration assessment are **MISSING** at `ml/results/calibration_bins_APTOS_val_f0.csv` and `ml/results/external_calibration.csv` (proposed paths).

![Expected calibration error comparison](figures/calibration_ece.png)

## Deployment precision

From [the ONNX benchmark](metrics/onnx_benchmark.csv). The exporter divides bytes by 1,048,576 although its column is named size_mb. CPU times are from the saved Python benchmark. They are not phone, camera, preprocessing or full-workflow latencies.

| Export | MiB | CPU mean / p95 ms | QWK | Accuracy | Ref. sensitivity | Ref. AUROC | Top-1 agreement with FP32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 11.34 | 19.84 / 28.41 | 0.9221 | 0.8417 | 0.9564 | 0.9850 | 1.0000 |
| FP16 | 5.71 | 18.61 / 22.61 | 0.9222 | 0.8417 | 0.9564 | 0.9849 | 0.9973 |
| INT8 | 3.29 | 34.72 / 45.49 | 0.8179 | 0.7517 | 0.9564 | 0.9808 | 0.8104 |

The deployed FP16 artifact retained the reported FP32 accuracy while reducing size. INT8 had the smallest file but lower accuracy and higher measured CPU latency. These values do not demonstrate equivalence or statistically significant differences. The [parity note](parity.md) specifies the comparison and the [significance note](significance.md) identifies missing evidence.

## Clinical and engineering boundaries

- Weight-based activation overlays are qualitative examples. No quantitative lesion localization or clinical explanation accuracy was established.
- Patient-level independence cannot be audited without linkage and split information. External validation and cross-fold variability remain unknown. The INT8 procedure also takes calibration samples from the validation loader.
- Automated checks verify software behavior. The [unchanged phone notes](phone_test.md) record tester-reported outcomes separately. No clinical claims follow from successful installation, offline operation, synchronization or notification delivery.
