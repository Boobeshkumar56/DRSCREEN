# Evidence inventory · MISSING

These paths were unavailable in the local checkout. **Defined** means the repository gives a path, pattern, or CLI example. **Proposed** means a suggested evidence location where the repository gives no exact filename. These entries do not imply files were produced or deleted. Do not commit raw images, credentials, identifiable linkage or per-patient outputs.

| Status | Expected path relative to repository | Consequence |
| --- | --- | --- |
| MISSING | `ml/data/raw/aptos/train.csv` and `ml/data/raw/aptos/train_images/` (defined, `ml/README.md:30–33`) | Original images and labels unavailable for independent checks. |
| MISSING | `ml/data/processed/aptos_5fold.csv`, `ml/data/processed/aptos_5fold_cached.csv` and `ml/data/processed/cache_aptos/` (defined, `ml/scripts/prepare_datasets.py:57–71`) | Cannot audit split membership, overlap or exact inputs. |
| MISSING | `ml/results/predictions_APTOS_val_f0.csv` and `ml/results/logits_APTOS_val_f0.npz` (proposed) | No aligned per-image labels, scores or logits. Raw ROC points and fresh curves cannot be recovered from aggregate AUROC. |
| MISSING | `ml/results/expected_results.csv` (filename in `phone_test.md:219–243`, directory proposed) and `ml/results/mobile_predictions.csv` (proposed) | Cannot match phone results to Python reference images. |
| MISSING | `ml/results/significance.csv` and `ml/results/bootstrap_intervals.csv` (proposed) | No defensible paired p-values or confidence intervals from separate aggregate tables. |
| MISSING | `ml/results/pytorch_onnx_parity.csv`, `ml/results/browser_parity.csv` and `ml/results/downscale_1280_parity.csv` (proposed) | Only saved ONNX-vs-FP32 precision comparisons are available. |
| MISSING | `ml/results/calibration_bins_APTOS_val_f0.csv`, `ml/results/reliability_APTOS_val_f0.png` and `ml/results/external_calibration.csv` (proposed) | Scalar ECE is available. Reliability curves and independent calibration are unavailable. |
| MISSING | `ml/results/activation_maps_APTOS_val_f0.npz` (proposed) | Only rendered activation overlays are available. |
| MISSING | `ml/data/processed/idrid_external.csv`, `ml/data/processed/idrid_external_cached.csv`, `ml/results/gradcam_faithfulness_Student_KD.json` (defined, `ml/scripts/prepare_datasets.py:75–90` and `ml/evaluate_ieee.py:274–279`) | No IDRiD rows in the saved ablation table or evidence for lesion-mask faithfulness. |
| MISSING | `ml/results/ieee_ablation_table.csv` rows for folds 1–4 or IDRiD, proposed `ml/results/cross_fold_summary.csv` | Do not present fold 0 as a five-fold estimate. |
| MISSING | `ml/checkpoints/teacher/teacher_resnet152_fold0_best.pt`, `ml/checkpoints/student/student_mobilenetv3_large_100_baseline_fold0_best.pt` and `ml/checkpoints/student/student_mobilenetv3_large_100_distill_fold0_best.pt` (defined, `ml/README.md:54–60`) | No original PyTorch checkpoint replay. Saved ONNX exports are present in the repository. |
| MISSING | Corresponding `*_summary.json` files beside each checkpoint (`ml/src/trainer_utils.py:209–222`), proposed `ml/results/run2.log` and `ml/results/environment.txt` | Executed settings, best epochs, calibration change, hardware details and exact training dependency versions cannot be confirmed. |
| MISSING | `phone_test.md` device/version, parity and memory tables, proposed `paper_package/screenshots/physical-iphone/` | The tester provided qualitative outcomes. No physical-device screenshots, completed matched timing series or clinical validation data were supplied. |
| MISSING | Proposed `ml/results/publication_permissions.md` | Public redistribution rights for retinal-image derivatives require confirmation before publication. |

No substitute data files or simulated clinical figures were created.
