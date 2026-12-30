# Figures and screenshots

## Evidence provenance

The seven saved evaluation plots in `ml/results/` came from the fold-0 evaluation record. `ml/evaluate_ieee.py:57–97,102–150,253–270` documents the plotting functions and 250 dpi source export. The package uses 300 dpi print density (11,811 pixels/metre). Changing print density reduces physical print size and adds no pixels or statistical information. Per-image predictions are **MISSING** at proposed `ml/results/predictions_APTOS_val_f0.csv`. No curves were fitted from screenshots.

| Figure files in `figures/` | Source and caption |
| --- | --- |
| [Teacher](figures/cm_Teacher_ResNet152_APTOS_val_f0.png), [baseline](figures/cm_Student_Baseline_APTOS_val_f0.png), [distilled](figures/cm_Student_KD_APTOS_val_f0.png) | Same filenames under `ml/results/`. Five-grade counts, true rows and predicted columns. Pixels unchanged at 1625 × 1375. Matrix values are also available in [machine-readable form](metrics/confusion_counts.csv). |
| [Referral ROC](figures/roc_referable_APTOS_val_f0.png) | Saved `ml/results/roc_referable_APTOS_val_f0.png`, 1625 × 1375. The positive class includes grades 2–4. The plot rounds AUROCs to three decimals. Use the CSV for four-decimal comparisons. |
| [Calibration](figures/calibration_ece.png) · [vector](figures/calibration_ece.svg) | 3000 × 1230. Bar lengths use the final ECE column in `ml/results/ieee_ablation_table.csv`. A reliability diagram is **MISSING** at proposed `ml/results/reliability_APTOS_val_f0.png`. |
| [Teacher CAM](figures/gradcam_Teacher_ResNet152.png), [baseline CAM](figures/gradcam_Student_Baseline.png), [distilled CAM](figures/gradcam_Student_KD.png) | Same filenames under `ml/results/`. Only the annotated predicted-class overlay row was retained, from pixel row 845 (zero-based) to the end, 4000 × 780. Source-photo rows are omitted. Columns are ordered by true grades 0 through 4. Per the code, each column uses the first available sample of its grade. These qualitative overlays retain retinal anatomy. Review redistribution permissions before public release. |
| [Pipeline](figures/pipeline.png) · [vector](figures/pipeline.svg) | 3000 × 1950. Implementation diagram based on the code paths in [PWA facts](pwa_facts.md). The phone computes the grade. Clinic push and report handling are separate backend activities after sync. |

## Screenshots

The screens below are fresh desktop Chromium captures of the isolated production build at 390 × 844 CSS pixels, 2× device scale. The intake fields were emptied and built-in placeholders remain visible. The test profile had no patient images, saved screenings or push subscription. Its notification permission state is unrelated to the physical phone.

| [Intake](screenshots/01-intake.png) | [Settings EN](screenshots/02-settings-en.png) | [Settings TA](screenshots/03-settings-ta.png) | [Offline history TA](screenshots/04-history-offline-ta.png) |
| --- | --- | --- | --- |
| ![Blank intake](screenshots/01-intake.png) | ![English version card](screenshots/02-settings-en.png) | ![Tamil version card](screenshots/03-settings-ta.png) | ![Empty offline history](screenshots/04-history-offline-ta.png) |

Result-screen evidence is **MISSING** at proposed `paper_package/screenshots/approved-result.png`. No clinical record was created to illustrate this screen.
