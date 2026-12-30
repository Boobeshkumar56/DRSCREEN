# Statistical significance

**MISSING** — paired test outputs at proposed `ml/results/significance.csv` and uncertainty intervals at `ml/results/bootstrap_intervals.csv`. No p-values, confidence intervals or significance claims are supplied.

The available files contain separate model-level metrics and confusion matrices. These do not identify which individual images the models classified differently. For example, knowing the number correct for each model cannot recover the two discordant counts needed for a paired McNemar test. AUROC comparisons also need corresponding per-case scores.

Required inputs are **MISSING** at `ml/data/processed/aptos_5fold.csv` and proposed `ml/results/predictions_APTOS_val_f0.csv`. A future analysis would require aligned ground truth and predictions, an independence or patient-clustering assessment, predefined comparisons, and documented interval and multiplicity methods. The descriptive differences in [results_report.md](results_report.md) are the only comparisons supported here.
