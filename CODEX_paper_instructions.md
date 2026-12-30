# Write the DRScreen paper and build the PDF

Target: Journal of Medical and Biological Engineering (Springer). Read its current author guidelines first (abstract limit, headings, reference style, declarations). Use the Springer Nature LaTeX template (sn-jnl). Deliver `paper/main.tex`, `paper/refs.bib`, `paper/figures/`, `paper/main.pdf` and `paper/CHECKLIST.md`.

## Hard rules
- Take every number from the result files. Never invent or estimate. If a value here disagrees with a file, stop and report it.
- Verify every reference and DOI online. Drop anything you cannot verify.
- No model training, code changes or push.
- No hospital names, hospital images or patient data.
- No claim of diagnosis, clinical validation, or significant APTOS improvement.
- Write plain, direct English. Do not repeat the old draft's "As mentioned".

## Sources
- Repo branch `paper-experiments`
- `paper_package.zip`
- `results_idrid_fixed` zip (the only valid IDRiD results; never use QWK 0.6288)
- Old draft PDF, for background and related work only; its results are invalid

## Title and authors
DRScreen: An Offline, Bilingual Web Application for Diabetic Retinopathy Screening Using a Lightweight Distilled Model

Order: Boobesh Kumar S, Kishore S, Adithya S, ManiKandan S (mentor). Department of Computer Science and Engineering, KGiSL Institute of Technology, Coimbatore, India. Emails and corresponding author: leave marked TODO.

## Structure
Abstract, Introduction, Related Work, Materials and Methods, Application, Results, Discussion, Limitations, Conclusion, Declarations, References.

## Methods facts
- APTOS 2019: 3,662 images (grades 0-4: 1805, 370, 999, 193, 295).
- Duplicates: MD5 OR (pHash distance <= 4 AND SSIM >= 0.98) on border-cropped grayscale. 131 groups, 139 redundant images, 37 groups with conflicting labels. Labels unchanged.
- 5 folds; train / selection / calibration / test kept group-disjoint. Selection picks the checkpoint; calibration fits temperature and referral threshold; test evaluated once.
- Referral in experiments: argmax >= 2 OR p2+p3+p4 >= t. The app uses p2+p3+p4 >= t only when t is supplied; state this difference. On fold 0 test the flags agreed for 733/733 images.
- Models: ResNet152 teacher (58.15M), MobileNetV3-Large baseline and distilled (4.21M). Hyperparameters and augmentations: `facts.md`.
- IDRiD: 516 images, external test only.
- Cite APTOS 2019, IDRiD (CC BY 4.0), Ben Graham preprocessing, and the model and distillation papers.

## Results
Tables: APTOS 5-fold mean ± SD (all models, with ablations); per-grade recall; IDRiD per-fold; IDRiD ensemble (label it separately); ONNX variants.

Key checks:
- APTOS distilled vs baseline: QWK 0.896 vs 0.894, difference 0.0023, p=0.624: not significant.
- IDRiD per-fold distilled: QWK 0.744, accuracy 0.520, AUROC 0.944, referral sensitivity 0.888, specificity 0.856.
- IDRiD ensemble distilled vs baseline: QWK 0.764 vs 0.742 (p=0.068); AUROC 0.950 vs 0.938 (p<0.001). Exploratory; the app runs one model, not the ensemble.
- FP16: 5.71 MB, 68 ms CPU vs 31 ms for FP32 (FP16 is not faster). INT8 loses accuracy.
- Ablations: no significance tests, so make no ranking claims.

## Discussion and limitations
External five-grade accuracy is low; many IDRiD normal images are called mild; severe grades are weak; external calibration is poor; 95% sensitivity was not held externally; APTOS has no patient IDs; no clinical validation; no Android measurements; the quality gate is heuristic and not validated, and can pass images that are not proper fundus photographs.

Phone and parity: iPhone 13 checks (install, offline inference, history, Tamil) were reported on an EARLIER build with the earlier model; say so. Browser parity (49/50 grade and referral agreement) was measured on an earlier build; say so.

## Figures
1. Pipeline diagram matching the code.
2. App screenshots using IDRiD_028 (Testing Set, grade 2): quality pass, result with heatmap, retake on a blurred copy. Crop so no "KG Hospital" text is visible. Caption: illustrative example, desktop browser in mobile layout, not evidence of accuracy.
3. APTOS confusion matrices and ROC.
4. IDRiD ensemble confusion matrices and ROC/calibration (generate from predictions).
5. Activation maps, including errors; say they are not lesion segmentation.

## Declarations
- Funding: none.
- Competing interests: TODO confirm.
- Contributions: Boobesh Kumar S: AI and model development. Kishore S and Adithya S: PWA application and remaining system work. ManiKandan S: mentorship.
- Data: APTOS 2019 and IDRiD are public. Code: repository link.
- Ethics: public de-identified datasets only.
- AI assistance: disclose the AI tools used for code, experiments and writing (including Codex, Antigravity and Claude), per journal policy. Authors confirm.

## Finish
Compile without errors, inspect every PDF page, and list in CHECKLIST.md all TODOs, unverified items and numbers with their source files.
