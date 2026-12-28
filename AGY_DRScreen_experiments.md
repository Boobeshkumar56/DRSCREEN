# DRScreen: experiment instructions for AGY

You are working in the DRScreen repository (`ml/`, `pwa/`, `backend/`). Run heavy training on Google Colab. The goal is verified results for a research paper.

## Rules
1. Never invent, estimate or hand-edit a result. Every number must come from a saved script output. If something fails, report it.
2. IDRiD is for external testing only. No training, model selection, calibration or threshold choice on it.
3. Keep the original code and results. Work on a branch named `paper-experiments`.
4. Save checkpoints, optimiser state and logs to Google Drive after every epoch, and resume after Colab disconnects.
5. Do not commit datasets, API keys or patient information.
6. Stop and ask the user before deleting anything or changing the method.

## Step 0: Audit, then stop and report
Write `results/audit.md`, giving file and line for each answer:
- Which split chose the best checkpoint? Was it also the reported validation fold?
- Which data fitted the temperature?
- Which referral rule produced sensitivity 0.9564? The confusion matrix gives 0.9530 by argmax.
- Was IDRiD used anywhere in training?
- Learning rates, batch sizes, augmentations, seeds, optimiser, scheduler and input size.
- Do Python and TypeScript preprocessing match?

## Step 1: Data
- Find exact duplicates (MD5) and near duplicates (perceptual hash) in APTOS 2019.
- Keep each duplicate group in one split. List groups with conflicting labels.
- Make 5 stratified group folds. In each, the outer fold is test only. Split the rest into train, selection (10%) and calibration (10%).
- Save `splits.csv` and reuse it for every model.

## Step 2: Training, all 5 folds
1. ResNet152 teacher
2. MobileNetV3-Large supervised baseline
3. Distilled student (logits and features, current settings)
4. Ablation: logit distillation only
5. Ablation: feature alignment only

Each student uses the teacher from the same fold. Give all students the same schedule and augmentations. Run fold 0 end to end first and report before continuing.

## Step 3: Evaluation
- Fit temperature and referral threshold on the calibration split only.
- Use one stated referral rule everywhere.
- Report QWK, accuracy, macro-F1, per-grade recall, referable sensitivity, specificity, AUROC and ECE, before and after calibration.
- Give mean and standard deviation over folds, plus bootstrap 95% confidence intervals.
- Compare baseline and distilled student with a paired bootstrap (QWK, AUROC) and McNemar's test.

## Step 4: External test
Evaluate all five fold models of each type on the IDRiD Disease Grading images (both official splits). State the image count and report the same metrics.

## Step 5: Deployment
- Export FP32, FP16 and INT8 ONNX. Record size, agreement with PyTorch, CPU latency, hardware and thread count.
- Compare Python and browser tensors and predictions on the same 50 images.
- Write `results/phone_test.md`, a checklist the user can follow on an Android phone: load time, first and repeat inference, memory and airplane mode. Do not fill in values yourself.

## Optional, only after Steps 1 to 5
Ordinal loss, 384 px input, two more seeds, and activation-map overlap with IDRiD lesion masks. Report these separately.

## What to return: `drscreen_results.zip`
- `audit.md`, `splits.csv`, duplicate report
- `predictions/<model>_<fold>_<dataset>.csv` with image_id, true_grade, predicted_grade, p0 to p4, logits, referral_flag
- `metrics.csv`, `metrics_summary.csv`, significance test output
- Training logs, config files, seeds, package versions, GPU type
- Confusion matrices, ROC curves, calibration plots and activation maps (300 dpi PNG)
- ONNX benchmark and preprocessing match report
- `run_notes.md`: what ran, what failed, what was skipped and every change from the original method
