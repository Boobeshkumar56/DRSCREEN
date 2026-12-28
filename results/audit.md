# DRScreen Pre-Training Codebase Audit (Step 0)

Generated on branch `paper-experiments` before any new data preparation or model training.

---

## 1. Which split chose the best checkpoint? Was it also the reported validation fold?

**Yes.** The exact same held-out fold (`fold == 0` in the reported runs) both selected the best checkpoint and produced the reported validation metrics (`APTOS_val_f0`). There is no separate selection split or held-out test split.

- **Split construction (`ml/src/trainer_utils.py:42-43`):** `make_dataloaders` reads `splits_csv` and partitions it into `train_df = df[df["fold"] != fold]` and `val_df = df[df["fold"] == fold]`.
- **Checkpoint selection (`ml/src/trainer_utils.py:157-189`):** `run_training_loop` evaluates `model` on `val_loader` (`val_df`) after every epoch and saves `best_ckpt` whenever `float(val_metrics["qwk"]) > best_qwk`.
- **Reported evaluation (`ml/evaluate_ieee.py:230-231`):** `main()` filters `aptos_val_df = aptos_df[aptos_df["fold"] == args.fold]` and evaluates `best_ckpt` on that same fold, writing `APTOS_val_f0` rows in `ml/results/ieee_ablation_table.csv:2-4`.

---

## 2. Which data fitted the temperature?

The softmax temperature $T$ was fitted on the **same validation fold** (`val_loader`, i.e., APTOS `fold == 0`) used for checkpoint selection and final metric/ECE reporting.

- **Temperature fitting (`ml/src/trainer_utils.py:192-198`):** After training completes, `run_training_loop` reloads `best_ckpt`, runs `evaluate_model(model, val_loader, device)`, and calls `fit_temperature_scaling(val_logits, val_labels)`.
- **Optimization (`ml/src/metrics.py:114-137`):** `fit_temperature_scaling` optimizes `log_temp` with LBFGS (`lr=0.05`, `max_iter=100`, clamped to $T \in [0.2, 10.0]$) to minimize cross-entropy NLL on `val_logits` and `val_labels`, and computes `ece_before` and `ece_after` on that same validation fold.

---

## 3. Which referral rule produced sensitivity 0.9564? The confusion matrix gives 0.9530 by argmax.

- **Confusion matrix (`0.9530`):** In `ml/results/cm_Student_KD_APTOS_val_f0.png`, the true referable counts (Grades 2–4) are $200 + 39 + 59 = 298$. Using `y_pred = np.argmax(probs, axis=1)` (`ml/src/metrics.py:70,89`), the referable true positives (`pred_grade >= 2`) are $(162+21+4) + (10+22+7) + (16+8+34) = 187 + 39 + 58 = 284$, giving $284 / 298 = 0.95302 \approx \mathbf{0.9530}$.
- **Reported sensitivity (`0.9564`):** `compute_all_metrics` (`ml/src/metrics.py:77-80`) computes Referable DR sensitivity using the **summed referable probability threshold rule**, not argmax:
  - `ref_score = np.sum(probs[:, 2:], axis=1)` (`ml/src/metrics.py:79`)
  - `binary_screening_metrics` (`ml/src/metrics.py:39-44`) thresholds `y_pred = (y_score_bin >= 0.5).astype(int)` (`threshold = 0.5` default).
  - Under `P(G2) + P(G3) + P(G4) >= 0.5`, 1 additional referable case (where `argmax < 2` but summed referable probability $\ge 0.5$) is flagged positive: $285 / 298 = 0.956376 \approx \mathbf{0.9564}$ (`ml/results/ieee_ablation_table.csv:4`).
- **Note on PWA divergence (`pwa/src/ml/onnxRunner.ts:74-88`):** The TypeScript PWA uses a third variant, the union rule `predGrade >= 2 || referableScore >= referableThreshold` (`0.5`), whereas Python `compute_all_metrics` uses `referableScore >= 0.5` only.

---

## 4. Was IDRiD used anywhere in training?

**No.** IDRiD was never used in training, checkpoint selection, temperature scaling, or threshold selection.

- **Training scripts (`ml/train_teacher.py:16`, `ml/train_distill.py:17`, `ml/DRScreen_Phase1_Colab.ipynb:192-242`):** Only APTOS 2019 (`aptos_5fold_cached.csv`) is passed to `--splits-csv`.
- **IDRiD dataset builder (`ml/src/dataset.py:56-98`):** `build_idrid_external_csv` assigns `fold = -1` and `dataset = "idrid"`.
- **Evaluation only (`ml/evaluate_ieee.py:219,233-235,274-277`):** IDRiD is only accepted via `--idrid-splits` as `IDRiD_ZeroShot` for external evaluation and `eval_idrid_lesion_faithfulness`. In the existing `ml/results/ieee_ablation_table.csv`, only `APTOS_val_f0` was evaluated.

---

## 5. Hyperparameters: Learning rates, batch sizes, augmentations, seeds, optimiser, scheduler and input size

| Setting | Value | File & Line |
|---|---|---|
| **Seed** | `42` (`random`, `numpy`, `torch`, `cuda`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `StratifiedKFold`) | `ml/src/config.py:20`, `ml/src/trainer_utils.py:19-25`, `ml/src/dataset.py:33,45` |
| **Input size** | `224 x 224` (`img_size = 224`) | `ml/src/config.py:21` |
| **Batch size** | `32` | `ml/src/config.py:24`, `ml/DRScreen_Phase1_Colab.ipynb:198,215,234` |
| **Epochs** | Teacher: `18`; Student (baseline & distill): `22` | `ml/src/config.py:30-31`, `ml/DRScreen_Phase1_Colab.ipynb:197,214,233` |
| **Learning rates** | Teacher (`resnet152`): `2e-4`; Student (`mobilenetv3_large_100`): `4e-4` | `ml/src/config.py:32-33`, `ml/train_teacher.py:23`, `ml/train_distill.py:24` |
| **Optimiser** | `AdamW`, `weight_decay = 1e-4`, grad clip `max_norm = 2.0` | `ml/src/config.py:34`, `ml/train_teacher.py:43`, `ml/train_distill.py:76`, `ml/src/trainer_utils.py:153` |
| **Scheduler** | `CosineAnnealingLR(T_max=epochs, eta_min=1e-6)`, stepped per epoch | `ml/train_teacher.py:44`, `ml/train_distill.py:77`, `ml/src/trainer_utils.py:160` |
| **Hard Loss & Sampling** | `FocalCrossEntropyLoss(gamma=1.5, label_smoothing=0.05)` with inverse-freq `class_weights` (`power=0.5`); `WeightedRandomSampler(power=0.5)` | `ml/src/losses.py:14-15`, `ml/src/config.py:35`, `ml/src/dataset.py:101-114`, `ml/src/trainer_utils.py:61-69` |
| **KD Loss** | `HybridDistillationLoss`: `alpha=0.4` (hard), `1-alpha=0.6` (KL, `T=4.0`), `beta=0.2` (cosine feature alignment) | `ml/src/config.py:37-39`, `ml/src/losses.py:38-74` |
| **Augmentations** (train only) | `HorizontalFlip(p=0.5)`, `VerticalFlip(p=0.5)`, `RandomRotate90(p=0.5)`, `Affine(scale=(0.92,1.08), translate_percent=(-0.04,0.04), rotate=(-25,25), border_mode=0, p=0.7)`, `RandomBrightnessContrast(0.12, 0.12, p=0.5)`, `GaussianBlur(blur_limit=(3,5), p=0.15)` | `ml/src/augmentations.py:8-29`, `ml/src/trainer_utils.py:45-58` |

---

## 6. Do Python and TypeScript preprocessing match?

**They match conceptually, but do NOT match bit-for-bit / pixel-for-pixel.** Several implementation differences can shift pixel values and downstream logits:

1. **Foreground crop box (`ml/src/preprocessing.py:15-31` vs `pwa/src/ml/preprocess.ts:77-109, 189-203`):**
   - Python converts the full-resolution image with `cv2.cvtColor(..., cv2.COLOR_RGB2GRAY)` and thresholds `gray > 7`.
   - TypeScript first downscales the image to `maxScan = 512` on a 2D `<canvas>`, computes `0.299*R + 0.587*G + 0.114*B > 7`, and scales the bounding box back with `Math.round`. Downscaling + rounding can shift the crop box by several pixels.
2. **Padding and resizing (`ml/src/preprocessing.py:34-61` vs `pwa/src/ml/preprocess.ts:217-244`):**
   - Python performs exact integer `pad_to_square` followed by `cv2.resize(..., (224, 224), interpolation=cv2.INTER_AREA)`.
   - TypeScript draws the cropped region directly onto a 224×224 black canvas using fractional coordinates and browser-dependent `imageSmoothingQuality = 'high'` resampling (not `INTER_AREA`).
3. **Ben Graham Gaussian blur (`ml/src/preprocessing.py:45-49` vs `pwa/src/ml/preprocess.ts:13-71, 134-149`):**
   - Python calls `cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=10.0)` on `uint8` (which uses OpenCV's `BORDER_REFLECT_101` by default and `uint8` intermediate rounding) followed by `cv2.addWeighted(img_rgb, 4.0, blurred, -4.0, 128.0)`.
   - TypeScript builds a 61-tap (`radius = round(3 * 10) = 30`) `Float32Array` kernel, blurs in floating point using edge-clamped (`BORDER_REPLICATE`) padding (`pwa/src/ml/preprocess.ts:47,63`), and rounds only at the end (`Math.round(4.0 * c - 4.0 * cBlur + 128.0)`).
4. **ImageNet normalization (`ml/src/preprocessing.py:64-70` vs `pwa/src/ml/preprocess.ts:152-156`):**
   - Both divide `uint8` by `255.0`, subtract `(0.485, 0.456, 0.406)`, divide by `(0.229, 0.224, 0.225)`, and output `float32` NCHW `[1, 3, 224, 224]`. This final step matches once the preceding `uint8` RGB pixels match.
