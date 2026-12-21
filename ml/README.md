# DRScreen — Phase 1: Dataset Prep, Teacher–Student Knowledge Distillation & ONNX Export

This directory contains the complete Phase 1 ML pipeline for **DRScreen** (5-grade Diabetic Retinopathy screening).

## Pipeline Overview
1. **Datasets & Splits (`scripts/prepare_datasets.py`)**
   - **APTOS 2019 Blindness Detection** (`3,662` images) → stratified 5-fold CV (`aptos_5fold.csv`).
   - **IDRiD** (`516` grading images) → zero-shot Indian clinical cohort external test (`idrid_external.csv`).
   - Optional `--pre-cache` saves preprocessed `224×224` Ben Graham + circular-cropped PNGs for **5–10× faster Colab GPU epochs**.
2. **Teacher Training (`train_teacher.py`)**
   - `ResNet152` (or `tf_efficientnet_b4.ns_jft_in1k`) trained with Class-Weighted Focal CE + WeightedRandomSampler + Cosine LR + AMP.
3. **Student Baseline & Knowledge Distillation (`train_distill.py`)**
   - `--mode baseline`: `MobileNetV3-Large` trained from scratch with Focal CE (for IEEE ablation comparison).
   - `--mode distill`: `MobileNetV3-Large` distilled from Teacher using **Hard Focal CE + Temperature KL Divergence + Cosine Feature Alignment**, followed by **LBFGS Temperature Scaling** to calibrate confidence.
4. **IEEE Evaluation (`evaluate_ieee.py`)**
   - Outputs `results/ieee_ablation_table.csv` & `.md`, Confusion Matrices, Referable DR (`Grade >= 2`) ROC curves, Grad-CAM Grids, and optional IDRiD lesion-mask Pointing-Game / IoU faithfulness.
5. **Dual-Output ONNX Export (`export_onnx.py`)**
   - Exports `drscreen_student_fp32.onnx`, `drscreen_student_fp16.onnx`, and `drscreen_student_int8.onnx` with dual outputs (`logits`, `conv_features`), plus `head_weights.json` and `model_metadata.json` for Phase 2 PWA zero-backprop Grad-CAM.

## Quickstart on Google Colab (Recommended)
1. Upload the `ml/` folder to Google Drive (e.g., `MyDrive/DRScreen/ml`) or push to GitHub.
2. Open `DRScreen_Phase1_Colab.ipynb` in Google Colab, select **Runtime → Change runtime type → T4 GPU**.
3. Upload your `kaggle.json` (from Kaggle → Account → Create New Token) and accept the `aptos2019-blindness-detection` competition rules on Kaggle.
4. Run the notebook cells top-to-bottom. All checkpoints, IEEE plots/tables (`results/`), and the Phase 2 PWA model bundle (`export_bundle/`) are saved directly to Google Drive.

## CLI Usage (Local GPU / Colab Terminal)
```bash
pip install -r requirements.txt

# 1. Prepare splits & pre-cache 224x224 images
python scripts/prepare_datasets.py \
  --aptos-csv data/raw/aptos/train.csv \
  --aptos-images data/raw/aptos/train_images \
  --idrid-train-csv data/raw/idrid/a.csv \
  --idrid-train-images data/raw/idrid/train \
  --idrid-test-csv data/raw/idrid/b.csv \
  --idrid-test-images data/raw/idrid/test \
  --out-dir data/processed \
  --pre-cache

# 2. Train Teacher (ResNet152)
python train_teacher.py --splits-csv data/processed/aptos_5fold_cached.csv --pre-cached

# 3. Train Student Baseline (Ablation)
python train_distill.py --mode baseline --splits-csv data/processed/aptos_5fold_cached.csv --pre-cached

# 4. Train Knowledge-Distilled Student
python train_distill.py \
  --mode distill \
  --splits-csv data/processed/aptos_5fold_cached.csv \
  --teacher-ckpt checkpoints/teacher/teacher_resnet152_fold0_best.pt \
  --pre-cached

# 5. Evaluate IEEE Metrics & Generate Plots
python evaluate_ieee.py \
  --models \
    Teacher_ResNet152=checkpoints/teacher/teacher_resnet152_fold0_best.pt \
    Student_Baseline=checkpoints/student/student_mobilenetv3_large_100_baseline_fold0_best.pt \
    Student_KD=checkpoints/student/student_mobilenetv3_large_100_distill_fold0_best.pt \
  --aptos-splits data/processed/aptos_5fold_cached.csv \
  --idrid-splits data/processed/idrid_external_cached.csv \
  --pre-cached

# 6. Export Dual-Output ONNX Bundle for Phase 2 PWA
python export_onnx.py \
  --ckpt checkpoints/student/student_mobilenetv3_large_100_distill_fold0_best.pt \
  --aptos-splits data/processed/aptos_5fold_cached.csv \
  --out-dir export_bundle \
  --pre-cached
```
