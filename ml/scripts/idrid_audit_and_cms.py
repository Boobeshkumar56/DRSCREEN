"""Verify IDRiD label mapping, render IDRiD vs APTOS raw/preprocessed sheet, and export IDRiD confusion matrices."""

import argparse
from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DR_CLASS_NAMES, TrainConfig
from src.dataset import resolve_image_path
from src.preprocessing import preprocess_fundus_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="IDRiD label verification, raw/preprocessed sheet, and CMs.")
    parser.add_argument("--idrid-train-csv", type=Path, required=True)
    parser.add_argument("--idrid-test-csv", type=Path, required=True)
    parser.add_argument("--idrid-external-csv", type=Path, required=True)
    parser.add_argument("--aptos-splits-raw", type=Path, required=True)
    parser.add_argument("--idrid-pred-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = TrainConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify label mapping on 20 random IDRiD images against official raw CSVs
    raw_frames = []
    for split_tag, p in [("Training Set", args.idrid_train_csv), ("Testing Set", args.idrid_test_csv)]:
        r = pd.read_csv(p)
        r.columns = [c.strip() for c in r.columns]
        id_col = next(c for c in r.columns if "image" in c.lower())
        gr_col = next(c for c in r.columns if "retinopathy" in c.lower() or "grade" in c.lower())
        sub = r[[id_col, gr_col]].dropna().copy()
        sub.columns = ["image_id", "raw_grade"]
        sub["split_tag"] = split_tag
        sub["image_id"] = sub["image_id"].astype(str).str.strip()
        sub["raw_grade"] = sub["raw_grade"].astype(int)
        raw_frames.append(sub)
    raw_idrid = pd.concat(raw_frames, ignore_index=True)

    ext_df = pd.read_csv(args.idrid_external_csv)
    ext_df["image_id"] = ext_df["image_id"].astype(str).str.strip()
    ext_df["split_tag"] = ext_df["image_path"].apply(
        lambda s: "Training Set" if "Training Set" in str(s) else "Testing Set"
    )
    merged = ext_df.merge(raw_idrid, on=["split_tag", "image_id"], how="inner")
    assert len(merged) == len(ext_df), f"Label merge mismatch: {len(merged)} vs {len(ext_df)}"
    assert (merged["diagnosis"] == merged["raw_grade"]).all(), "Found label mapping mismatch!"

    sample20 = merged.sample(n=20, random_state=42)[["split_tag", "image_id", "raw_grade", "diagnosis", "image_path"]].copy()
    sample20["match"] = sample20["raw_grade"] == sample20["diagnosis"]
    sample20.to_csv(args.out_dir / "idrid_label_verification_20.csv", index=False)
    print(f"Verified 20/20 random IDRiD labels match official raw CSVs (total {len(merged)}/516):")
    print(sample20[["split_tag", "image_id", "raw_grade", "diagnosis", "match"]].to_string(index=False))

    # 2. Save sheet of raw and preprocessed IDRiD images beside APTOS examples (Grades 0-4)
    aptos_df = pd.read_csv(args.aptos_splits_raw)
    fig, axes = plt.subplots(5, 4, figsize=(13, 15))
    col_titles = ["IDRiD Raw", "IDRiD Preprocessed", "APTOS Raw", "APTOS Preprocessed"]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=11, fontweight="bold")

    for grade in range(5):
        id_row = merged[merged["diagnosis"] == grade].iloc[0]
        ap_row = aptos_df[aptos_df["diagnosis"] == grade].iloc[0]

        for col_offset, (row_info, tag) in enumerate([(id_row, "IDRiD"), (ap_row, "APTOS")]):
            bgr = cv2.imread(str(row_info["image_path"]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            raw_disp = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            prep_disp = preprocess_fundus_rgb(rgb, img_size=cfg.img_size, use_ben_graham=cfg.use_ben_graham,
                                              sigma_x=cfg.ben_graham_sigma, tol=cfg.crop_tolerance)
            ax_raw = axes[grade, col_offset * 2]
            ax_prep = axes[grade, col_offset * 2 + 1]
            ax_raw.imshow(raw_disp)
            ax_raw.set_ylabel(f"Grade {grade}\n({DR_CLASS_NAMES[grade]})", fontsize=9)
            ax_raw.set_xlabel(f"{tag}: {row_info['image_id']}", fontsize=8)
            ax_raw.set_xticks([]); ax_raw.set_yticks([])
            ax_prep.imshow(prep_disp)
            ax_prep.set_xlabel(f"{tag} Preprocessed", fontsize=8)
            ax_prep.set_xticks([]); ax_prep.set_yticks([])

    plt.suptitle("IDRiD vs. APTOS 2019: Raw & Ben-Graham Preprocessed Comparison (Grades 0–4)", fontsize=13)
    plt.tight_layout()
    plt.savefig(args.out_dir / "idrid_vs_aptos_sheet.png", dpi=200)
    plt.close()

    # 3. Export confusion matrices for all 5 models on IDRiD (pooled across 5 fold models, N=2580)
    models = ["Teacher_ResNet152", "Student_Baseline", "Student_LogitOnly", "Student_FeatOnly", "Student_KD"]
    for model_name in models:
        parts = []
        for pred_dir in args.idrid_pred_dirs:
            for fold in range(5):
                p = pred_dir / f"{model_name}_fold{fold}_IDRiD_ZeroShot.csv"
                if p.exists():
                    parts.append(pd.read_csv(p))
        if not parts:
            print(f"Warning: no IDRiD predictions found for {model_name}")
            continue
        df_m = pd.concat(parts, ignore_index=True)
        cm = confusion_matrix(df_m["true_grade"], df_m["predicted_grade"], labels=[0, 1, 2, 3, 4])
        plt.figure(figsize=(6.5, 5.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=[f"G{i}" for i in range(5)], yticklabels=[f"G{i}" for i in range(5)])
        plt.xlabel("Predicted Grade")
        plt.ylabel("True Grade")
        plt.title(f"{model_name} — IDRiD Zero-Shot (5 Fold Models Pooled, N={len(df_m)})")
        plt.tight_layout()
        plt.savefig(args.out_dir / f"cm_{model_name}_IDRiD_5fold_pooled.png", dpi=300)
        plt.close()
        print(f"Saved CM for {model_name} (N={len(df_m)})")


if __name__ == "__main__":
    main()
