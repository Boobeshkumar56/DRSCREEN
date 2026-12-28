"""IEEE-grade multi-model evaluation, ablation tables, ROC curves, confusion matrices, and Grad-CAM grids."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader

from src.config import DR_CLASS_NAMES, TrainConfig
from src.dataset import DRDataset
from src.gradcam import compute_cam_heatmap, evaluate_cam_against_lesion_mask, overlay_cam_on_rgb
from src.metrics import compute_all_metrics, compute_referral_flags
from src.models import DRClassifier
from src.preprocessing import normalize_for_model, preprocess_fundus_rgb


def load_ckpt_model(ckpt_path: Path, device: torch.device) -> Tuple[DRClassifier, float, float, bool, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DRClassifier(
        backbone_name=ckpt["backbone_name"],
        num_classes=ckpt.get("num_classes", 5),
        pretrained=False,
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    temp = float(ckpt.get("temperature", 1.0))
    ref_t = float(ckpt.get("referral_threshold", 0.5))
    achieved_095 = bool(ckpt.get("referral_threshold_achieved_095", False))
    return model, temp, ref_t, achieved_095, ckpt


@torch.no_grad()
def predict_dataset(
    model: DRClassifier,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    logits_all, labels_all = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs).cpu().numpy()
        logits_all.append(logits)
        labels_all.append(labels.numpy())
    logits_np = np.concatenate(logits_all, axis=0)
    labels_np = np.concatenate(labels_all, axis=0)
    return labels_np, logits_np


def save_predictions_csv(
    out_path: Path,
    image_ids: pd.Series,
    y_true: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    ref_threshold: float,
) -> None:
    flags_t, pred_grade, _ = compute_referral_flags(probs, threshold=ref_threshold)
    flags_05, _, _ = compute_referral_flags(probs, threshold=0.5)
    df = pd.DataFrame(
        {
            "image_id": image_ids.values,
            "true_grade": y_true,
            "predicted_grade": pred_grade,
            "p0": probs[:, 0],
            "p1": probs[:, 1],
            "p2": probs[:, 2],
            "p3": probs[:, 3],
            "p4": probs[:, 4],
            "logit0": logits[:, 0],
            "logit1": logits[:, 1],
            "logit2": logits[:, 2],
            "logit3": logits[:, 3],
            "logit4": logits[:, 4],
            "referral_flag": flags_t,
            "referral_flag_t05": flags_05,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def save_confusion_matrix(cm: List[List[int]], title: str, out_path: Path) -> None:
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"G{i}" for i in range(5)],
        yticklabels=[f"G{i}" for i in range(5)],
    )
    plt.xlabel("Predicted Grade")
    plt.ylabel("True Grade")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_referable_roc_curve(
    roc_entries: List[Tuple[str, np.ndarray, np.ndarray]],
    dataset_name: str,
    out_path: Path,
) -> None:
    plt.figure(figsize=(6.5, 5.5))
    for label, y_true, probs in roc_entries:
        y_bin = (y_true >= 2).astype(int)
        y_score = np.sum(probs[:, 2:], axis=1)
        if len(np.unique(y_bin)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_score)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{label} (AUROC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title(f"Referable DR (Grade >= 2) ROC — {dataset_name}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


@torch.no_grad()
def save_gradcam_grid(
    model: DRClassifier,
    df: pd.DataFrame,
    device: torch.device,
    img_size: int,
    is_pre_cached: bool,
    out_path: Path,
) -> None:
    """Save 1 representative sample per DR grade (0..4) showing Preprocessed vs Grad-CAM."""
    cls_weights = model.classifier.weight.detach().cpu().numpy()
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))

    for grade in range(5):
        sub = df[df["diagnosis"] == grade]
        ax_top, ax_bot = axes[0, grade], axes[1, grade]
        if sub.empty:
            ax_top.axis("off")
            ax_bot.axis("off")
            continue

        row = sub.iloc[0]
        bgr = cv2.imread(str(row["image_path"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not is_pre_cached:
            rgb = preprocess_fundus_rgb(rgb, img_size=img_size)

        inp = torch.from_numpy(normalize_for_model(rgb)).unsqueeze(0).to(device)
        logits, _, conv_map = model.forward_all(inp)
        pred = int(torch.argmax(logits, dim=-1).item())
        cam = compute_cam_heatmap(
            conv_map[0].cpu().numpy(),
            cls_weights,
            target_class=pred,
            out_size=(img_size, img_size),
        )
        overlay = overlay_cam_on_rgb(rgb, cam, alpha=0.45)

        ax_top.imshow(rgb)
        ax_top.set_title(f"True: {DR_CLASS_NAMES[grade]}", fontsize=9)
        ax_top.axis("off")

        ax_bot.imshow(overlay)
        ax_bot.set_title(f"Pred: {DR_CLASS_NAMES[pred]}", fontsize=9)
        ax_bot.axis("off")

    plt.suptitle("DRScreen Client-Compatible Grad-CAM Explanations (Grades 0-4)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


@torch.no_grad()
def eval_idrid_lesion_faithfulness(
    model: DRClassifier,
    idrid_df: pd.DataFrame,
    mask_dir: Path,
    device: torch.device,
    img_size: int,
    is_pre_cached: bool,
) -> Dict[str, float]:
    """Check if Grad-CAM peaks fall inside ground-truth IDRiD lesion masks (EX/HE/MA/SE)."""
    cls_weights = model.classifier.weight.detach().cpu().numpy()
    mask_files = list(mask_dir.rglob("*.tif")) + list(mask_dir.rglob("*.png"))
    hits, energies, ious = [], [], []

    for _, row in idrid_df.iterrows():
        img_id = str(row["image_id"])
        matched = [p for p in mask_files if img_id in p.stem]
        if not matched:
            continue

        combined_mask = np.zeros((img_size, img_size), dtype=np.uint8)
        for mp in matched:
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            m_resized = cv2.resize(m, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            combined_mask = np.maximum(combined_mask, (m_resized > 0).astype(np.uint8))

        if not np.any(combined_mask):
            continue

        bgr = cv2.imread(str(row["image_path"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not is_pre_cached:
            rgb = preprocess_fundus_rgb(rgb, img_size=img_size)
        inp = torch.from_numpy(normalize_for_model(rgb)).unsqueeze(0).to(device)
        logits, _, conv_map = model.forward_all(inp)
        pred = int(torch.argmax(logits, dim=-1).item())
        cam = compute_cam_heatmap(conv_map[0].cpu().numpy(), cls_weights, pred, (img_size, img_size))
        res = evaluate_cam_against_lesion_mask(cam, combined_mask)
        if res["has_lesion"] > 0:
            hits.append(res["pointing_hit"])
            energies.append(res["energy_inside"])
            ious.append(res["iou_top20"])

    if not hits:
        return {"matched_images": 0}
    return {
        "matched_images": len(hits),
        "pointing_game_hit_rate": round(float(np.mean(hits)), 4),
        "mean_energy_inside_lesions": round(float(np.mean(energies)), 4),
        "mean_top20_iou": round(float(np.mean(ious)), 4),
    }


def main() -> None:
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Evaluate trained models and build IEEE results.")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of label=checkpoint_path pairs, e.g. Teacher=checkpoints/teacher/...pt StudentKD=...",
    )
    parser.add_argument("--aptos-splits", type=Path, required=True, help="APTOS 5-fold CSV")
    parser.add_argument("--fold", type=int, default=cfg.fold)
    parser.add_argument("--idrid-splits", type=Path, default=None, help="Optional IDRiD external CSV")
    parser.add_argument("--idrid-mask-dir", type=Path, default=None, help="Optional IDRiD lesion mask root dir")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pre-cached", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    aptos_df = pd.read_csv(args.aptos_splits)
    fold_col = f"fold{args.fold}"
    if fold_col not in aptos_df.columns:
        raise ValueError(f"Expected column '{fold_col}' in {args.aptos_splits}")

    aptos_test_df = aptos_df[aptos_df[fold_col] == "test"].reset_index(drop=True)
    datasets_to_eval: List[Tuple[str, pd.DataFrame]] = [(f"APTOS_test_f{args.fold}", aptos_test_df)]

    if args.idrid_splits and args.idrid_splits.exists():
        idrid_df = pd.read_csv(args.idrid_splits)
        datasets_to_eval.append(("IDRiD_ZeroShot", idrid_df))

    table_rows = []
    for ds_name, ds_df in datasets_to_eval:
        ds = DRDataset(ds_df, img_size=cfg.img_size, is_pre_cached=args.pre_cached)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=cfg.num_workers)
        roc_entries = []

        for spec in args.models:
            if "=" not in spec:
                raise ValueError(f"Expected label=path format, got '{spec}'")
            label, ckpt_str = spec.split("=", 1)
            ckpt_path = Path(ckpt_str)
            model, temp, ref_t, achieved_095, _ = load_ckpt_model(ckpt_path, device)

            n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
            size_mb = ckpt_path.stat().st_size / (1024 * 1024)

            y_true, logits_np = predict_dataset(model, loader, device)
            probs_raw = torch.softmax(torch.tensor(logits_np), dim=-1).numpy()
            probs_cal = torch.softmax(torch.tensor(logits_np) / temp, dim=-1).numpy()

            metrics_raw = compute_all_metrics(y_true, probs_raw, referable_threshold=0.5)
            metrics_cal = compute_all_metrics(y_true, probs_cal, referable_threshold=ref_t)
            roc_entries.append((label, y_true, probs_cal))

            save_predictions_csv(
                args.out_dir / "predictions" / f"{label}_fold{args.fold}_{ds_name}.csv",
                ds_df["image_id"],
                y_true,
                logits_np,
                probs_cal,
                ref_threshold=ref_t,
            )

            save_confusion_matrix(
                metrics_cal["confusion_matrix"],
                title=f"{label} — {ds_name} (QWK={metrics_cal['qwk']:.3f})",
                out_path=args.out_dir / f"cm_{label}_{ds_name}.png",
            )

            if ds_name.startswith("APTOS"):
                save_gradcam_grid(
                    model,
                    ds_df,
                    device,
                    img_size=cfg.img_size,
                    is_pre_cached=args.pre_cached,
                    out_path=args.out_dir / f"gradcam_{label}_f{args.fold}.png",
                )

            lesion_faith = {}
            if ds_name.startswith("IDRiD") and args.idrid_mask_dir and args.idrid_mask_dir.exists():
                lesion_faith = eval_idrid_lesion_faithfulness(
                    model, ds_df, args.idrid_mask_dir, device, cfg.img_size, args.pre_cached
                )
                with open(args.out_dir / f"gradcam_faithfulness_{label}.json", "w", encoding="utf-8") as f:
                    json.dump(lesion_faith, f, indent=2)

            for stage, m, t_used in [
                ("uncalibrated", metrics_raw, 0.5),
                ("calibrated", metrics_cal, ref_t),
            ]:
                rec = m["per_class_recall"]
                table_rows.append(
                    {
                        "Dataset": ds_name,
                        "Fold": args.fold,
                        "Model": label,
                        "Stage": stage,
                        "Params (M)": round(n_params_m, 2),
                        "Ckpt Size (MB)": round(size_mb, 2),
                        "Temp": 1.0 if stage == "uncalibrated" else temp,
                        "Ref_t": t_used,
                        "Cal_095_Achieved": achieved_095 if stage == "calibrated" else False,
                        "QWK": m["qwk"],
                        "Acc": m["accuracy"],
                        "Macro-F1": m["macro_f1"],
                        "Recall_G0": rec[0],
                        "Recall_G1": rec[1],
                        "Recall_G2": rec[2],
                        "Recall_G3": rec[3],
                        "Recall_G4": rec[4],
                        "Ref-Sens (at t)": m["ref_sensitivity"],
                        "Ref-Spec (at t)": m["ref_specificity"],
                        "Ref-Sens (t=0.5)": m["ref_sensitivity_t05"],
                        "Ref-Spec (t=0.5)": m["ref_specificity_t05"],
                        "Ref-AUROC": m["ref_auroc"],
                        "ECE": m["ece"],
                    }
                )

        save_referable_roc_curve(roc_entries, ds_name, args.out_dir / f"roc_referable_{ds_name}.png")

    summary_df = pd.DataFrame(table_rows)
    summary_df.to_csv(args.out_dir / "metrics.csv", index=False)
    summary_df.to_csv(args.out_dir / f"metrics_fold{args.fold}.csv", index=False)
    summary_df.to_csv(args.out_dir / "ieee_ablation_table.csv", index=False)
    with open(args.out_dir / "ieee_ablation_table.md", "w", encoding="utf-8") as f:
        f.write(summary_df.to_markdown(index=False))

    print("\n=== IEEE ABLATION & CROSS-DATASET SUMMARY ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved figures and tables to {args.out_dir}")


if __name__ == "__main__":
    main()
