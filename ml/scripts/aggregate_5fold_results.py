"""Aggregate 5-fold out-of-fold predictions: Mean/SD, pooled CMs, group-bootstrap CIs, paired bootstrap, and McNemar."""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, auc, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import compute_ece


def mcnemar_exact_and_chi2(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, float | int]:
    """McNemar's test comparing paired binary correctness arrays (A=baseline, B=distilled)."""
    n10 = int(np.sum((correct_a == 1) & (correct_b == 0)))  # A right, B wrong
    n01 = int(np.sum((correct_a == 0) & (correct_b == 1)))  # A wrong, B right
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n_a_only": 0, "n_b_only": 0, "chi2": 0.0, "p_chi2": 1.0, "p_exact": 1.0}
    chi2_stat = ((abs(n10 - n01) - 1.0) ** 2) / n_disc
    p_chi2 = float(1.0 - chi2.cdf(chi2_stat, df=1))
    p_exact = float(binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_a_only": n10,
        "n_b_only": n01,
        "chi2": round(float(chi2_stat), 4),
        "p_chi2": p_chi2,
        "p_exact": p_exact,
    }


def group_bootstrap_indices(group_ids: np.ndarray, n_boot: int, seed: int) -> List[np.ndarray]:
    """Pre-generate group-cluster bootstrap sample index arrays (resampling dup_group_id with replacement)."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(group_ids)
    group_to_idx = {g: np.where(group_ids == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)
    boot_indices = []
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
        boot_indices.append(idx)
    return boot_indices


def eval_pooled_metrics(df: pd.DataFrame) -> Dict[str, float]:
    y_true = df["true_grade"].to_numpy(dtype=np.int64)
    y_pred = df["predicted_grade"].to_numpy(dtype=np.int64)
    probs = df[["p0", "p1", "p2", "p3", "p4"]].to_numpy(dtype=np.float64)
    ref_flag = df["referral_flag"].to_numpy(dtype=np.int64)
    ref_flag_05 = df["referral_flag_t05"].to_numpy(dtype=np.int64)
    ref_true = (y_true >= 2).astype(int)
    ref_score = probs[:, 2:].sum(axis=1)

    sens_t = float(np.sum((ref_flag == 1) & (ref_true == 1)) / max(np.sum(ref_true == 1), 1))
    spec_t = float(np.sum((ref_flag == 0) & (ref_true == 0)) / max(np.sum(ref_true == 0), 1))
    sens_05 = float(np.sum((ref_flag_05 == 1) & (ref_true == 1)) / max(np.sum(ref_true == 1), 1))
    spec_05 = float(np.sum((ref_flag_05 == 0) & (ref_true == 0)) / max(np.sum(ref_true == 0), 1))
    auroc = float(roc_auc_score(ref_true, ref_score)) if len(np.unique(ref_true)) > 1 else float("nan")

    return {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "ref_sens_t": sens_t,
        "ref_spec_t": spec_t,
        "ref_sens_05": sens_05,
        "ref_spec_05": spec_05,
        "ref_auroc": auroc,
        "ece": compute_ece(probs, y_true),
    }


def save_calibration_plot(entries: List[Tuple[str, pd.DataFrame]], out_path: Path, n_bins: int = 10) -> None:
    plt.figure(figsize=(6.5, 5.5))
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
    for label, df in entries:
        probs = df[["p0", "p1", "p2", "p3", "p4"]].to_numpy()
        y_true = df["true_grade"].to_numpy()
        confs = probs.max(axis=1)
        accs = (probs.argmax(axis=1) == y_true).astype(float)
        bins = np.linspace(0, 1, n_bins + 1)
        xs, ys = [], []
        for i in range(n_bins):
            m = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
            if np.any(m):
                xs.append(float(confs[m].mean()))
                ys.append(float(accs[m].mean()))
        plt.plot(xs, ys, marker="o", lw=2, label=label)
    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Empirical Accuracy")
    plt.title("Pooled 5-Fold Reliability Diagram (Calibrated)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate 5-fold APTOS results with group-bootstrap CIs & McNemar.")
    parser.add_argument("--splits-csv", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["Teacher_ResNet152", "Student_Baseline", "Student_KD"])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits_df = pd.read_csv(args.splits_csv)[["image_id", "dup_group_id"]]
    splits_df["image_id"] = splits_df["image_id"].astype(str)

    # 1. Per-fold Mean & SD from metrics_fold{k}.csv
    fold_dfs = []
    for k in range(5):
        p = args.results_dir / f"metrics_fold{k}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        fold_dfs.append(pd.read_csv(p))
    all_metrics_df = pd.concat(fold_dfs, ignore_index=True)
    all_metrics_df.to_csv(args.results_dir / "metrics_5fold_all.csv", index=False)

    num_cols = [
        "Temp", "Ref_t", "QWK", "Acc", "Macro-F1",
        "Recall_G0", "Recall_G1", "Recall_G2", "Recall_G3", "Recall_G4",
        "Ref-Sens (at t)", "Ref-Spec (at t)", "Ref-Sens (t=0.5)", "Ref-Spec (t=0.5)", "Ref-AUROC", "ECE",
    ]
    summary_rows = []
    for (model_name, stage), grp in all_metrics_df.groupby(["Model", "Stage"], sort=False):
        row = {"Model": model_name, "Stage": stage, "N_Folds": len(grp)}
        for col in num_cols:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 4)
            row[f"{col}_sd"] = round(float(grp[col].std(ddof=1)), 4)
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.results_dir / "metrics_summary.csv", index=False)

    # 2. Load pooled out-of-fold predictions & verify each image appears exactly once
    pooled: Dict[str, pd.DataFrame] = {}
    for model_name in args.models:
        parts = []
        for k in range(5):
            pred_p = args.results_dir / "predictions" / f"{model_name}_fold{k}_APTOS_test_f{k}.csv"
            if not pred_p.exists():
                raise FileNotFoundError(f"Missing OOF prediction file: {pred_p}")
            parts.append(pd.read_csv(pred_p))
        df_m = pd.concat(parts, ignore_index=True)
        df_m["image_id"] = df_m["image_id"].astype(str)
        assert len(df_m) == len(splits_df), f"{model_name}: expected {len(splits_df)} OOF rows, got {len(df_m)}"
        assert set(df_m["image_id"]) == set(splits_df["image_id"]), f"{model_name}: image_id mismatch"
        df_m = df_m.merge(splits_df, on="image_id", how="left")
        df_m = df_m.sort_values("image_id").reset_index(drop=True)
        pooled[model_name] = df_m

        # Pooled confusion matrix (300 dpi)
        cm = confusion_matrix(df_m["true_grade"], df_m["predicted_grade"], labels=[0, 1, 2, 3, 4])
        plt.figure(figsize=(6.5, 5.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[f"G{i}" for i in range(5)], yticklabels=[f"G{i}" for i in range(5)])
        plt.xlabel("Predicted Grade")
        plt.ylabel("True Grade")
        plt.title(f"{model_name} — Pooled 5-Fold OOF (N={len(df_m)})")
        plt.tight_layout()
        plt.savefig(args.results_dir / f"cm_{model_name}_APTOS_5fold_pooled.png", dpi=300)
        plt.close()

    # Pooled ROC & calibration plots
    plt.figure(figsize=(6.5, 5.5))
    for model_name in args.models:
        df_m = pooled[model_name]
        y_bin = (df_m["true_grade"].to_numpy() >= 2).astype(int)
        y_score = df_m[["p2", "p3", "p4"]].sum(axis=1).to_numpy()
        fpr, tpr, _ = roc_curve(y_bin, y_score)
        plt.plot(fpr, tpr, lw=2, label=f"{model_name} (AUROC = {auc(fpr, tpr):.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title("Pooled 5-Fold Referable DR (Grade >= 2) ROC")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(args.results_dir / "roc_referable_APTOS_5fold_pooled.png", dpi=300)
    plt.close()

    save_calibration_plot([(m, pooled[m]) for m in args.models], args.results_dir / "calibration_APTOS_5fold_pooled.png")

    # 3. Group-cluster bootstrap 95% CIs on pooled OOF predictions
    ref_df = pooled[args.models[0]]
    boot_idx = group_bootstrap_indices(ref_df["dup_group_id"].to_numpy(), n_boot=args.n_boot, seed=args.seed)

    ci_rows = []
    boot_store: Dict[str, Dict[str, np.ndarray]] = {}
    for model_name in args.models:
        df_m = pooled[model_name]
        point = eval_pooled_metrics(df_m)
        samples: Dict[str, List[float]] = {k: [] for k in point}
        for idx in boot_idx:
            m_b = eval_pooled_metrics(df_m.iloc[idx])
            for k, v in m_b.items():
                samples[k].append(v)
        boot_store[model_name] = {k: np.array(v) for k, v in samples.items()}
        for k, pt in point.items():
            arr = boot_store[model_name][k]
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            ci_rows.append({"Model": model_name, "Metric": k, "Pooled": round(pt, 4), "CI_2.5": round(float(lo), 4), "CI_97.5": round(float(hi), 4)})
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(args.results_dir / "pooled_bootstrap_cis.csv", index=False)

    # 4. Paired bootstrap & McNemar: Student_Baseline vs Student_KD
    sig_out: Dict[str, object] = {}
    if "Student_Baseline" in pooled and "Student_KD" in pooled:
        base_df = pooled["Student_Baseline"]
        kd_df = pooled["Student_KD"]
        for metric in ("qwk", "ref_auroc"):
            diffs = boot_store["Student_KD"][metric] - boot_store["Student_Baseline"][metric]
            lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
            p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
            sig_out[f"paired_bootstrap_{metric}"] = {
                "diff_mean": round(float(np.mean(diffs)), 4),
                "ci_95": [round(float(lo), 4), round(float(hi), 4)],
                "p_two_sided": round(min(1.0, p_two), 4),
            }

        y_true = base_df["true_grade"].to_numpy()
        sig_out["mcnemar_5class_accuracy"] = mcnemar_exact_and_chi2(
            (base_df["predicted_grade"].to_numpy() == y_true).astype(int),
            (kd_df["predicted_grade"].to_numpy() == y_true).astype(int),
        )
        ref_true = (y_true >= 2).astype(int)
        sig_out["mcnemar_referral_at_t"] = mcnemar_exact_and_chi2(
            (base_df["referral_flag"].to_numpy() == ref_true).astype(int),
            (kd_df["referral_flag"].to_numpy() == ref_true).astype(int),
        )
        sig_out["mcnemar_referral_at_05"] = mcnemar_exact_and_chi2(
            (base_df["referral_flag_t05"].to_numpy() == ref_true).astype(int),
            (kd_df["referral_flag_t05"].to_numpy() == ref_true).astype(int),
        )

    with open(args.results_dir / "significance_tests.json", "w", encoding="utf-8") as f:
        json.dump(sig_out, f, indent=2)

    print("=== 5-FOLD MEAN +/- SD SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("\n=== POOLED 95% GROUP-BOOTSTRAP CIs ===")
    print(ci_df.to_string(index=False))
    print("\n=== SIGNIFICANCE TESTS (Student_KD vs Student_Baseline) ===")
    print(json.dumps(sig_out, indent=2))


if __name__ == "__main__":
    main()
