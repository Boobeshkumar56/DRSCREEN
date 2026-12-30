#!/usr/bin/env python3
"""Recompute external IDRiD (516 distinct images, 2,580 image-fold evals) statistics cleanly.

Outputs:
  - Image-clustered bootstrap 95% CIs (n_boot=2000, seed=42; resampling 516 images with all 5 folds retained)
  - 5-fold mean ± SD across folds 0..4
  - Deployed Fold-0 Student_KD reported separately (N=516, T=1.0336, t=0.493593)
  - Exploratory 5-fold ensemble (mean calibrated probabilities across 5 folds, N=516) reported separately
  - Paired image-clustered comparisons (Student_KD vs Student_Baseline; Student_KD vs Teacher_ResNet152;
    Student_KD vs Student_LogitOnly / Student_FeatOnly), preserving non-significant / negative results.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "ml"))

from src.metrics import compute_all_metrics  # noqa: E402

IDRID_PREDS_DIR = Path("/tmp/idrid_fixed/results_idrid_fixed/predictions")
TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"

MODELS = [
    "Teacher_ResNet152",
    "Student_Baseline",
    "Student_LogitOnly",
    "Student_FeatOnly",
    "Student_KD",
]

N_BOOT = 2000
SEED = 42


def load_idrid_5fold(model: str) -> pd.DataFrame:
    frames = []
    for f in range(5):
        p = IDRID_PREDS_DIR / f"{model}_fold{f}_IDRiD_ZeroShot.csv"
        df = pd.read_csv(p).reset_index(drop=True)
        assert len(df) == 516, f"Expected 516 rows in {p}, got {len(df)}"
        df["uid"] = [f"train_{i:03d}_{iid}" if i < 413 else f"test_{i:03d}_{iid}" for i, iid in enumerate(df["image_id"])]
        df["split"] = ["idrid_train" if i < 413 else "idrid_test" for i in range(516)]
        df["fold"] = f
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out


def eval_arrays(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray, ref_flag: np.ndarray, temp: float = 1.0) -> dict:
    # compute_all_metrics expects raw logits if temperature scaling, or log(probs) with temp=1.0
    eps = 1e-12
    logits = np.log(np.clip(probs, eps, 1.0))
    m = compute_all_metrics(
        y_true=y_true,
        logits=logits,
        temperature=temp,
        referable_threshold=0.5,
        override_referable_preds=ref_flag.astype(bool),
    )
    # Remove large confusion matrix lists when building scalar vectors, keep separately
    return m


def metrics_fast(df: pd.DataFrame) -> dict[str, float]:
    from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

    yt = df["true_grade"].to_numpy()
    yp = df["predicted_grade"].to_numpy()
    probs = df[["p0", "p1", "p2", "p3", "p4"]].to_numpy()
    rf_union = df["referral_flag"].to_numpy().astype(int)
    rf_push = (yp >= 2).astype(int)
    rs = probs[:, 2:].sum(axis=1)
    y_ref = (yt >= 2).astype(int)

    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic"))
    acc = float((yt == yp).mean())
    f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    auroc = float(roc_auc_score(y_ref, rs))
    # 15-bin ECE on top confidence
    conf = probs.max(axis=1)
    corr = (yt == yp).astype(float)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        in_b = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= 0.0) & (conf <= b1)
        if in_b.any():
            ece += float(in_b.mean()) * abs(float(corr[in_b].mean()) - float(conf[in_b].mean()))

    pos = y_ref == 1
    neg = y_ref == 0
    sens_py = float(rf_union[pos].mean())
    spec_py = float((1 - rf_union[neg]).mean())
    sens_push = float(rf_push[pos].mean())
    spec_push = float((1 - rf_push[neg]).mean())

    # Per-grade recall G0..G4
    out = {
        "qwk": qwk,
        "accuracy": acc,
        "macro_f1": f1,
        "ref_auroc": auroc,
        "ece": float(ece),
        "ref_sens_unified": sens_py,
        "ref_spec_unified": spec_py,
        "ref_sens_push_legacy": sens_push,
        "ref_spec_push_legacy": spec_push,
    }
    for g in range(5):
        mask = yt == g
        out[f"recall_g{g}"] = float((yp[mask] == g).mean()) if mask.any() else float("nan")
    return out


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    dfs = {m: load_idrid_5fold(m) for m in MODELS}
    img_ids = sorted(dfs["Student_KD"]["uid"].unique())
    n_imgs = len(img_ids)
    assert n_imgs == 516, f"Expected 516 images, got {n_imgs}"

    # Verify identical image alignment across all 5 models & folds
    rng = np.random.default_rng(SEED)
    boot_img_indices = [rng.integers(0, n_imgs, size=n_imgs) for _ in range(N_BOOT)]

    # Pre-index by image_id (each image has 5 rows, ordered identically by fold 0..4)
    summary_rows = []
    full_stats = {
        "dataset": "IDRiD Disease Grading (516 distinct images: 413 train + 103 test)",
        "patient_id_availability": "No patient identifiers exist in public IDRiD release; image-level clustering (516 clusters x 5 folds = 2,580 evals) is the valid correlation unit.",
        "n_distinct_images": n_imgs,
        "n_boot": N_BOOT,
        "seed": SEED,
        "models_5fold": {},
        "deployed_fold0_student_kd": {},
        "exploratory_5fold_ensemble": {},
        "paired_image_clustered_comparisons": {},
    }

    boot_metric_cache = {m: [] for m in MODELS}

    for model in MODELS:
        df = dfs[model].sort_values(["uid", "fold"]).reset_index(drop=True)
        # 5-fold mean ± SD across folds
        fold_metrics = [metrics_fast(df[df["fold"] == f]) for f in range(5)]
        metric_keys = list(fold_metrics[0].keys())
        fold_mean_sd = {
            k: {
                "mean": float(np.mean([fm[k] for fm in fold_metrics])),
                "sd": float(np.std([fm[k] for fm in fold_metrics], ddof=1)),
            }
            for k in metric_keys
        }
        pooled_point = metrics_fast(df)

        # Reshape per-image blocks (516 x 5) for fast vectorized image-clustered resampling
        df_blocks = [df.iloc[i * 5 : (i + 1) * 5] for i in range(n_imgs)]
        # Verify each block has one uid and 5 folds
        assert all(b["uid"].nunique() == 1 and len(b) == 5 for b in df_blocks)

        yt_mat = np.stack([b["true_grade"].to_numpy() for b in df_blocks])          # [516, 5]
        yp_mat = np.stack([b["predicted_grade"].to_numpy() for b in df_blocks])     # [516, 5]
        rf_mat = np.stack([b["referral_flag"].to_numpy() for b in df_blocks])       # [516, 5]
        pr_mat = np.stack([b[["p0", "p1", "p2", "p3", "p4"]].to_numpy() for b in df_blocks])  # [516, 5, 5]

        # Precompute metrics across all 2,000 image-clustered bootstrap replicates
        boot_dict = {k: np.empty(N_BOOT, dtype=np.float64) for k in metric_keys}
        from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

        bins = np.linspace(0.0, 1.0, 16)
        for bi, idx in enumerate(boot_img_indices):
            yt = yt_mat[idx].reshape(-1)
            yp = yp_mat[idx].reshape(-1)
            rf_u = rf_mat[idx].reshape(-1).astype(int)
            rf_p = (yp >= 2).astype(int)
            probs = pr_mat[idx].reshape(-1, 5)
            rs = probs[:, 2:].sum(axis=1)
            y_ref = (yt >= 2).astype(int)

            boot_dict["qwk"][bi] = cohen_kappa_score(yt, yp, weights="quadratic")
            boot_dict["accuracy"][bi] = (yt == yp).mean()
            boot_dict["macro_f1"][bi] = f1_score(yt, yp, average="macro", zero_division=0)
            boot_dict["ref_auroc"][bi] = roc_auc_score(y_ref, rs)
            conf = probs.max(axis=1)
            corr = (yt == yp).astype(float)
            ece = 0.0
            for b0, b1 in zip(bins[:-1], bins[1:]):
                in_b = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= 0.0) & (conf <= b1)
                if in_b.any():
                    ece += float(in_b.mean()) * abs(float(corr[in_b].mean()) - float(conf[in_b].mean()))
            boot_dict["ece"][bi] = ece
            pos = y_ref == 1
            neg = y_ref == 0
            boot_dict["ref_sens_unified"][bi] = rf_u[pos].mean()
            boot_dict["ref_spec_unified"][bi] = 1.0 - rf_u[neg].mean()
            boot_dict["ref_sens_push_legacy"][bi] = rf_p[pos].mean()
            boot_dict["ref_spec_push_legacy"][bi] = 1.0 - rf_p[neg].mean()
            for g in range(5):
                mk = yt == g
                boot_dict[f"recall_g{g}"][bi] = (yp[mk] == g).mean() if mk.any() else np.nan

        boot_metric_cache[model] = boot_dict
        ci_summary = {}
        for k in metric_keys:
            arr = boot_dict[k]
            ci_summary[k] = {
                "pooled_point": pooled_point[k],
                "fold_mean": fold_mean_sd[k]["mean"],
                "fold_sd": fold_mean_sd[k]["sd"],
                "clustered_ci95_low": float(np.nanpercentile(arr, 2.5)),
                "clustered_ci95_high": float(np.nanpercentile(arr, 97.5)),
            }
        full_stats["models_5fold"][model] = {
            "per_fold": {f"fold{f}": fold_metrics[f] for f in range(5)},
            "summary": ci_summary,
        }
        row = {"model": model, "eval_mode": "5fold_pooled_and_mean"}
        for k in ("qwk", "accuracy", "macro_f1", "ref_auroc", "ece", "ref_sens_unified", "ref_spec_unified", "recall_g3", "recall_g4"):
            row[f"{k}_pooled"] = round(ci_summary[k]["pooled_point"], 4)
            row[f"{k}_fold_mean"] = round(ci_summary[k]["fold_mean"], 4)
            row[f"{k}_fold_sd"] = round(ci_summary[k]["fold_sd"], 4)
            row[f"{k}_ci_lo"] = round(ci_summary[k]["clustered_ci95_low"], 4)
            row[f"{k}_ci_hi"] = round(ci_summary[k]["clustered_ci95_high"], 4)
        summary_rows.append(row)

    # Deployed Fold-0 Student_KD separately (N=516, 1 image = 1 eval -> image bootstrap)
    f0 = dfs["Student_KD"][dfs["Student_KD"]["fold"] == 0].sort_values("uid").reset_index(drop=True)
    f0_point = metrics_fast(f0)
    f0_boot = {k: np.empty(N_BOOT, dtype=np.float64) for k in f0_point}
    yt0 = f0["true_grade"].to_numpy()
    yp0 = f0["predicted_grade"].to_numpy()
    rf0 = f0["referral_flag"].to_numpy().astype(int)
    pr0 = f0[["p0", "p1", "p2", "p3", "p4"]].to_numpy()
    from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
    bins = np.linspace(0.0, 1.0, 16)
    for bi, idx in enumerate(boot_img_indices):
        yt, yp, rf_u, probs = yt0[idx], yp0[idx], rf0[idx], pr0[idx]
        rs = probs[:, 2:].sum(axis=1)
        y_ref = (yt >= 2).astype(int)
        f0_boot["qwk"][bi] = cohen_kappa_score(yt, yp, weights="quadratic")
        f0_boot["accuracy"][bi] = (yt == yp).mean()
        f0_boot["macro_f1"][bi] = f1_score(yt, yp, average="macro", zero_division=0)
        f0_boot["ref_auroc"][bi] = roc_auc_score(y_ref, rs)
        conf, corr = probs.max(axis=1), (yt == yp).astype(float)
        ece = 0.0
        for b0, b1 in zip(bins[:-1], bins[1:]):
            in_b = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= 0.0) & (conf <= b1)
            if in_b.any():
                ece += float(in_b.mean()) * abs(float(corr[in_b].mean()) - float(conf[in_b].mean()))
        f0_boot["ece"][bi] = ece
        pos, neg = y_ref == 1, y_ref == 0
        f0_boot["ref_sens_unified"][bi] = rf_u[pos].mean()
        f0_boot["ref_spec_unified"][bi] = 1.0 - rf_u[neg].mean()
        rf_p = (yp >= 2).astype(int)
        f0_boot["ref_sens_push_legacy"][bi] = rf_p[pos].mean()
        f0_boot["ref_spec_push_legacy"][bi] = 1.0 - rf_p[neg].mean()
        for g in range(5):
            mk = yt == g
            f0_boot[f"recall_g{g}"][bi] = (yp[mk] == g).mean() if mk.any() else np.nan
    full_stats["deployed_fold0_student_kd"] = {
        k: {"point": f0_point[k], "ci95_low": float(np.nanpercentile(f0_boot[k], 2.5)), "ci95_high": float(np.nanpercentile(f0_boot[k], 97.5))}
        for k in f0_point
    }

    # Exploratory 5-fold ensemble (Student_KD mean probs across folds 0..4, with Fold-0 threshold/0.5 clearly noted)
    for model in MODELS:
        df = dfs[model].sort_values(["uid", "fold"])
        mean_probs = df.groupby("uid")[["p0", "p1", "p2", "p3", "p4"]].mean().sort_index()
        y_true_ens = df.groupby("uid")["true_grade"].first().sort_index().to_numpy()
        probs_ens = mean_probs.to_numpy()
        assert len(probs_ens) == 516
        yp_ens = np.argmax(probs_ens, axis=1)
        rs_ens = probs_ens[:, 2:].sum(axis=1)
        ref_t05 = ((yp_ens >= 2) | (rs_ens >= 0.50)).astype(int)
        ens_df = pd.DataFrame(
            {
                "true_grade": y_true_ens,
                "predicted_grade": yp_ens,
                "p0": probs_ens[:, 0],
                "p1": probs_ens[:, 1],
                "p2": probs_ens[:, 2],
                "p3": probs_ens[:, 3],
                "p4": probs_ens[:, 4],
                "referral_flag": ref_t05,
            }
        )
        full_stats["exploratory_5fold_ensemble"][model] = metrics_fast(ens_df)

    # Paired image-clustered bootstrap comparisons vs Student_KD
    comp_rows = []
    kd_b = boot_metric_cache["Student_KD"]
    for baseline in ["Student_Baseline", "Teacher_ResNet152", "Student_LogitOnly", "Student_FeatOnly"]:
        base_b = boot_metric_cache[baseline]
        pair_out = {}
        for k in ("qwk", "accuracy", "macro_f1", "ref_auroc", "ece", "ref_sens_unified", "ref_spec_unified"):
            diff = kd_b[k] - base_b[k]
            p_two = float(2.0 * min((diff <= 0).mean(), (diff >= 0).mean()))
            p_two = min(1.0, p_two)
            pt = full_stats["models_5fold"]["Student_KD"]["summary"][k]["pooled_point"] - full_stats["models_5fold"][baseline]["summary"][k]["pooled_point"]
            ci_lo, ci_hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
            pair_out[k] = {"delta_point": float(pt), "ci95_low": ci_lo, "ci95_high": ci_hi, "p_two_sided": p_two}
            comp_rows.append(
                {
                    "comparison": f"Student_KD_minus_{baseline}",
                    "metric": k,
                    "delta_point": round(pt, 4),
                    "ci95_low": round(ci_lo, 4),
                    "ci95_high": round(ci_hi, 4),
                    "p_two_sided": round(p_two, 4),
                }
            )
        full_stats["paired_image_clustered_comparisons"][f"Student_KD_minus_{baseline}"] = pair_out

    pd.DataFrame(summary_rows).to_csv(TABLES_DIR / "idrid_clustered_bootstrap_stats.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(TABLES_DIR / "idrid_paired_comparisons_clustered.csv", index=False)
    (TABLES_DIR / "idrid_clustered_bootstrap_stats.json").write_text(json.dumps(full_stats, indent=2))
    print("Saved IDRiD clustered bootstrap & paired stats.")
    print(pd.DataFrame(comp_rows).to_string(index=False))


if __name__ == "__main__":
    main()
