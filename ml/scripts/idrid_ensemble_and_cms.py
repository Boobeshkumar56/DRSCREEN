"""IDRiD 5-fold ensemble analysis (averaged probabilities per image), paired bootstrap, ECE, and CMs."""

import argparse
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import compute_ece


def load_ensemble_probs(pred_dir: Path, model_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load and average calibrated p0..p4 across 5 fold models, aligned by exact row index (0..515)."""
    prob_cols = ["p0", "p1", "p2", "p3", "p4"]
    probs_sum = None
    ref_ids = None
    ref_true = None
    for fold in range(5):
        p = pred_dir / f"{model_name}_fold{fold}_IDRiD_ZeroShot.csv"
        df = pd.read_csv(p)
        ids = df["image_id"].astype(str).tolist()
        y_t = df["true_grade"].to_numpy(dtype=np.int64)
        pr = df[prob_cols].to_numpy(dtype=np.float64)
        if ref_ids is None:
            ref_ids, ref_true = ids, y_t
            probs_sum = pr
        else:
            assert ids == ref_ids, f"Row order mismatch in {p}"
            assert np.array_equal(y_t, ref_true), f"Label mismatch in {p}"
            probs_sum += pr
    assert probs_sum is not None and ref_true is not None
    return ref_true, probs_sum / 5.0


def eval_probs(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y_pred = np.argmax(probs, axis=1)
    ref_true = (y_true >= 2).astype(int)
    ref_score = probs[:, 2:].sum(axis=1)
    return {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "ref_auroc": float(roc_auc_score(ref_true, ref_score)),
        "ece": float(compute_ece(probs, y_true)),
    }


def save_cm(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> list[list[int]]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=[f"G{i}" for i in range(5)], yticklabels=[f"G{i}" for i in range(5)])
    plt.xlabel("Predicted Grade")
    plt.ylabel("True Grade")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    return cm.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = ["Teacher_ResNet152", "Student_Baseline", "Student_LogitOnly", "Student_FeatOnly", "Student_KD"]

    ens_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ens_rows = []
    for m in models:
        y_true, probs = load_ensemble_probs(args.pred_dir, m)
        ens_data[m] = (y_true, probs)
        metrics = eval_probs(y_true, probs)
        ens_rows.append({"Model": m, **{k: round(v, 4) for k, v in metrics.items()}})

    ens_df = pd.DataFrame(ens_rows)
    ens_df.to_csv(args.out_dir / "idrid_ensemble_metrics.csv", index=False)

    # Paired bootstrap: Student_KD vs Student_Baseline (resampling N=516 images)
    y_true, p_base = ens_data["Student_Baseline"]
    _, p_kd = ens_data["Student_KD"]
    n = len(y_true)
    rng = np.random.default_rng(args.seed)

    qwk_diffs, auroc_diffs = [], []
    for _ in range(args.n_boot):
        idx = rng.integers(0, n, size=n)
        mb = eval_probs(y_true[idx], p_base[idx])
        mk = eval_probs(y_true[idx], p_kd[idx])
        qwk_diffs.append(mk["qwk"] - mb["qwk"])
        auroc_diffs.append(mk["ref_auroc"] - mb["ref_auroc"])

    qwk_arr, auroc_arr = np.array(qwk_diffs), np.array(auroc_diffs)
    sig = {
        "analysis": "5-fold probability-averaged ensemble on IDRiD (N=516, paired image bootstrap)",
        "n_images": int(n),
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
        "paired_bootstrap_qwk": {
            "baseline_qwk": round(eval_probs(y_true, p_base)["qwk"], 4),
            "kd_qwk": round(eval_probs(y_true, p_kd)["qwk"], 4),
            "diff_mean": round(float(qwk_arr.mean()), 4),
            "ci_95": [round(float(np.percentile(qwk_arr, 2.5)), 4), round(float(np.percentile(qwk_arr, 97.5)), 4)],
            "p_two_sided": round(min(1.0, float(2.0 * min(np.mean(qwk_arr <= 0), np.mean(qwk_arr >= 0)))), 4),
        },
        "paired_bootstrap_ref_auroc": {
            "baseline_auroc": round(eval_probs(y_true, p_base)["ref_auroc"], 4),
            "kd_auroc": round(eval_probs(y_true, p_kd)["ref_auroc"], 4),
            "diff_mean": round(float(auroc_arr.mean()), 4),
            "ci_95": [round(float(np.percentile(auroc_arr, 2.5)), 4), round(float(np.percentile(auroc_arr, 97.5)), 4)],
            "p_two_sided": round(min(1.0, float(2.0 * min(np.mean(auroc_arr <= 0), np.mean(auroc_arr >= 0)))), 4),
        },
    }

    # Confusion matrices for Student_Baseline and Student_KD (ensemble N=516 and pooled N=2580)
    cms = {}
    for m in ("Student_Baseline", "Student_KD"):
        yt, pr = ens_data[m]
        cms[f"{m}_ensemble_516"] = save_cm(
            yt, np.argmax(pr, axis=1), f"{m} — IDRiD 5-Fold Ensemble (N={len(yt)})",
            args.out_dir / f"cm_{m}_IDRiD_ensemble_516.png",
        )
        pooled_parts = [pd.read_csv(args.pred_dir / f"{m}_fold{f}_IDRiD_ZeroShot.csv") for f in range(5)]
        pooled_df = pd.concat(pooled_parts, ignore_index=True)
        cms[f"{m}_pooled_2580"] = save_cm(
            pooled_df["true_grade"].to_numpy(), pooled_df["predicted_grade"].to_numpy(),
            f"{m} — IDRiD 5 Fold Models Pooled (N={len(pooled_df)})",
            args.out_dir / f"cm_{m}_IDRiD_5fold_pooled_fixed.png",
        )
    sig["confusion_matrices"] = cms

    with open(args.out_dir / "idrid_ensemble_analysis.json", "w", encoding="utf-8") as f:
        json.dump(sig, f, indent=2)

    print("=== IDRiD 5-FOLD ENSEMBLE METRICS (N=516, PROB-AVERAGED) ===")
    print(ens_df.to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP (Student_KD vs Student_Baseline, ENSEMBLE) ===")
    print(json.dumps(sig, indent=2))


if __name__ == "__main__":
    main()
