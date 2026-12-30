#!/usr/bin/env python3
"""Verify APTOS 2019 (3,662 images across 5 outer folds) metrics & paired comparisons from raw CSVs.

Recomputes:
  - Per-fold metrics (folds 0..4), 5-fold mean ± SD
  - Out-of-fold (OOF) pooled 3,662-image point estimates + image-level bootstrap 95% CIs (n_boot=2000, seed=42)
  - Fold-0 deployed Student_KD separately (N=733)
  - Paired OOF bootstrap comparisons + McNemar exact tests (5-class accuracy and referable DR unified rule)
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"

PRED_DIRS = {
    "Teacher_ResNet152": REPO_ROOT / "paper_package" / "fold0_release" / "aptos_results" / "predictions",
    "Student_Baseline": REPO_ROOT / "paper_package" / "fold0_release" / "aptos_results" / "predictions",
    "Student_LogitOnly": REPO_ROOT / "paper_package" / "fold0_release" / "ablations_aptos_results" / "predictions",
    "Student_FeatOnly": REPO_ROOT / "paper_package" / "fold0_release" / "ablations_aptos_results" / "predictions",
    "Student_KD": REPO_ROOT / "paper_package" / "fold0_release" / "aptos_results" / "predictions",
}

N_BOOT = 2000
SEED = 42


def load_aptos_oof(model: str) -> pd.DataFrame:
    frames = []
    for f in range(5):
        p = PRED_DIRS[model] / f"{model}_fold{f}_APTOS_test_f{f}.csv"
        d = pd.read_csv(p)
        d["fold"] = f
        frames.append(d)
    out = pd.concat(frames, ignore_index=True).sort_values("image_id").reset_index(drop=True)
    assert len(out) == 3662 and out["image_id"].nunique() == 3662
    return out


def calc_metrics(yt: np.ndarray, yp: np.ndarray, probs: np.ndarray, rf_u: np.ndarray) -> dict[str, float]:
    rs = probs[:, 2:].sum(axis=1)
    y_ref = (yt >= 2).astype(int)
    rf_p = (yp >= 2).astype(int)
    conf = probs.max(axis=1)
    corr = (yt == yp).astype(float)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        in_b = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= 0.0) & (conf <= b1)
        if in_b.any():
            ece += float(in_b.mean()) * abs(float(corr[in_b].mean()) - float(conf[in_b].mean()))
    pos, neg = y_ref == 1, y_ref == 0
    out = {
        "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic")),
        "accuracy": float((yt == yp).mean()),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "ref_auroc": float(roc_auc_score(y_ref, rs)),
        "ece": float(ece),
        "ref_sens_unified": float(rf_u[pos].mean()),
        "ref_spec_unified": float(1.0 - rf_u[neg].mean()),
        "ref_sens_push_legacy": float(rf_p[pos].mean()),
        "ref_spec_push_legacy": float(1.0 - rf_p[neg].mean()),
    }
    for g in range(5):
        mk = yt == g
        out[f"recall_g{g}"] = float((yp[mk] == g).mean()) if mk.any() else float("nan")
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))))


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    dfs = {m: load_aptos_oof(m) for m in PRED_DIRS}
    base_ids = dfs["Student_KD"]["image_id"]
    for m, d in dfs.items():
        assert (d["image_id"] == base_ids).all(), f"Alignment mismatch on {m}"

    n = len(base_ids)
    rng = np.random.default_rng(SEED)
    boot_idx = [rng.integers(0, n, size=n) for _ in range(N_BOOT)]

    out = {"dataset": "APTOS 2019 (3,662 unique images across 5 outer test folds)", "n": n, "n_boot": N_BOOT, "seed": SEED, "models": {}, "paired_comparisons": {}}
    boot_cache = {}
    bins = np.linspace(0.0, 1.0, 16)

    for m, df in dfs.items():
        fold_ms = [
            calc_metrics(
                df.loc[df["fold"] == f, "true_grade"].to_numpy(),
                df.loc[df["fold"] == f, "predicted_grade"].to_numpy(),
                df.loc[df["fold"] == f, ["p0", "p1", "p2", "p3", "p4"]].to_numpy(),
                df.loc[df["fold"] == f, "referral_flag"].to_numpy().astype(int),
            )
            for f in range(5)
        ]
        keys = list(fold_ms[0].keys())
        yt = df["true_grade"].to_numpy()
        yp = df["predicted_grade"].to_numpy()
        probs = df[["p0", "p1", "p2", "p3", "p4"]].to_numpy()
        rf_u = df["referral_flag"].to_numpy().astype(int)
        oof_point = calc_metrics(yt, yp, probs, rf_u)

        bdict = {k: np.empty(N_BOOT, dtype=np.float64) for k in keys}
        for bi, idx in enumerate(boot_idx):
            bdict["qwk"][bi] = cohen_kappa_score(yt[idx], yp[idx], weights="quadratic")
            bdict["accuracy"][bi] = (yt[idx] == yp[idx]).mean()
            bdict["macro_f1"][bi] = f1_score(yt[idx], yp[idx], average="macro", zero_division=0)
            y_ref_b = (yt[idx] >= 2).astype(int)
            bdict["ref_auroc"][bi] = roc_auc_score(y_ref_b, probs[idx, 2:].sum(axis=1))
            conf, corr = probs[idx].max(axis=1), (yt[idx] == yp[idx]).astype(float)
            ece = 0.0
            for b0, b1 in zip(bins[:-1], bins[1:]):
                in_b = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= 0.0) & (conf <= b1)
                if in_b.any():
                    ece += float(in_b.mean()) * abs(float(corr[in_b].mean()) - float(conf[in_b].mean()))
            bdict["ece"][bi] = ece
            pos, neg = y_ref_b == 1, y_ref_b == 0
            rf_ub = rf_u[idx]
            rf_pb = (yp[idx] >= 2).astype(int)
            bdict["ref_sens_unified"][bi] = rf_ub[pos].mean()
            bdict["ref_spec_unified"][bi] = 1.0 - rf_ub[neg].mean()
            bdict["ref_sens_push_legacy"][bi] = rf_pb[pos].mean()
            bdict["ref_spec_push_legacy"][bi] = 1.0 - rf_pb[neg].mean()
            for g in range(5):
                mk = yt[idx] == g
                bdict[f"recall_g{g}"][bi] = (yp[idx][mk] == g).mean() if mk.any() else np.nan

        boot_cache[m] = bdict
        summary = {}
        for k in keys:
            vals = [fm[k] for fm in fold_ms]
            summary[k] = {
                "oof_point": oof_point[k],
                "fold_mean": float(np.mean(vals)),
                "fold_sd": float(np.std(vals, ddof=1)),
                "ci95_low": float(np.nanpercentile(bdict[k], 2.5)),
                "ci95_high": float(np.nanpercentile(bdict[k], 97.5)),
            }
        out["models"][m] = {"per_fold": {f"fold{f}": fold_ms[f] for f in range(5)}, "summary": summary}

    # Paired comparisons vs Student_KD
    comp_rows = []
    kd_b = boot_cache["Student_KD"]
    kd_df = dfs["Student_KD"]
    kd_acc_ok = (kd_df["true_grade"] == kd_df["predicted_grade"]).to_numpy()
    kd_ref_ok = ((kd_df["true_grade"] >= 2).astype(int) == kd_df["referral_flag"]).to_numpy()

    for base in ["Student_Baseline", "Teacher_ResNet152", "Student_LogitOnly", "Student_FeatOnly"]:
        base_b = boot_cache[base]
        bdf = dfs[base]
        b_acc_ok = (bdf["true_grade"] == bdf["predicted_grade"]).to_numpy()
        b_ref_ok = ((bdf["true_grade"] >= 2).astype(int) == bdf["referral_flag"]).to_numpy()
        mcn_acc = mcnemar_exact(int((kd_acc_ok & ~b_acc_ok).sum()), int((~kd_acc_ok & b_acc_ok).sum()))
        mcn_ref = mcnemar_exact(int((kd_ref_ok & ~b_ref_ok).sum()), int((~kd_ref_ok & b_ref_ok).sum()))
        pair = {"mcnemar_acc_p": mcn_acc, "mcnemar_ref_p": mcn_ref, "metrics": {}}
        for k in ("qwk", "accuracy", "macro_f1", "ref_auroc", "ece", "ref_sens_unified", "ref_spec_unified"):
            diff = kd_b[k] - base_b[k]
            p_two = float(min(1.0, 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())))
            pt = out["models"]["Student_KD"]["summary"][k]["oof_point"] - out["models"][base]["summary"][k]["oof_point"]
            lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
            pair["metrics"][k] = {"delta_point": pt, "ci95_low": lo, "ci95_high": hi, "p_two_sided": p_two}
            comp_rows.append({"comparison": f"Student_KD_minus_{base}", "metric": k, "delta_point": round(pt, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4), "p_two_sided": round(p_two, 4)})
        out["paired_comparisons"][f"Student_KD_minus_{base}"] = pair

    (TABLES_DIR / "aptos_verified_stats.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(comp_rows).to_csv(TABLES_DIR / "aptos_paired_comparisons.csv", index=False)
    print(pd.DataFrame(comp_rows).to_string(index=False))


if __name__ == "__main__":
    main()
