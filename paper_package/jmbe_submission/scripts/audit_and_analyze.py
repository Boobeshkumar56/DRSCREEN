#!/usr/bin/env python3
"""JMBE Tasks 1, 2, and 3: Reproducibility audit, referral-rule comparison, and external IDRiD error analysis."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml"))
from src.metrics import compute_ece

OUT_DIR = ROOT / "paper_package" / "jmbe_submission"
TABLES_DIR = OUT_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

APTOS_PRED_MAIN = ROOT / "paper_package" / "fold0_release" / "aptos_results" / "predictions"
APTOS_PRED_ABL = ROOT / "paper_package" / "fold0_release" / "ablations_aptos_results" / "predictions"
IDRID_FIXED_DIR = Path("/tmp/idrid_fixed/results_idrid_fixed")
IDRID_PRED_DIR = IDRID_FIXED_DIR / "predictions"

MODELS = ["Teacher_ResNet152", "Student_Baseline", "Student_LogitOnly", "Student_FeatOnly", "Student_KD"]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def load_calibrated_thresholds() -> dict[tuple[str, int], dict]:
    main_df = pd.read_csv(ROOT / "paper_package" / "fold0_release" / "aptos_results" / "metrics_5fold_all.csv")
    abl_df = pd.read_csv(ROOT / "paper_package" / "fold0_release" / "ablations_aptos_results" / "metrics_5fold_all.csv")
    both = pd.concat([main_df, abl_df], ignore_index=True)
    cal = both[both["Stage"] == "calibrated"]
    out = {}
    for _, row in cal.iterrows():
        out[(str(row["Model"]), int(row["Fold"]))] = {
            "temp": float(row["Temp"]),
            "ref_t": float(row["Ref_t"]),
            "cal_095": bool(row["Cal_095_Achieved"]),
        }
    return out


def eval_binary_rule(y_true_bin: np.ndarray, flag: np.ndarray) -> dict:
    tp = int(np.sum((flag == 1) & (y_true_bin == 1)))
    fp = int(np.sum((flag == 1) & (y_true_bin == 0)))
    fn = int(np.sum((flag == 0) & (y_true_bin == 1)))
    tn = int(np.sum((flag == 0) & (y_true_bin == 0)))
    sens, s_lo, s_hi = wilson_ci(tp, tp + fn)
    spec, sp_lo, sp_hi = wilson_ci(tn, tn + fp)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    return {
        "n": int(len(y_true_bin)),
        "pos": int(tp + fn),
        "neg": int(tn + fp),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": round(sens, 4),
        "sens_ci_lo": round(s_lo, 4),
        "sens_ci_hi": round(s_hi, 4),
        "specificity": round(spec, 4),
        "spec_ci_lo": round(sp_lo, 4),
        "spec_ci_hi": round(sp_hi, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
    }


def task2_referral_comparison(thresholds: dict[tuple[str, int], dict]) -> tuple[pd.DataFrame, dict]:
    rows = []
    checks = {"csv_flag_mismatches": 0, "total_rows_checked": 0}

    for dataset, pred_root in [("APTOS", "aptos"), ("IDRiD", "idrid")]:
        pooled_by_model: dict[str, list[pd.DataFrame]] = {m: [] for m in MODELS}

        for m in MODELS:
            for fold in range(5):
                if dataset == "APTOS":
                    pdir = APTOS_PRED_MAIN if m in ("Teacher_ResNet152", "Student_Baseline", "Student_KD") else APTOS_PRED_ABL
                    csv_path = pdir / f"{m}_fold{fold}_APTOS_test_f{fold}.csv"
                else:
                    csv_path = IDRID_PRED_DIR / f"{m}_fold{fold}_IDRiD_ZeroShot.csv"

                df = pd.read_csv(csv_path)
                t_val = thresholds[(m, fold)]["ref_t"]
                temp_val = thresholds[(m, fold)]["temp"]
                probs = df[["p0", "p1", "p2", "p3", "p4"]].to_numpy(dtype=np.float64)
                y_true = df["true_grade"].to_numpy(dtype=np.int64)
                y_bin = (y_true >= 2).astype(np.int64)
                pred_grade = df["predicted_grade"].to_numpy(dtype=np.int64)
                ref_score = probs[:, 2:].sum(axis=1)

                flag_py = ((pred_grade >= 2) | (ref_score >= t_val)).astype(np.int64)
                flag_pwa = (ref_score >= t_val).astype(np.int64)
                flag_push = (pred_grade >= 2).astype(np.int64)

                # Verify exact match with CSV referral_flag
                checks["total_rows_checked"] += len(df)
                mismatches = int(np.sum(flag_py != df["referral_flag"].to_numpy(dtype=np.int64)))
                checks["csv_flag_mismatches"] += mismatches

                df_aug = df.copy()
                df_aug["fold"] = fold
                df_aug["ref_t"] = t_val
                df_aug["temp"] = temp_val
                df_aug["flag_py"] = flag_py
                df_aug["flag_pwa"] = flag_pwa
                df_aug["flag_push"] = flag_push
                pooled_by_model[m].append(df_aug)

                disc_py_vs_pwa = int(np.sum(flag_py != flag_pwa))
                disc_py_vs_push = int(np.sum(flag_py != flag_push))
                disc_pwa_vs_push = int(np.sum(flag_pwa != flag_push))
                # Specifically cases where PWA says referable (sum >= t) AND argmax < 2 (no Web Push)
                pwa_yes_push_no = int(np.sum((flag_pwa == 1) & (flag_push == 0)))
                pwa_no_push_yes = int(np.sum((flag_pwa == 0) & (flag_push == 1)))

                for rule_name, fl in [
                    ("Python_Union (argmax>=2 OR sum>=t)", flag_py),
                    ("PWA_Threshold (sum>=t)", flag_pwa),
                    ("Backend_Push (argmax>=2)", flag_push),
                ]:
                    met = eval_binary_rule(y_bin, fl)
                    rows.append({
                        "dataset": dataset,
                        "scope": f"fold{fold}",
                        "model": m,
                        "rule": rule_name,
                        "threshold_t": round(t_val, 6),
                        "temperature_T": round(temp_val, 4),
                        **met,
                        "discordant_py_vs_pwa": disc_py_vs_pwa,
                        "discordant_py_vs_push": disc_py_vs_push,
                        "discordant_pwa_vs_push": disc_pwa_vs_push,
                        "pwa_referable_push_silent": pwa_yes_push_no,
                        "pwa_nonref_push_sent": pwa_no_push_yes,
                    })

            # Pooled across all 5 folds for each model
            pdf_all = pd.concat(pooled_by_model[m], ignore_index=True)
            y_bin_all = (pdf_all["true_grade"].to_numpy(dtype=np.int64) >= 2).astype(np.int64)
            f_py_all = pdf_all["flag_py"].to_numpy(dtype=np.int64)
            f_pwa_all = pdf_all["flag_pwa"].to_numpy(dtype=np.int64)
            f_push_all = pdf_all["flag_push"].to_numpy(dtype=np.int64)
            disc_pp = int(np.sum(f_py_all != f_pwa_all))
            disc_pyp = int(np.sum(f_py_all != f_push_all))
            disc_pwp = int(np.sum(f_pwa_all != f_push_all))
            pwa_yes_push_no = int(np.sum((f_pwa_all == 1) & (f_push_all == 0)))
            pwa_no_push_yes = int(np.sum((f_pwa_all == 0) & (f_push_all == 1)))

            for rule_name, fl in [
                ("Python_Union (argmax>=2 OR sum>=t)", f_py_all),
                ("PWA_Threshold (sum>=t)", f_pwa_all),
                ("Backend_Push (argmax>=2)", f_push_all),
            ]:
                met = eval_binary_rule(y_bin_all, fl)
                rows.append({
                    "dataset": dataset,
                    "scope": "5fold_pooled" if dataset == "APTOS" else "5fold_pooled_2580",
                    "model": m,
                    "rule": rule_name,
                    "threshold_t": "fold_specific",
                    "temperature_T": "fold_specific",
                    **met,
                    "discordant_py_vs_pwa": disc_pp,
                    "discordant_py_vs_push": disc_pyp,
                    "discordant_pwa_vs_push": disc_pwp,
                    "pwa_referable_push_silent": pwa_yes_push_no,
                    "pwa_nonref_push_sent": pwa_no_push_yes,
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "referral_rule_comparison.csv", index=False)
    out_df.to_csv(TABLES_DIR / "referral_rule_comparison.csv", index=False)
    return out_df, checks


def task3_external_error_analysis() -> dict:
    summary = {"models": {}, "representative_examples_kd_f0": {}, "calibration_10bin": {}, "calibration_15bin": {}}

    ensemble_probs = {}
    y_true_ref = None

    for m in MODELS:
        dfs = [pd.read_csv(IDRID_PRED_DIR / f"{m}_fold{f}_IDRiD_ZeroShot.csv") for f in range(5)]
        if y_true_ref is None:
            y_true_ref = dfs[0]["true_grade"].to_numpy(dtype=np.int64)
        pooled = pd.concat(dfs, ignore_index=True)
        yt_p = pooled["true_grade"].to_numpy(dtype=np.int64)
        yp_p = pooled["predicted_grade"].to_numpy(dtype=np.int64)
        pr_p = pooled[["p0", "p1", "p2", "p3", "p4"]].to_numpy(dtype=np.float64)

        # Save 5-fold pooled CM CSV
        cm_pooled = confusion_matrix(yt_p, yp_p, labels=[0, 1, 2, 3, 4])
        pd.DataFrame(cm_pooled, index=[f"True_G{i}" for i in range(5)], columns=[f"Pred_G{i}" for i in range(5)]).to_csv(
            TABLES_DIR / f"idrid_cm_{m}_5fold_pooled_2580.csv"
        )

        # Ensemble probabilities & CM
        pr_ens = np.mean([d[["p0", "p1", "p2", "p3", "p4"]].to_numpy(dtype=np.float64) for d in dfs], axis=0)
        yp_ens = np.argmax(pr_ens, axis=1)
        ensemble_probs[m] = pr_ens
        cm_ens = confusion_matrix(y_true_ref, yp_ens, labels=[0, 1, 2, 3, 4])
        pd.DataFrame(cm_ens, index=[f"True_G{i}" for i in range(5)], columns=[f"Pred_G{i}" for i in range(5)]).to_csv(
            TABLES_DIR / f"idrid_cm_{m}_ensemble_516.csv"
        )

        # Severe (G3) & PDR (G4) undergrading
        def undergrading_stats(cm: np.ndarray) -> dict:
            g3_tot = int(cm[3].sum())
            g4_tot = int(cm[4].sum())
            g0_tot = int(cm[0].sum())
            return {
                "g0_tot": g0_tot,
                "g0_to_g1": int(cm[0, 1]),
                "g0_to_g2_4": int(cm[0, 2:].sum()),
                "g3_tot": g3_tot,
                "g3_dist": [int(x) for x in cm[3]],
                "g3_undergraded_any": int(cm[3, :3].sum()),
                "g3_undergraded_nonref": int(cm[3, :2].sum()),
                "g3_undergraded_to_g2": int(cm[3, 2]),
                "g4_tot": g4_tot,
                "g4_dist": [int(x) for x in cm[4]],
                "g4_undergraded_any": int(cm[4, :4].sum()),
                "g4_undergraded_nonref": int(cm[4, :2].sum()),
                "g4_undergraded_to_g2": int(cm[4, 2]),
                "g4_undergraded_to_g3": int(cm[4, 3]),
            }

        # Confidence stats (pooled single-model vs ensemble)
        def conf_stats(yt: np.ndarray, yp: np.ndarray, pr: np.ndarray) -> dict:
            confs = pr.max(axis=1)
            correct = yp == yt
            ece_15 = compute_ece(pr, yt, n_bins=15)
            high_conf_mask = confs >= 0.80
            high_conf_err = int(np.sum(high_conf_mask & (~correct)))
            return {
                "ece_15bin": round(float(ece_15), 4),
                "mean_conf_all": round(float(confs.mean()), 4),
                "mean_conf_correct": round(float(confs[correct].mean()), 4),
                "mean_conf_wrong": round(float(confs[~correct].mean()), 4),
                "n_conf_ge_080": int(np.sum(high_conf_mask)),
                "n_conf_ge_080_wrong": high_conf_err,
                "err_rate_conf_ge_080": round(high_conf_err / max(int(np.sum(high_conf_mask)), 1), 4),
            }

        # False negative breakdown by true grade (2, 3, 4) for Python rule & Push rule
        py_fn_mask = (pooled["referral_flag"].to_numpy(dtype=np.int64) == 0) & (yt_p >= 2)
        push_fn_mask = (yp_p < 2) & (yt_p >= 2)

        summary["models"][m] = {
            "pooled_ug": undergrading_stats(cm_pooled),
            "ensemble_ug": undergrading_stats(cm_ens),
            "pooled_conf": conf_stats(yt_p, yp_p, pr_p),
            "ensemble_conf": conf_stats(y_true_ref, yp_ens, pr_ens),
            "pooled_fn_py_rule_by_grade": {f"G{g}": int(np.sum(py_fn_mask & (yt_p == g))) for g in (2, 3, 4)},
            "pooled_fn_push_rule_by_grade": {f"G{g}": int(np.sum(push_fn_mask & (yt_p == g))) for g in (2, 3, 4)},
        }

        # Calibration 10-bin tables for Baseline & KD
        if m in ("Student_Baseline", "Student_KD"):
            for scope_name, yt_s, pr_s in [("5fold_pooled_2580", yt_p, pr_p), ("ensemble_516", y_true_ref, pr_ens)]:
                confs = pr_s.max(axis=1)
                corr = (pr_s.argmax(axis=1) == yt_s).astype(float)
                bins = np.linspace(0.0, 1.0, 11)
                cal_rows = []
                for b in range(10):
                    lo, hi = bins[b], bins[b + 1]
                    mask = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
                    cnt = int(np.sum(mask))
                    cal_rows.append({
                        "bin": f"[{lo:.1f}, {hi:.1f}]",
                        "count": cnt,
                        "mean_conf": round(float(confs[mask].mean()), 4) if cnt > 0 else None,
                        "obs_acc": round(float(corr[mask].mean()), 4) if cnt > 0 else None,
                        "gap": round(float(confs[mask].mean() - corr[mask].mean()), 4) if cnt > 0 else None,
                    })
                summary["calibration_10bin"][f"{m}_{scope_name}"] = cal_rows

    # Representative examples from Student_KD fold0 (verified IDRiD split tags by index <413 vs >=413)
    kd0 = pd.read_csv(IDRID_PRED_DIR / "Student_KD_fold0_IDRiD_ZeroShot.csv")
    kd0["row_idx"] = np.arange(len(kd0))
    kd0["idrid_split"] = np.where(kd0["row_idx"] < 413, "Training Set (0..412)", "Testing Set (413..515)")
    probs0 = kd0[["p0", "p1", "p2", "p3", "p4"]].to_numpy(dtype=np.float64)
    kd0["max_prob"] = probs0.max(axis=1)
    kd0["ref_score"] = probs0[:, 2:].sum(axis=1)

    def pack_row(r) -> dict:
        return {
            "row_idx": int(r["row_idx"]),
            "image_id": str(r["image_id"]),
            "idrid_split": str(r["idrid_split"]),
            "true_grade": int(r["true_grade"]),
            "predicted_grade": int(r["predicted_grade"]),
            "max_prob": round(float(r["max_prob"]), 4),
            "ref_score": round(float(r["ref_score"]), 4),
            "referral_flag_py": int(r["referral_flag"]),
            "probs": [round(float(r[f"p{c}"]), 4) for c in range(5)],
        }

    # Exact correct representative for each grade 0..4 (highest confidence)
    correct_reps = {}
    for g in range(5):
        sub = kd0[(kd0["true_grade"] == g) & (kd0["predicted_grade"] == g)].sort_values("max_prob", ascending=False)
        if not sub.empty:
            correct_reps[f"G{g}"] = pack_row(sub.iloc[0])
    # Include IDRiD_028 Testing Set specifically
    test_028 = kd0[(kd0["image_id"] == "IDRiD_028") & (kd0["row_idx"] >= 413)]
    if not test_028.empty:
        correct_reps["IDRiD_028_Testing_Set"] = pack_row(test_028.iloc[0])

    # Specific error categories
    fn_refs = kd0[(kd0["true_grade"] >= 2) & (kd0["referral_flag"] == 0)].sort_values("true_grade", ascending=False)
    g3_g4_to_nonref = kd0[(kd0["true_grade"] >= 3) & (kd0["predicted_grade"] < 2)]
    g4_to_g2 = kd0[(kd0["true_grade"] == 4) & (kd0["predicted_grade"] == 2)].sort_values("max_prob", ascending=False)
    g0_to_g1_high = kd0[(kd0["true_grade"] == 0) & (kd0["predicted_grade"] == 1)].sort_values("max_prob", ascending=False)
    g0_to_g2plus = kd0[(kd0["true_grade"] == 0) & (kd0["predicted_grade"] >= 2)].sort_values("max_prob", ascending=False)

    summary["representative_examples_kd_f0"] = {
        "correct": correct_reps,
        "false_negative_referrals": [pack_row(r) for _, r in fn_refs.head(5).iterrows()],
        "severe_or_pdr_predicted_nonref": [pack_row(r) for _, r in g3_g4_to_nonref.head(5).iterrows()],
        "pdr_undergraded_to_g2": [pack_row(r) for _, r in g4_to_g2.head(3).iterrows()],
        "g0_overcalled_to_g1": [pack_row(r) for _, r in g0_to_g1_high.head(3).iterrows()],
        "g0_overcalled_to_g2plus": [pack_row(r) for _, r in g0_to_g2plus.head(3).iterrows()],
    }

    with open(TABLES_DIR / "external_error_analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    thresholds = load_calibrated_thresholds()
    ref_df, checks = task2_referral_comparison(thresholds)
    print("Referral comparison rows:", len(ref_df), "checks:", checks)
    # Print compact pooled summary for APTOS & IDRiD
    pooled = ref_df[ref_df["scope"].isin(["5fold_pooled", "5fold_pooled_2580"])]
    print("\n=== REFERRAL RULE POOLED COMPARISON ===")
    print(pooled[["dataset", "model", "rule", "tp", "fp", "fn", "tn", "sensitivity", "specificity", "discordant_py_vs_pwa", "pwa_referable_push_silent"]].to_string(index=False))

    err_summary = task3_external_error_analysis()
    print("\n=== EXTERNAL ERROR SUMMARY (KD & BASELINE) ===")
    for m in ["Teacher_ResNet152", "Student_Baseline", "Student_KD"]:
        print(m, json.dumps(err_summary["models"][m], indent=2))
    print("\n=== REPRESENTATIVE EXAMPLES (KD FOLD 0) ===")
    print(json.dumps(err_summary["representative_examples_kd_f0"], indent=2))


if __name__ == "__main__":
    main()
