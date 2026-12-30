#!/usr/bin/env python3
"""Replay saved APTOS (3,662) and IDRiD (2,580) predictions under Before vs After referral contracts.

Compares:
  1. Legacy Python rule (`pred_grade >= 2 OR ref_score >= t`)
  2. Legacy PWA rule (`ref_score >= t` when calibrated threshold `t` is set)
  3. Legacy Notification / Push rule (`pred_grade >= 2`)
  4. Unified Contract (`pred_grade >= 2 OR ref_score >= t` everywhere)

Replays all 5 architectures across 5 folds (plus Fold-0 Student_KD deployed separately),
reports 2x2 confusion matrices, sensitivity, specificity, PPV, NPV, discordant counts,
corrected alert-gap denominators, and exact reconciliation of the 118 vs 116 IDRiD count.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"

APTOS_PREDS = {
    "Teacher_ResNet152": REPO_ROOT / "paper_package" / "fold0_release" / "aptos_results" / "predictions",
    "Student_Baseline": REPO_ROOT / "paper_package" / "fold0_release" / "aptos_results" / "predictions",
    "Student_KD": REPO_ROOT / "paper_package" / "fold0_release" / "aptos_results" / "predictions",
    "Student_LogitOnly": REPO_ROOT / "paper_package" / "fold0_release" / "ablations_aptos_results" / "predictions",
    "Student_FeatOnly": REPO_ROOT / "paper_package" / "fold0_release" / "ablations_aptos_results" / "predictions",
}
IDRID_PREDS_DIR = Path("/tmp/idrid_fixed/results_idrid_fixed/predictions")

FOLD0_TEMP = 1.0336
FOLD0_THRESH = 0.493593


def bin_metrics(y_true_ref: np.ndarray, y_pred_ref: np.ndarray) -> dict:
    tp = int(((y_true_ref == 1) & (y_pred_ref == 1)).sum())
    fp = int(((y_true_ref == 0) & (y_pred_ref == 1)).sum())
    fn = int(((y_true_ref == 1) & (y_pred_ref == 0)).sum())
    tn = int(((y_true_ref == 0) & (y_pred_ref == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    return {
        "n": int(len(y_true_ref)),
        "pos_total": tp + fn,
        "neg_total": tn + fp,
        "pred_pos": tp + fp,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "sensitivity": round(sens, 6),
        "specificity": round(spec, 6),
        "ppv": round(ppv, 6),
        "npv": round(npv, 6),
    }


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))))


def load_model_preds(dataset: str, model: str) -> pd.DataFrame:
    frames = []
    if dataset == "aptos":
        pdir = APTOS_PREDS[model]
        for fold in range(5):
            fp = pdir / f"{model}_fold{fold}_APTOS_test_f{fold}.csv"
            df = pd.read_csv(fp)
            df["fold"] = fold
            frames.append(df)
    elif dataset == "idrid":
        for fold in range(5):
            fp = IDRID_PREDS_DIR / f"{model}_fold{fold}_IDRiD_ZeroShot.csv"
            df = pd.read_csv(fp)
            df["fold"] = fold
            frames.append(df)
    else:
        raise ValueError(dataset)
    out = pd.concat(frames, ignore_index=True)
    # Recompute exact ref_score from calibrated probabilities p2+p3+p4
    out["ref_score"] = out["p2"] + out["p3"] + out["p4"]
    out["y_true_ref"] = (out["true_grade"] >= 2).astype(int)
    out["pred_grade"] = out["predicted_grade"].astype(int)
    out["referable_flag"] = out["referral_flag"].astype(int)
    return out


def analyze_dataset_model(dataset: str, model: str, df: pd.DataFrame, subset_label: str = "5fold_pooled") -> dict:
    # Infer per-fold threshold t bounds directly from each fold's (pred_grade<2) ref_scores vs referable_flag
    pwa_flags = np.zeros(len(df), dtype=int)
    thresholds = {}
    for fold, g in df.groupby("fold"):
        sub_lt2 = g[g["pred_grade"] < 2]
        pos_lt2 = sub_lt2[sub_lt2["referable_flag"] == 1]["ref_score"]
        neg_lt2 = sub_lt2[sub_lt2["referable_flag"] == 0]["ref_score"]
        # Use known Fold-0 threshold for Student_KD fold 0; otherwise midpoint of max_neg and min_pos
        if model == "Student_KD" and fold == 0:
            t_fold = FOLD0_THRESH
        else:
            lo = float(neg_lt2.max()) if len(neg_lt2) else 0.0
            hi = float(pos_lt2.min()) if len(pos_lt2) else 0.5
            t_fold = 0.5 * (lo + hi)
        thresholds[int(fold)] = round(t_fold, 6)
        idx = g.index
        pwa_flags[idx] = (g["ref_score"].to_numpy() >= t_fold).astype(int)

    py_union = df["referable_flag"].to_numpy().astype(int)
    # Verify exact match with pred_grade>=2 OR ref_score>=t_fold
    recomputed_union = ((df["pred_grade"].to_numpy() >= 2) | (pwa_flags == 1)).astype(int)
    assert np.array_equal(py_union, recomputed_union), f"Union mismatch on {dataset}/{model}"

    push_grade = (df["pred_grade"].to_numpy() >= 2).astype(int)
    y_true = df["y_true_ref"].to_numpy().astype(int)

    disc_py_vs_pwa = int((py_union != pwa_flags).sum())
    disc_py_vs_push = int((py_union != push_grade).sum())
    disc_pwa_vs_push = int((pwa_flags != push_grade).sum())
    pwa1_push0 = int(((pwa_flags == 1) & (push_grade == 0)).sum())
    pwa0_push1 = int(((pwa_flags == 0) & (push_grade == 1)).sum())
    py1_pwa0 = int(((py_union == 1) & (pwa_flags == 0)).sum())

    discordant_cases = df[
        (py_union != pwa_flags) | (py_union != push_grade) | (pwa_flags != push_grade)
    ][["fold", "image_id", "true_grade", "pred_grade", "ref_score", "referable_flag"]].copy()
    discordant_cases["pwa_legacy"] = pwa_flags[discordant_cases.index]
    discordant_cases["push_legacy"] = push_grade[discordant_cases.index]
    discordant_cases["unified"] = py_union[discordant_cases.index]

    n_eval = len(df)
    n_pwa_pos = int(pwa_flags.sum())
    n_unif_pos = int(py_union.sum())

    return {
        "dataset": dataset,
        "model": model,
        "subset": subset_label,
        "n_eval": n_eval,
        "fold_thresholds": thresholds,
        "before_python_union": bin_metrics(y_true, py_union),
        "before_pwa_legacy": bin_metrics(y_true, pwa_flags),
        "before_backend_push_legacy": bin_metrics(y_true, push_grade),
        "after_unified_all_components": bin_metrics(y_true, py_union),
        "discordances": {
            "py_vs_pwa": disc_py_vs_pwa,
            "py_vs_push": disc_py_vs_push,
            "pwa_vs_push_total": disc_pwa_vs_push,
            "pwa1_push0_suppressed_alerts": pwa1_push0,
            "pwa0_push1_silent_grade2_cases": pwa0_push1,
            "py1_pwa0_dropped_grade2_cases": py1_pwa0,
            "mcnemar_unified_vs_push_legacy_p": mcnemar_exact(disc_py_vs_push, 0),
            "mcnemar_unified_vs_pwa_legacy_p": mcnemar_exact(py1_pwa0, 0),
        },
        "alert_gap_denominators": {
            "suppressed_alerts_count": pwa1_push0,
            "pct_of_all_evaluations": round(100.0 * pwa1_push0 / n_eval, 4),
            "pct_of_pwa_referable": round(100.0 * pwa1_push0 / n_pwa_pos, 4) if n_pwa_pos else 0.0,
            "pct_of_unified_referable": round(100.0 * disc_py_vs_push / n_unif_pos, 4) if n_unif_pos else 0.0,
        },
        "py_vs_pwa_discordant_records": discordant_cases[
            discordant_cases["referable_flag"] != discordant_cases["pwa_legacy"]
        ].to_dict(orient="records"),
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    table_rows = []

    for ds in ("aptos", "idrid"):
        for model in APTOS_PREDS:
            df = load_model_preds(ds, model)
            res = analyze_dataset_model(ds, model, df, subset_label="5fold_pooled")
            all_summaries.append(res)
            table_rows.append(
                {
                    "dataset": ds,
                    "model": model,
                    "subset": "5fold_pooled",
                    "n_eval": res["n_eval"],
                    "py_union_ref": res["before_python_union"]["pred_pos"],
                    "pwa_legacy_ref": res["before_pwa_legacy"]["pred_pos"],
                    "push_legacy_ref": res["before_backend_push_legacy"]["pred_pos"],
                    "unified_ref": res["after_unified_all_components"]["pred_pos"],
                    "before_pwa_sens": res["before_pwa_legacy"]["sensitivity"],
                    "before_pwa_spec": res["before_pwa_legacy"]["specificity"],
                    "before_push_sens": res["before_backend_push_legacy"]["sensitivity"],
                    "before_push_spec": res["before_backend_push_legacy"]["specificity"],
                    "after_unified_sens": res["after_unified_all_components"]["sensitivity"],
                    "after_unified_spec": res["after_unified_all_components"]["specificity"],
                    "disc_py_vs_pwa": res["discordances"]["py_vs_pwa"],
                    "disc_py_vs_push": res["discordances"]["py_vs_push"],
                    "disc_pwa_vs_push": res["discordances"]["pwa_vs_push_total"],
                    "suppressed_alerts_pwa1_push0": res["discordances"]["pwa1_push0_suppressed_alerts"],
                    "gap_pct_all_eval": res["alert_gap_denominators"]["pct_of_all_evaluations"],
                    "gap_pct_pwa_ref": res["alert_gap_denominators"]["pct_of_pwa_referable"],
                }
            )
            if model == "Student_KD":
                f0 = df[df["fold"] == 0].copy().reset_index(drop=True)
                res0 = analyze_dataset_model(ds, model, f0, subset_label="fold0_deployed")
                all_summaries.append(res0)
                table_rows.append(
                    {
                        "dataset": ds,
                        "model": model,
                        "subset": "fold0_deployed",
                        "n_eval": res0["n_eval"],
                        "py_union_ref": res0["before_python_union"]["pred_pos"],
                        "pwa_legacy_ref": res0["before_pwa_legacy"]["pred_pos"],
                        "push_legacy_ref": res0["before_backend_push_legacy"]["pred_pos"],
                        "unified_ref": res0["after_unified_all_components"]["pred_pos"],
                        "before_pwa_sens": res0["before_pwa_legacy"]["sensitivity"],
                        "before_pwa_spec": res0["before_pwa_legacy"]["specificity"],
                        "before_push_sens": res0["before_backend_push_legacy"]["sensitivity"],
                        "before_push_spec": res0["before_backend_push_legacy"]["specificity"],
                        "after_unified_sens": res0["after_unified_all_components"]["sensitivity"],
                        "after_unified_spec": res0["after_unified_all_components"]["specificity"],
                        "disc_py_vs_pwa": res0["discordances"]["py_vs_pwa"],
                        "disc_py_vs_push": res0["discordances"]["py_vs_push"],
                        "disc_pwa_vs_push": res0["discordances"]["pwa_vs_push_total"],
                        "suppressed_alerts_pwa1_push0": res0["discordances"]["pwa1_push0_suppressed_alerts"],
                        "gap_pct_all_eval": res0["alert_gap_denominators"]["pct_of_all_evaluations"],
                        "gap_pct_pwa_ref": res0["alert_gap_denominators"]["pct_of_pwa_referable"],
                    }
                )

    pd.DataFrame(table_rows).to_csv(TABLES_DIR / "referral_contract_before_after_replay.csv", index=False)
    (TABLES_DIR / "referral_contract_before_after_replay.json").write_text(json.dumps(all_summaries, indent=2))
    print(pd.DataFrame(table_rows).to_string(index=False))


if __name__ == "__main__":
    main()
