#!/usr/bin/env python3
"""Generate publication-quality IDRiD error analysis, confusion matrix, and calibration figures."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "paper_package" / "jmbe_submission"
TABLES = OUT_DIR / "tables"
FIGS = OUT_DIR / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

MODELS = ["Teacher_ResNet152", "Student_Baseline", "Student_LogitOnly", "Student_FeatOnly", "Student_KD"]
SHORT = {
    "Teacher_ResNet152": "Teacher (ResNet-152)",
    "Student_Baseline": "Student Baseline",
    "Student_LogitOnly": "Logit-Only KD",
    "Student_FeatOnly": "Feature-Only KD",
    "Student_KD": "Hybrid KD (Deployed)",
}
GRADES = ["G0", "G1", "G2", "G3", "G4"]


def load_cm_csv(path: Path) -> np.ndarray:
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    return np.array([[float(x) for x in r[1:]] for r in rows], dtype=float)


def load_dict_csv(path: Path) -> list[dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def plot_all_cms() -> None:
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.4), dpi=300)
    for col, m in enumerate(MODELS):
        for row, (suffix, subtitle) in enumerate([
            ("5fold_pooled_2580", "5-Fold Pooled (N=2,580)"),
            ("ensemble_516", "5-Fold Ensemble (N=516)"),
        ]):
            ax = axes[row, col]
            cm = load_cm_csv(TABLES / f"idrid_cm_{m}_{suffix}.csv")
            row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            ax.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=1.0)
            for i in range(5):
                for j in range(5):
                    val = int(cm[i, j])
                    pct = 100.0 * row_pct[i, j]
                    color = "white" if row_pct[i, j] > 0.52 else "#111827"
                    ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", fontsize=6.5, color=color)
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(GRADES, fontsize=8)
            ax.set_yticklabels(GRADES if col == 0 else [], fontsize=8)
            if row == 0:
                ax.set_title(f"{SHORT[m]}\n{subtitle}", fontsize=9, fontweight="bold")
            else:
                ax.set_title(subtitle, fontsize=8, pad=4)
                ax.set_xlabel("Predicted Grade", fontsize=8.5)
            if col == 0:
                ax.set_ylabel("True Grade", fontsize=8.5)
    fig.suptitle("IDRiD External Zero-Shot 5-Grade Confusion Matrices (All Models)", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.6)
    fig.savefig(FIGS / "fig_idrid_all_models_cm.png", dpi=300)
    plt.close(fig)


def plot_error_and_calibration() -> None:
    with open(TABLES / "external_error_analysis_summary.json") as f:
        ext = json.load(f)
    ug_rows = load_dict_csv(TABLES / "idrid_severe_pdr_undergrading.csv")
    ug_p = {r["Model"]: r for r in ug_rows if r["Scope"] == "5fold_pooled_2580"}

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=300)

    # Panel A: Severe (G3) & PDR (G4) outcome breakdown (% across 5-fold pooled)
    ax = axes[0]
    x = np.arange(len(MODELS))
    w = 0.36
    g3_nonref = [100.0 * float(ug_p[m]["G3_Undergraded_NonRef_G0G1"]) / 465.0 for m in MODELS]
    g3_to_g2 = [100.0 * float(ug_p[m]["G3_Undergraded_to_G2"]) / 465.0 for m in MODELS]
    g4_nonref = [100.0 * float(ug_p[m]["G4_Undergraded_NonRef_G0G1"]) / 310.0 for m in MODELS]
    g4_to_g23 = [100.0 * (float(ug_p[m]["G4_Undergraded_to_G2"]) + float(ug_p[m]["G4_Undergraded_to_G3"])) / 310.0 for m in MODELS]

    ax.bar(x - w/2, g3_to_g2, w, label="G3 -> G2 (undergraded)", color="#F59E0B")
    ax.bar(x - w/2, g3_nonref, w, bottom=g3_to_g2, label="G3 -> G0/G1 (missed ref)", color="#DC2626")
    ax.bar(x + w/2, g4_to_g23, w, label="G4 -> G2/G3 (undergraded)", color="#60A5FA")
    ax.bar(x + w/2, g4_nonref, w, bottom=g4_to_g23, label="G4 -> G0/G1 (missed ref)", color="#1E3A8A")
    ax.set_xticks(x)
    ax.set_xticklabels(["Teacher", "Base", "Logit", "Feat", "KD"], fontsize=8.5)
    ax.set_ylabel("Percentage Undergraded (%)", fontsize=9)
    ax.set_ylim(0, 82)
    ax.set_title("(a) Severe (G3) & PDR (G4) Undergrading", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=6.8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 10-bin calibration curves (Pooled vs Ensemble for Baseline & KD)
    ax = axes[1]
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect calibration")
    series = [
        ("Student_Baseline_5fold_pooled_2580", "Baseline Pooled (ECE .208)", "#6B7280", "--", "o"),
        ("Student_KD_5fold_pooled_2580", "KD Pooled (ECE .190)", "#2563EB", "--", "s"),
        ("Student_Baseline_ensemble_516", "Baseline Ensemble (ECE .125)", "#374151", "-", "o"),
        ("Student_KD_ensemble_516", "KD Ensemble (ECE .125)", "#1D4ED8", "-", "s"),
    ]
    for key, label, col_hex, ls, mk in series:
        rows = [r for r in ext["calibration_10bin"][key] if r["count"] >= 5]
        mc = [r["mean_conf"] for r in rows]
        oa = [r["obs_acc"] for r in rows]
        ax.plot(mc, oa, linestyle=ls, marker=mk, markersize=4.5, color=col_hex, lw=1.6, label=label)
    ax.set_xlabel("Mean Predicted Confidence", fontsize=9)
    ax.set_ylabel("Observed Accuracy", fontsize=9)
    ax.set_xlim(0.25, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.set_title("(b) Reliability Diagrams (Bins >= 5)", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=6.8, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Confidence vs Error Rate at >= 0.80 Confidence (Single-Model Pooled vs Ensemble)
    ax = axes[2]
    err_single = [100.0 * ext["models"][m]["pooled_conf"]["err_rate_conf_ge_080"] for m in MODELS]
    err_ens = [100.0 * ext["models"][m]["ensemble_conf"]["err_rate_conf_ge_080"] for m in MODELS]
    ax.bar(x - w/2, err_single, w, label="Single-model pooled", color="#EF4444")
    ax.bar(x + w/2, err_ens, w, label="5-fold ensemble", color="#10B981")
    for xi, (es, ee) in enumerate(zip(err_single, err_ens)):
        ax.text(xi - w/2, es + 0.8, f"{es:.1f}%", ha="center", va="bottom", fontsize=7)
        ax.text(xi + w/2, ee + 0.8, f"{ee:.1f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["Teacher", "Base", "Logit", "Feat", "KD"], fontsize=8.5)
    ax.set_ylabel("Error Rate at Max Prob >= 0.80 (%)", fontsize=9)
    ax.set_ylim(0, 46)
    ax.set_title("(c) High-Confidence (>=0.80) Error Rate", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGS / "fig_idrid_error_calibration.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_all_cms()
    plot_error_and_calibration()
    print("Saved JMBE Task 3 figures successfully.")
