#!/usr/bin/env python3
"""Plot JMBE Task 4 quality-gate sweep curves and Task 5 CAM verification on IDRiD_028."""

import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "paper_package" / "jmbe_submission"
TABLES = OUT_DIR / "tables"
FIGS = OUT_DIR / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def load_sweeps() -> list[dict]:
    with open(TABLES / "quality_gate_controlled_sweeps.csv") as f:
        return list(csv.DictReader(f))


def plot_quality_sweeps() -> None:
    rows = load_sweeps()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=300)

    # Panel A: Gaussian Blur Sweep
    ax = axes[0, 0]
    blur = [r for r in rows if r["experiment"] == "gaussian_blur"]
    x = [float(r["param_value"]) for r in blur]
    y_py = [float(r["py_laplacian_var"]) for r in blur]
    y_pw = [float(r["pwa_laplacian_var"]) for r in blur]
    ax.plot(x, y_py, "o-", color="#2563EB", label="Python OpenCV Laplacian var", lw=1.8)
    ax.plot(x, y_pw, "s--", color="#0EA5E9", label="PWA Canvas interior Laplacian var", lw=1.4)
    ax.axhline(35.0, color="#DC2626", ls=":", lw=1.5, label="Blur threshold = 35.0")
    ax.set_xlabel("Gaussian Blur Sigma (px @ original res)")
    ax.set_ylabel("224x224 Laplacian Variance")
    ax.set_title("(a) Controlled Blur Sweep (IDRiD_028)", fontweight="bold")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel B: Brightness Gain Sweep
    ax = axes[0, 1]
    br = [r for r in rows if r["experiment"] == "brightness_gain"]
    x = [float(r["param_value"]) for r in br]
    y_br = [float(r["pwa_mean_brightness"]) for r in br]
    y_gl = [100.0 * float(r["pwa_overexposed_frac"]) for r in br]
    l1 = ax.plot(x, y_br, "o-", color="#059669", label="Mean brightness Y [0-255]", lw=1.8)
    ax.axhspan(25.0, 230.0, color="#10B981", alpha=0.10, label="Acceptable range [25, 230]")
    ax2 = ax.twinx()
    l2 = ax2.plot(x, y_gl, "d--", color="#D97706", label="Overexposed pixels Y>248 (%)", lw=1.5)
    ax2.axhline(35.0, color="#B45309", ls=":", lw=1.2)
    ax.set_xlabel("Brightness Multiplier Gain")
    ax.set_ylabel("Mean Retinal Brightness (Y)")
    ax2.set_ylabel("Overexposed Fraction (%)")
    ax.set_title("(b) Controlled Brightness Gain Sweep", fontweight="bold")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Specular Glare Spot Sweep
    ax = axes[1, 0]
    gl = [r for r in rows if r["experiment"] == "glare_spot"]
    x = [100.0 * float(r["param_value"]) for r in gl]
    y_gl = [100.0 * float(r["pwa_overexposed_frac"]) for r in gl]
    y_br = [float(r["pwa_mean_brightness"]) for r in gl]
    passed = [r["pwa_passed"] == "True" for r in gl]
    colors = ["#10B981" if p else "#DC2626" for p in passed]
    ax.scatter(x, y_gl, c=colors, s=55, zorder=4)
    ax.plot(x, y_gl, "-", color="#6B7280", lw=1.2, zorder=2)
    ax.axhline(35.0, color="#DC2626", ls=":", lw=1.5, label="Glare rejection limit (35%)")
    ax.set_xlabel("Injected Specular Glare Area (% of Retinal FOV)")
    ax.set_ylabel("Measured Overexposed FOV (%)")
    ax.set_title("(c) Specular Glare Spot Sweep (Green=Pass, Red=Reject)", fontweight="bold")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel D: Non-Fundus Positive Controls & Reference Samples
    ax = axes[1, 1]
    ctrl_names = [
        ("IDRiD_028_original", "IDRiD_028 Orig"),
        ("IDRiD_028_blurred_disk", "IDRiD_028 Blur"),
        ("control_checkerboard_16px", "Checkerboard"),
        ("control_gaussian_noise", "Gaussian Noise"),
        ("control_text_document", "Text Doc"),
        ("control_uniform_gray", "Uniform Gray"),
        ("control_black_frame", "Black Frame"),
    ]
    row_map = {r["sample"]: r for r in rows}
    labels = [disp for _, disp in ctrl_names]
    vals = [min(float(row_map[key]["pwa_laplacian_var"]), 2500.0) for key, _ in ctrl_names]
    pass_flags = [row_map[key]["pwa_passed"] == "True" for key, _ in ctrl_names]
    bar_cols = ["#10B981" if p else "#DC2626" for p in pass_flags]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color=bar_cols)
    ax.axvline(35.0, color="#111827", ls=":", lw=1.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("PWA Laplacian Variance (capped at 2,500 for display)")
    ax.set_title("(d) Non-Fundus Positive Controls (Green=False Accept)", fontweight="bold")
    for idx, (key, _) in enumerate(ctrl_names):
        raw_v = float(row_map[key]["pwa_laplacian_var"])
        status = "PASS (FA)" if ("control" in key and pass_flags[idx]) else ("PASS" if pass_flags[idx] else "REJECT")
        x_txt = max(min(raw_v, 2500.0) + 45, 95) if raw_v > 0 and raw_v < 50 else min(raw_v, 2500.0) + 45
        ax.text(x_txt, idx, f"{raw_v:.1f} ({status})", va="center", fontsize=7.0)
    ax.set_xlim(0, 3550)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Quality Gate Controlled Behavior & Non-Fundus Failure Modes (No Expert Gradability Dataset)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGS / "fig_quality_gate_sweeps.png", dpi=300)
    plt.close(fig)


def jet_rgb(val01: np.ndarray) -> np.ndarray:
    """Same piecewise JET ramp as pwa/src/ml/gradcam.ts."""
    four = 4.0 * val01
    r = np.clip(np.minimum(four - 1.5, -four + 4.5), 0.0, 1.0)
    g = np.clip(np.minimum(four - 0.5, -four + 3.5), 0.0, 1.0)
    b = np.clip(np.minimum(four + 0.5, -four + 2.5), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def plot_cam_verification() -> None:
    with open(TABLES / "cam_verification_idrid028.json") as f:
        data = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.0), dpi=300)
    items = [("IDRiD_028_original", "IDRiD_028 Original (Testing Set, True G2)"), ("IDRiD_028_blurred", "IDRiD_028 Blurred Copy")]

    for row, (key, title) in enumerate(items):
        orig = np.array(Image.open(data["arrays_for_plot"][key]["orig_224_path"]).convert("RGB")) / 255.0
        ben = np.array(Image.open(data["arrays_for_plot"][key]["ben_224_path"]).convert("RGB")) / 255.0
        cam7 = np.array(data["onnx_runs"][key]["cam_7x7"], dtype=float)
        cam224 = np.array(Image.fromarray((cam7 * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0
        overlay = np.clip((1.0 - 0.45) * orig + 0.45 * jet_rgb(cam224), 0.0, 1.0)

        run = data["onnx_runs"][key]
        pred = run["pred_grade"]
        pmax = run["probs"][pred]
        ref_s = run["ref_score"]

        axes[row, 0].imshow(orig)
        axes[row, 0].set_title(f"{title}\nResized 224x224", fontsize=8.5)
        axes[row, 1].imshow(ben)
        axes[row, 1].set_title(f"Ben Graham Input\nFP16 Pred G{pred} (p={pmax:.4f}, ref={ref_s:.4f})", fontsize=8.5)
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(f"7x7 Weight-CAM Overlay (alpha=0.45)\nTop-20% energy={run['cam_top20pct_energy_frac']:.3f} (chance=0.204)", fontsize=8.5)
        for c in range(3):
            axes[row, c].axis("off")

    fig.suptitle("Deployed FP16 ONNX + head_weights.json CAM Verification (Pixel Masks MISSING)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGS / "fig_cam_idrid028_verification.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_quality_sweeps()
    plot_cam_verification()
    print("Saved Task 4 & Task 5 figures successfully.")