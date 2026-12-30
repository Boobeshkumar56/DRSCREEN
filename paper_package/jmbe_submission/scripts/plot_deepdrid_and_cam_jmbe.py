#!/usr/bin/env python3
"""Render pixel-aligned CAM + Ground-Truth Lesion Contour verification panel for IDRiD A. Segmentation.

Produces both a visual sanity-check panel and publication-ready Figure 7 (`fig7_activation_maps.png`)
plus Quantitative Quality-Gate Figure (`fig_quality_gate_deepdrid.png`) using system python3 + matplotlib.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "ml"))

# Load pure-numpy helpers directly without importing torch/ml if run on system python3;
# otherwise run this script with ml/.venv python to save crops/cams, then plot with system python3.
IDRID_SEG_ROOT = Path("/tmp/drscreen_datasets/idrid/seg/A. Segmentation")
TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"
FIGS_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "figures"


def dump_panel_arrays() -> None:
    """Run inside ml/.venv/bin/python to export aligned 224x224 RGB, CAM, lesion & OD contours."""
    import cv2
    import onnxruntime as ort
    import pandas as pd
    from src.gradcam import compute_cam_heatmap  # noqa: E402
    from src.preprocessing import apply_ben_graham, normalize_for_model  # noqa: E402
    from eval_idrid_cam_quant import find_seg_mask_dirs, make_crop_pad_fn  # noqa: E402

    df = pd.read_csv(TABLES_DIR / "idrid_cam_segmentation_81.csv")
    # Pick 4 informative cases: 2 strong hits (EX/HE/SE + MA/HE), 1 optic-disc confounder miss, 1 small-lesion miss / low-grade
    hits = df[df["pointing_hit"] == 1.0].sort_values("iou_top20", ascending=False)
    misses = df[(df["pointing_hit"] == 0.0) & (df["od_pointing_hit"] == 1.0)].sort_values("od_energy", ascending=False)
    other_miss = df[(df["pointing_hit"] == 0.0) & (df["lesion_area_frac_224"] > 0.01)].sort_values("energy_inside", ascending=True)

    chosen = []
    if len(hits) >= 2:
        chosen.append(("Top Hit (Success)", hits.iloc[0]["image_id"]))
        chosen.append(("Lesion Hit (Success)", hits.iloc[1]["image_id"]))
    if len(misses) >= 1:
        chosen.append(("Optic Disc Miss (Failure)", misses.iloc[0]["image_id"]))
    if len(other_miss) >= 1:
        cid = other_miss.iloc[0]["image_id"]
        if cid not in [x[1] for x in chosen]:
            chosen.append(("Missed Diffuse/Peripheral", cid))
    # Fallback ensure 4
    for _, r in df.iterrows():
        if len(chosen) >= 4:
            break
        if r["image_id"] not in [x[1] for x in chosen]:
            chosen.append(("Sample", r["image_id"]))

    head = json.loads((REPO_ROOT / "pwa/public/models/head_weights.json").read_text())
    meta = json.loads((REPO_ROOT / "pwa/public/models/model_metadata.json").read_text())
    w = np.asarray(head["weights"], dtype=np.float32)
    temp = float(meta["temperature"])

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(REPO_ROOT / "pwa/public/models/drscreen_student_fp16.onnx"), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    seg_index = find_seg_mask_dirs()

    out_items = []
    for role, img_id in chosen[:4]:
        info = seg_index[img_id]
        bgr = cv2.imread(str(info["image_path"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        union_raw = np.zeros((ih, iw), dtype=np.uint8)
        od_raw = np.zeros((ih, iw), dtype=np.uint8)
        for lkey in ("MA", "HE", "EX", "SE", "OD"):
            mp = info["masks"].get(lkey)
            if mp is not None and mp.exists():
                m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
                if m is not None:
                    mb = (m[:, :, :3].max(axis=2) > 0).astype(np.uint8) if m.ndim == 3 else (m > 0).astype(np.uint8)
                    if lkey == "OD":
                        od_raw = mb
                    else:
                        union_raw = np.maximum(union_raw, mb)

        rgb224, _, tfm = make_crop_pad_fn(rgb)
        lesion224 = tfm(union_raw).astype(np.uint8)
        od224 = tfm(od_raw).astype(np.uint8)
        enh = apply_ben_graham(rgb224, sigma_x=10.0)
        ten = normalize_for_model(enh)
        logits, conv_map = sess.run(None, {in_name: ten[None, ...].astype(np.float32)})
        z = (logits[0] - logits[0].max()) / temp
        probs = np.exp(z) / np.sum(np.exp(z))
        pg = int(np.argmax(probs))
        cam = compute_cam_heatmap(conv_map[0], w, target_class=pg, out_size=(224, 224))
        row_stats = df[df["image_id"] == img_id].iloc[0].to_dict()
        out_items.append({
            "role": role,
            "image_id": img_id,
            "stats": row_stats,
            "rgb224": rgb224,
            "cam": cam,
            "lesion224": lesion224,
            "od224": od224,
        })

    np.savez_compressed("/tmp/drscreen_datasets/cam_panel_cache.npz", items=np.array(out_items, dtype=object))
    print("Exported CAM panel arrays for:", [x["image_id"] for x in out_items])


def render_figures() -> None:
    """Run with system python3 + matplotlib to plot high-res figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Figure 7: CAM quantitative summary + 4 aligned IDRiD cases
    cache = np.load("/tmp/drscreen_datasets/cam_panel_cache.npz", allow_pickle=True)["items"]
    cam_sum = json.loads((TABLES_DIR / "idrid_cam_quant_summary.json").read_text())

    fig = plt.figure(figsize=(13.8, 7.6), dpi=300)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.24, wspace=0.32, top=0.90)

    for col_i, item in enumerate(cache):
        ax = fig.add_subplot(gs[0, col_i])
        rgb = item["rgb224"]
        cam = item["cam"]
        les = item["lesion224"]
        od = item["od224"]
        st = item["stats"]

        ax.imshow(rgb)
        ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        if np.any(les):
            ax.contour(les, levels=[0.5], colors=["lime"], linewidths=1.1)
        if np.any(od):
            ax.contour(od, levels=[0.5], colors=["cyan"], linewidths=0.9, linestyles="--")
        py, px = np.unravel_index(np.argmax(cam), cam.shape)
        ax.scatter([px], [py], c="white", s=40, edgecolors="black", linewidths=1.0, zorder=5, label="CAM Peak")
        ax.set_title(
            f"{item['image_id']} ({item['role']})\n"
            f"Pred G{int(st['pred_grade'])} | Hit={int(st['pointing_hit'])} | E={st['energy_inside']:.3f} | IoU={st['iou_top20']:.3f}",
            fontsize=8.2, fontweight="bold",
        )
        ax.axis("off")

    # Bottom row left (2 cols): Quantitative metrics vs baselines with 95% CIs
    ax_bar = fig.add_subplot(gs[1, :2])
    al = cam_sum["all_lesion_images"]
    metrics_lbl = ["Pointing Hit\nRate", "Energy Inside\nLesion Mask", "Top-20%\nLesion IoU"]
    obs_vals = [al["pointing_hit"]["mean"], al["energy_inside"]["mean"], al["iou_top20"]["mean"]]
    obs_lo = [al["pointing_hit"]["mean"] - al["pointing_hit"]["ci95_low"],
              al["energy_inside"]["mean"] - al["energy_inside"]["ci95_low"],
              al["iou_top20"]["mean"] - al["iou_top20"]["ci95_low"]]
    obs_hi = [al["pointing_hit"]["ci95_high"] - al["pointing_hit"]["mean"],
              al["energy_inside"]["ci95_high"] - al["energy_inside"]["mean"],
              al["iou_top20"]["ci95_high"] - al["iou_top20"]["mean"]]
    rand_vals = [al["rand7x7_pointing_hit_mean"], al["rand7x7_energy_inside_mean"], al["rand7x7_iou_top20_mean"]]
    unif_vals = [al["lesion_area_frac_224_mean"], al["lesion_area_frac_224_mean"], al["uniform_iou_top20_mean"]]

    x = np.arange(len(metrics_lbl))
    w = 0.25
    ax_bar.bar(x - w, obs_vals, w, yerr=[obs_lo, obs_hi], capsize=3, color="#1f77b4", label="Deployed FP16 CAM (95% CI)")
    ax_bar.bar(x, rand_vals, w, color="#7f7f7f", label="Random 7x7 ReLU (500 draws)")
    ax_bar.bar(x + w, unif_vals, w, color="#bcbd22", label="Uniform Spatial Baseline")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metrics_lbl, fontsize=9)
    ax_bar.set_ylabel("Score / Proportion", fontsize=9)
    ax_bar.set_ylim(0, 0.285)
    ax_bar.set_title(f"IDRiD Lesion Localization Summary (N={al['n']} Images)", fontsize=9.5, fontweight="bold")
    ax_bar.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax_bar.grid(axis="y", alpha=0.25)

    # Bottom row right (2 cols): Per-lesion energy & optic disc confounder comparison
    ax_les = fig.add_subplot(gs[1, 2:])
    pl = cam_sum["per_lesion_breakdown"]
    lkeys = ["MA_energy", "HE_energy", "EX_energy", "SE_energy", "OD_confounder_energy"]
    l_labels = [
        f"MA\n(n={pl['MA_energy']['n']})",
        f"HE\n(n={pl['HE_energy']['n']})",
        f"EX\n(n={pl['EX_energy']['n']})",
        f"SE\n(n={pl['SE_energy']['n']})",
        f"Optic Disc*\n(n={pl['OD_confounder_energy']['n']})",
    ]
    l_means = [pl[k]["mean"] for k in lkeys]
    l_lo = [pl[k]["mean"] - pl[k]["ci95_low"] for k in lkeys]
    l_hi = [pl[k]["ci95_high"] - pl[k]["mean"] for k in lkeys]
    colors = ["#2ca02c", "#2ca02c", "#2ca02c", "#2ca02c", "#d62728"]
    ax_les.bar(np.arange(len(lkeys)), l_means, yerr=[l_lo, l_hi], capsize=3, color=colors, width=0.55)
    ax_les.set_xticks(np.arange(len(lkeys)))
    ax_les.set_xticklabels(l_labels, fontsize=8.5)
    ax_les.set_ylabel("Fraction of CAM Energy Inside Mask", fontsize=9)
    ax_les.set_title("Per-Lesion Energy vs Optic Disc (*Non-Lesion Confounder)", fontsize=9.5, fontweight="bold")
    ax_les.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "DRScreen Zero-Backprop CAM Evaluation on IDRiD Lesion Ground Truth (Green=Lesion Union, Cyan Dashed=Optic Disc, White=CAM Peak)",
        fontsize=10.5, fontweight="bold", y=0.98,
    )
    fig.savefig(FIGS_DIR / "fig7_activation_maps_quant.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # 2. DeepDRiD Quality-Gate + Non-Fundus + Canvas vs Python Consistency Figure
    dd_sum = json.loads((TABLES_DIR / "deepdrid_quality_gate_summary.json").read_text())
    with open(TABLES_DIR / "deepdrid_quality_gate_predictions.csv", newline="") as f:
        dd_rows = list(csv.DictReader(f))
    dd_width = np.array([int(float(r["width"])) for r in dd_rows])
    dd_py_blur = np.array([float(r["py_blur_var"]) for r in dd_rows])
    dd_can_blur = np.array([float(r["canvas_blur_var"]) for r in dd_rows])
    nf_sum = json.loads((TABLES_DIR / "nonfundus_quality_gate_summary.json").read_text())

    fig2, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=300)
    fig2.subplots_adjust(wspace=0.26, top=0.84)

    # Panel A: Quality-Gate rates on DeepDRiD N=2000 & Non-Fundus N=61
    cats = ["DeepDRiD\nUngrad Sens\n(n=1,062)", "DeepDRiD\nGrad Spec\n(n=938)", "DeepDRiD\nFAR\n(n=1,062)", "Non-Fundus\nReject Rate\n(n=61)", "Non-Fundus\nFAR\n(n=61)"]
    py_v = [
        dd_sum["python_inter_area"]["point"]["sensitivity_ungrad"] * 100,
        dd_sum["python_inter_area"]["point"]["specificity_grad"] * 100,
        dd_sum["python_inter_area"]["point"]["false_acceptance_rate"] * 100,
        nf_sum["py_rejection_rate"] * 100,
        nf_sum["py_false_accept_rate"] * 100,
    ]
    can_v = [
        dd_sum["chrome_canvas_high"]["point"]["sensitivity_ungrad"] * 100,
        dd_sum["chrome_canvas_high"]["point"]["specificity_grad"] * 100,
        dd_sum["chrome_canvas_high"]["point"]["false_acceptance_rate"] * 100,
        nf_sum["canvas_rejection_rate"] * 100,
        nf_sum["canvas_false_accept_rate"] * 100,
    ]
    xi = np.arange(len(cats))
    axes[0].bar(xi - 0.18, py_v, 0.36, color="#1f77b4", label="Python (INTER_AREA)")
    axes[0].bar(xi + 0.18, can_v, 0.36, color="#ff7f0e", label="Chrome Canvas (high)")
    axes[0].set_xticks(xi)
    axes[0].set_xticklabels(cats, fontsize=7.6)
    axes[0].set_ylabel("Percentage (%)", fontsize=9)
    axes[0].set_ylim(0, 122)
    axes[0].set_title("Frozen Quality Gate on External Cohorts", fontsize=9.5, fontweight="bold")
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Canvas vs Python Laplacian Variance scatter colored by DeepDRiD width regime
    w1976 = dd_width == 1976
    axes[1].scatter(dd_py_blur[~w1976], dd_can_blur[~w1976], s=6, alpha=0.35, color="#1f77b4", label=f"w=1592-2232 excl 1976 (n={(~w1976).sum()})")
    axes[1].scatter(dd_py_blur[w1976], dd_can_blur[w1976], s=6, alpha=0.45, color="#d62728", label=f"w=1976 mipmap drop (n={w1976.sum()})")
    lim = 650
    axes[1].plot([0, lim], [0, lim], "k--", linewidth=0.9, label="y = x (exact parity)")
    axes[1].axvline(35.0, color="green", linestyle=":", linewidth=0.9, label="Blur threshold = 35")
    axes[1].axhline(35.0, color="green", linestyle=":", linewidth=0.9)
    axes[1].set_xlim(0, lim)
    axes[1].set_ylim(0, lim)
    axes[1].set_xlabel("Python OpenCV INTER_AREA Laplacian Var", fontsize=8.5)
    axes[1].set_ylabel("Chrome HTML5 Canvas Laplacian Var", fontsize=8.5)
    axes[1].set_title(f"Downsampling Blur Divergence (r={dd_sum['canvas_vs_python_consistency']['metrics_comparison']['laplacian_var']['pearson_r']:.3f})", fontsize=9.5, fontweight="bold")
    axes[1].legend(fontsize=7.0, loc="upper left")
    axes[1].grid(alpha=0.25)

    # Panel C: DeepDRiD ungradable subgroup rejection rates
    sg = dd_sum["ungradable_subgroups"]
    s_lbls = [
        "All OQ=0\n(n=1,062)",
        f"Low Clarity\n<=4 (n={sg['oq0_low_clarity_le4']['n']})",
        f"Severe Artifact\n>=6 (n={sg['oq0_severe_artifact_ge6']['n']})",
        f"Low Field\n<=4 (n={sg['oq0_low_field_le4']['n']})",
    ]
    s_py = [
        dd_sum["python_inter_area"]["point"]["sensitivity_ungrad"] * 100,
        sg["oq0_low_clarity_le4"]["py_reject_rate"] * 100,
        sg["oq0_severe_artifact_ge6"]["py_reject_rate"] * 100,
        sg["oq0_low_field_le4"]["py_reject_rate"] * 100,
    ]
    s_can = [
        dd_sum["chrome_canvas_high"]["point"]["sensitivity_ungrad"] * 100,
        sg["oq0_low_clarity_le4"]["canvas_reject_rate"] * 100,
        sg["oq0_severe_artifact_ge6"]["canvas_reject_rate"] * 100,
        sg["oq0_low_field_le4"]["canvas_reject_rate"] * 100,
    ]
    xs = np.arange(len(s_lbls))
    axes[2].bar(xs - 0.18, s_py, 0.36, color="#1f77b4", label="Python")
    axes[2].bar(xs + 0.18, s_can, 0.36, color="#ff7f0e", label="Chrome Canvas")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(s_lbls, fontsize=7.6)
    axes[2].set_ylabel("Rejection Sensitivity (%)", fontsize=9)
    axes[2].set_ylim(0, 22)
    axes[2].set_title("Ungradable Subgroup Sensitivity (DeepDRiD)", fontsize=9.5, fontweight="bold")
    axes[2].legend(fontsize=7.5, loc="upper right")
    axes[2].grid(axis="y", alpha=0.25)

    fig2.suptitle("External Image Quality-Gate Validation on DeepDRiD (N=2,000, 500 Patients) and Non-Fundus Controls (N=61)", fontsize=10.5, fontweight="bold", y=0.97)
    fig2.savefig(FIGS_DIR / "fig_quality_gate_deepdrid.png", bbox_inches="tight", dpi=300)
    plt.close(fig2)
    print(f"Saved figures to {FIGS_DIR}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dump"
    if mode == "dump":
        dump_panel_arrays()
    elif mode == "render":
        render_figures()
