#!/usr/bin/env python3
"""Quantitative CAM evaluation on IDRiD pixel-level lesion annotations (CC-BY-4.0).

Evaluates the ACTUAL deployed Fold-0 Student_KD FP16 ONNX model and GAP head weights
(`pwa/public/models/drscreen_student_fp16.onnx` + `head_weights.json`) across all
81 IDRiD Segmentation images (54 training + 27 testing) with pixel-level masks for
MA, HE, EX, and SE lesions (and Optic Disc tracked separately as a confounder control).

Applies the exact fundus foreground bbox crop + symmetric square padding + resize
(`INTER_AREA` for image, `INTER_NEAREST` for binary masks) so lesion masks align
pixel-for-pixel with the 224x224 CAM map. Compares against matched random/uniform
baselines over both the full 224x224 grid and the retinal FOV mask, with 2,000-replicate
image bootstrap 95% CIs (seed=42).
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "ml"))

from src.gradcam import compute_cam_heatmap, evaluate_cam_against_lesion_mask  # noqa: E402
from src.preprocessing import apply_ben_graham, normalize_for_model, pad_to_square  # noqa: E402

IDRID_SEG_ROOT = Path("/tmp/drscreen_datasets/idrid/seg/A. Segmentation")
IDRID_GRADING_ROOT = Path("/tmp/drscreen_datasets/idrid/grading/B. Disease Grading")
ONNX_PATH = REPO_ROOT / "pwa" / "public" / "models" / "drscreen_student_fp16.onnx"
HEAD_WEIGHTS_PATH = REPO_ROOT / "pwa" / "public" / "models" / "head_weights.json"
META_PATH = REPO_ROOT / "pwa" / "public" / "models" / "model_metadata.json"
TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"

N_BOOT = 2000
N_RANDOM_TRIALS = 500
SEED = 42


def make_crop_pad_fn(rgb: np.ndarray, tol: int = 7, img_size: int = 224):
    """Build a reusable crop+pad+resize function from fundus RGB geometry."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fg = gray > tol
    row_any = fg.any(1)
    col_any = fg.any(0)
    use_crop = bool(np.any(row_any) and np.any(col_any))
    if use_crop:
        ix = np.ix_(row_any, col_any)
        cropped_rgb = np.stack([rgb[:, :, c][ix] for c in range(3)], axis=-1)
        cropped_fg = fg[ix].astype(np.uint8)
    else:
        cropped_rgb = rgb
        cropped_fg = np.ones(rgb.shape[:2], dtype=np.uint8)

    h, w = cropped_rgb.shape[:2]
    pad_args = None
    if h != w:
        side = max(h, w)
        top = (side - h) // 2
        bottom = side - h - top
        left = (side - w) // 2
        right = side - w - left
        pad_args = (top, bottom, left, right)
        sq_rgb = cv2.copyMakeBorder(cropped_rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        sq_fg = cv2.copyMakeBorder(cropped_fg, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    else:
        sq_rgb = cropped_rgb
        sq_fg = cropped_fg

    resized_rgb = cv2.resize(sq_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    resized_fov = cv2.resize(sq_fg, (img_size, img_size), interpolation=cv2.INTER_NEAREST) > 0

    def transform_mask(mask_2d: np.ndarray) -> np.ndarray:
        cm = mask_2d[ix] if use_crop else mask_2d
        if pad_args is not None:
            t, b, l, r = pad_args
            cm = cv2.copyMakeBorder(cm.astype(np.uint8), t, b, l, r, cv2.BORDER_CONSTANT, value=0)
        return cv2.resize(cm.astype(np.uint8), (img_size, img_size), interpolation=cv2.INTER_NEAREST) > 0

    return resized_rgb, resized_fov, transform_mask


def dhash64(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(bool(b))
    return val


def build_grading_hash_index() -> tuple[dict[str, tuple[str, int]], dict[int, tuple[str, int]]]:
    """Match segmentation images to Disease Grading truth by exact MD5 first, then dHash."""
    if not IDRID_GRADING_ROOT.exists():
        return {}, {}
    md5_map: dict[str, tuple[str, int]] = {}
    dhash_map: dict[int, tuple[str, int]] = {}
    gt_dir = IDRID_GRADING_ROOT / "2. Groundtruths"
    orig_dir = IDRID_GRADING_ROOT / "1. Original Images"
    split_specs = [
        ("train", gt_dir / "a. IDRiD_Disease Grading_Training Labels.csv", orig_dir / "a. Training Set"),
        ("test", gt_dir / "b. IDRiD_Disease Grading_Testing Labels.csv", orig_dir / "b. Testing Set"),
    ]
    for sp, csv_p, img_dir in split_specs:
        if not csv_p.exists() or not img_dir.exists():
            continue
        df = pd.read_csv(csv_p)
        cols = [c.strip() for c in df.columns]
        id_col = cols[0]
        grade_col = [c for c in df.columns if "retinopathy" in c.lower()][0]
        for _, r in df.iterrows():
            iid = str(r[id_col]).strip()
            g = r[grade_col]
            if pd.isna(g):
                continue
            p = img_dir / f"{iid}.jpg"
            if not p.exists():
                continue
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            md5_map[md5] = (f"{sp}_{iid}", int(g))
    return md5_map, dhash_map


def find_seg_mask_dirs() -> dict[str, dict[str, dict[str, Path]]]:
    """Index original images and lesion masks across IDRiD A. Segmentation splits."""
    splits = {}
    # Find original images (a. Training Set, b. Testing Set)
    orig_imgs = [p for p in (IDRID_SEG_ROOT / "1. Original Images").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}]
    gt_root = IDRID_SEG_ROOT / "2. All Segmentation Groundtruths"

    lesion_dirs = {
        "MA": [d for d in gt_root.rglob("*Microaneurysms*") if d.is_dir()],
        "HE": [d for d in gt_root.rglob("*Haemorrhages*") if d.is_dir()],
        "EX": [d for d in gt_root.rglob("*Hard Exudates*") if d.is_dir()],
        "SE": [d for d in gt_root.rglob("*Soft Exudates*") if d.is_dir()],
        "OD": [d for d in gt_root.rglob("*Optic Disc*") if d.is_dir()],
    }

    for img_p in sorted(orig_imgs):
        img_id = img_p.stem  # e.g., IDRiD_01
        split = "train" if "training" in str(img_p).lower() else "test"
        entry = {"split": split, "image_path": img_p, "masks": {}}
        for lkey, dirs in lesion_dirs.items():
            for d in dirs:
                # Filter inside same split subfolder if multiple
                if split == "train" and "testing" in str(d).lower():
                    continue
                if split == "test" and "training" in str(d).lower():
                    continue
                matches = [m for m in d.glob(f"{img_id}*") if m.is_file()]
                if matches:
                    entry["masks"][lkey] = matches[0]
                    break
        splits[img_id] = entry
    return splits


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, float]:
    vals = values[np.isfinite(values)]
    if len(vals) == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(vals)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = vals[idx].mean()
    return {
        "n": int(n),
        "mean": float(vals.mean()),
        "sd": float(vals.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(vals)),
        "iqr_low": float(np.percentile(vals, 25)),
        "iqr_high": float(np.percentile(vals, 75)),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    head_data = json.loads(HEAD_WEIGHTS_PATH.read_text())
    meta = json.loads(META_PATH.read_text())
    w = np.asarray(head_data["weights"], dtype=np.float32)  # [5, 960]
    temp = float(meta["temperature"])
    ref_t = float(meta["referable_threshold"])

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    seg_index = find_seg_mask_dirs()
    print(f"Found {len(seg_index)} IDRiD segmentation images.", flush=True)
    md5_map, _ = build_grading_hash_index()
    print(f"Indexed {len(md5_map)} IDRiD grading MD5s.", flush=True)

    # Pre-generate N_RANDOM_TRIALS random ReLU(randn(7,7)) upsampled 224x224 baseline maps
    rng = np.random.default_rng(SEED)
    rand_cams = []
    rand_bin20 = []
    for _ in range(N_RANDOM_TRIALS):
        g = np.maximum(rng.normal(0.0, 1.0, size=(7, 7)), 0.0).astype(np.float32)
        up = cv2.resize(g, (224, 224), interpolation=cv2.INTER_CUBIC)
        up = np.maximum(up, 0.0)
        mx = float(up.max())
        up = up / mx if mx > 1e-8 else up
        rand_cams.append(up)
        rand_bin20.append(up >= float(np.quantile(up, 0.80)))
    rand_cams = np.stack(rand_cams, axis=0)      # [R, 224, 224]
    rand_bin20 = np.stack(rand_bin20, axis=0)    # [R, 224, 224]
    rand_peaks = np.array([np.unravel_index(np.argmax(rc), (224, 224)) for rc in rand_cams])

    rows = []
    for idx_i, (img_id, info) in enumerate(sorted(seg_index.items()), start=1):
        bgr = cv2.imread(str(info["image_path"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        if idx_i % 15 == 0 or idx_i == 1:
            print(f"Processing CAM {idx_i}/{len(seg_index)}: {img_id}", flush=True)

        # Match optional grading ID via exact MD5
        img_md5 = hashlib.md5(Path(info["image_path"]).read_bytes()).hexdigest()
        matched_grade = md5_map.get(img_md5, (None, -1))

        # Build binary union mask (MA | HE | EX | SE) and per-lesion masks
        lesion_union_raw = np.zeros((ih, iw), dtype=np.uint8)
        per_lesion_raw = {}
        for lkey in ("MA", "HE", "EX", "SE", "OD"):
            mp = info["masks"].get(lkey)
            if mp is not None and mp.exists():
                m_arr = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
                if m_arr is not None:
                    if m_arr.ndim == 3:
                        m_bin = (m_arr[:, :, :3].max(axis=2) > 0).astype(np.uint8)
                    else:
                        m_bin = (m_arr > 0).astype(np.uint8)
                    per_lesion_raw[lkey] = m_bin
                    if lkey != "OD":
                        lesion_union_raw = np.maximum(lesion_union_raw, m_bin)

        resized_rgb, fov_224, transform_mask = make_crop_pad_fn(rgb)
        union_224 = transform_mask(lesion_union_raw)
        enh_rgb = apply_ben_graham(resized_rgb, sigma_x=10.0)
        tensor = normalize_for_model(enh_rgb)

        logits, conv_map = sess.run(None, {in_name: tensor[None, ...].astype(np.float32)})
        logits = logits[0]
        conv_map = conv_map[0]
        z = (logits - logits.max()) / temp
        probs = np.exp(z) / np.sum(np.exp(z))
        pred_grade = int(np.argmax(probs))
        ref_score = float(probs[2:].sum())
        is_referable = bool(pred_grade >= 2 or ref_score >= ref_t)

        # Deployed CAM target: predicted class
        cam_pred = compute_cam_heatmap(conv_map, w, target_class=pred_grade, out_size=(224, 224))
        ev_pred = evaluate_cam_against_lesion_mask(cam_pred, union_224.astype(np.uint8), top_percentile=0.80)

        # Sensitivity check: highest-probability DR lesion class (argmax over c in 1..4)
        pos_class = 1 + int(np.argmax(probs[1:]))
        cam_pos = compute_cam_heatmap(conv_map, w, target_class=pos_class, out_size=(224, 224))
        ev_pos = evaluate_cam_against_lesion_mask(cam_pos, union_224.astype(np.uint8), top_percentile=0.80)

        # Justified uniform + random baselines on identical 224x224 geometry
        n_pix = float(224 * 224)
        lesion_area = float(union_224.sum())
        lesion_area_frac = lesion_area / n_pix
        fov_area = float(fov_224.sum()) + 1e-8
        lesion_fov_frac = float((union_224 & fov_224).sum()) / fov_area

        # Analytical uniform baseline (uniform activation on 224x224, or uniform on FOV)
        uniform_iou_top20 = (0.20 * lesion_area_frac) / (0.20 + lesion_area_frac - 0.20 * lesion_area_frac) if lesion_area > 0 else float("nan")
        # Empirical random 7x7 Gaussian/ReLU CAM baseline over 500 draws
        if lesion_area > 0:
            r_hits = np.mean([union_224[py, px] for py, px in rand_peaks])
            cam_totals = rand_cams.sum(axis=(1, 2)) + 1e-8
            r_energy = np.mean(rand_cams[:, union_224].sum(axis=1) / cam_totals)
            r_inter = np.logical_and(rand_bin20, union_224[None, :, :]).sum(axis=(1, 2))
            r_union = np.logical_or(rand_bin20, union_224[None, :, :]).sum(axis=(1, 2)) + 1e-8
            r_iou = np.mean(r_inter / r_union)
        else:
            r_hits = r_energy = r_iou = float("nan")

        # Per-lesion-type evaluation (MA, HE, EX, SE, plus OD overlap check)
        per_lesion_metrics = {}
        for lkey in ("MA", "HE", "EX", "SE", "OD"):
            if lkey in per_lesion_raw and np.any(per_lesion_raw[lkey]):
                lmask_224 = transform_mask(per_lesion_raw[lkey])
                ev_l = evaluate_cam_against_lesion_mask(cam_pred, lmask_224.astype(np.uint8), top_percentile=0.80)
                per_lesion_metrics[lkey] = {
                    "area_frac": float(lmask_224.mean()),
                    "pointing_hit": ev_l["pointing_hit"],
                    "energy_inside": ev_l["energy_inside"],
                    "iou_top20": ev_l["iou_top20"],
                }

        rows.append(
            {
                "image_id": img_id,
                "split": info["split"],
                "matched_grading_id": matched_grade[0] or "",
                "matched_true_grade": int(matched_grade[1]),
                "pred_grade": pred_grade,
                "referable_score": ref_score,
                "is_referable": int(is_referable),
                "has_lesion": int(ev_pred["has_lesion"]),
                "lesion_area_frac_224": lesion_area_frac,
                "lesion_area_frac_fov": lesion_fov_frac,
                "fov_area_frac": float(fov_224.mean()),
                "pointing_hit": ev_pred["pointing_hit"],
                "energy_inside": ev_pred["energy_inside"],
                "iou_top20": ev_pred["iou_top20"],
                "posclass_id": pos_class,
                "posclass_pointing_hit": ev_pos["pointing_hit"],
                "posclass_energy_inside": ev_pos["energy_inside"],
                "posclass_iou_top20": ev_pos["iou_top20"],
                "uniform_hit_or_energy": lesion_area_frac,
                "uniform_fov_hit_or_energy": lesion_fov_frac,
                "uniform_iou_top20": uniform_iou_top20,
                "rand7x7_pointing_hit": float(r_hits),
                "rand7x7_energy_inside": float(r_energy),
                "rand7x7_iou_top20": float(r_iou),
                "ma_energy": per_lesion_metrics.get("MA", {}).get("energy_inside", np.nan),
                "he_energy": per_lesion_metrics.get("HE", {}).get("energy_inside", np.nan),
                "ex_energy": per_lesion_metrics.get("EX", {}).get("energy_inside", np.nan),
                "se_energy": per_lesion_metrics.get("SE", {}).get("energy_inside", np.nan),
                "od_pointing_hit": per_lesion_metrics.get("OD", {}).get("pointing_hit", np.nan),
                "od_energy": per_lesion_metrics.get("OD", {}).get("energy_inside", np.nan),
                "od_iou_top20": per_lesion_metrics.get("OD", {}).get("iou_top20", np.nan),
                "ma_iou20": per_lesion_metrics.get("MA", {}).get("iou_top20", np.nan),
                "he_iou20": per_lesion_metrics.get("HE", {}).get("iou_top20", np.nan),
                "ex_iou20": per_lesion_metrics.get("EX", {}).get("iou_top20", np.nan),
                "se_iou20": per_lesion_metrics.get("SE", {}).get("iou_top20", np.nan),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES_DIR / "idrid_cam_segmentation_81.csv", index=False)

    valid = out_df[out_df["has_lesion"] == 1].copy()
    pred_pos = valid[valid["pred_grade"] >= 1]
    pred_ref = valid[valid["is_referable"] == 1]
    pred_zero = valid[valid["pred_grade"] == 0]

    def summarize_subset(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"n": 0}
        return {
            "n": int(len(sub)),
            "pointing_hit": bootstrap_ci(sub["pointing_hit"].to_numpy()),
            "energy_inside": bootstrap_ci(sub["energy_inside"].to_numpy()),
            "iou_top20": bootstrap_ci(sub["iou_top20"].to_numpy()),
            "posclass_pointing_hit": bootstrap_ci(sub["posclass_pointing_hit"].to_numpy()),
            "posclass_energy_inside": bootstrap_ci(sub["posclass_energy_inside"].to_numpy()),
            "posclass_iou_top20": bootstrap_ci(sub["posclass_iou_top20"].to_numpy()),
            "lesion_area_frac_224_mean": float(sub["lesion_area_frac_224"].mean()),
            "lesion_area_frac_fov_mean": float(sub["lesion_area_frac_fov"].mean()),
            "uniform_iou_top20_mean": float(sub["uniform_iou_top20"].mean()),
            "rand7x7_pointing_hit_mean": float(sub["rand7x7_pointing_hit"].mean()),
            "rand7x7_energy_inside_mean": float(sub["rand7x7_energy_inside"].mean()),
            "rand7x7_iou_top20_mean": float(sub["rand7x7_iou_top20"].mean()),
            "energy_enrichment_vs_uniform": float(sub["energy_inside"].mean() / sub["uniform_hit_or_energy"].mean()),
            "energy_enrichment_vs_rand7x7": float(sub["energy_inside"].mean() / sub["rand7x7_energy_inside"].mean()),
            "pointing_enrichment_vs_rand7x7": float(sub["pointing_hit"].mean() / sub["rand7x7_pointing_hit"].mean()),
            "iou_enrichment_vs_rand7x7": float(sub["iou_top20"].mean() / sub["rand7x7_iou_top20"].mean()),
        }

    # Failures ranked by zero pointing_hit & lowest energy_inside despite large lesion fraction
    failures = (
        valid.sort_values(["pointing_hit", "energy_inside", "lesion_area_frac_224"], ascending=[True, True, False])
        .head(10)[["image_id", "split", "pred_grade", "referable_score", "lesion_area_frac_224", "pointing_hit", "energy_inside", "iou_top20", "od_pointing_hit", "od_energy"]]
        .to_dict(orient="records")
    )
    successes = (
        valid.sort_values(["pointing_hit", "energy_inside", "iou_top20"], ascending=[False, False, False])
        .head(10)[["image_id", "split", "pred_grade", "referable_score", "lesion_area_frac_224", "pointing_hit", "energy_inside", "iou_top20"]]
        .to_dict(orient="records")
    )

    summary = {
        "model": str(ONNX_PATH.relative_to(REPO_ROOT)),
        "total_images_found": int(len(out_df)),
        "images_with_nonempty_lesion_union": int(len(valid)),
        "n_boot": N_BOOT,
        "n_random_cam_trials": N_RANDOM_TRIALS,
        "seed": SEED,
        "all_lesion_images": summarize_subset(valid),
        "split_train": summarize_subset(valid[valid["split"] == "train"]),
        "split_test": summarize_subset(valid[valid["split"] == "test"]),
        "pred_grade_ge1": summarize_subset(pred_pos),
        "pred_referable": summarize_subset(pred_ref),
        "pred_grade_0_false_negatives_or_normal_cam": summarize_subset(pred_zero),
        "per_lesion_breakdown": {
            "MA_energy": bootstrap_ci(out_df["ma_energy"].to_numpy()),
            "HE_energy": bootstrap_ci(out_df["he_energy"].to_numpy()),
            "EX_energy": bootstrap_ci(out_df["ex_energy"].to_numpy()),
            "SE_energy": bootstrap_ci(out_df["se_energy"].to_numpy()),
            "OD_confounder_pointing_hit": bootstrap_ci(out_df["od_pointing_hit"].to_numpy()),
            "OD_confounder_energy": bootstrap_ci(out_df["od_energy"].to_numpy()),
        },
        "representative_failures": failures,
        "representative_successes": successes,
    }
    (TABLES_DIR / "idrid_cam_quant_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
