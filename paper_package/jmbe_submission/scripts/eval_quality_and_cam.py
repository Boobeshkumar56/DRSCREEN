#!/usr/bin/env python3
"""JMBE Tasks 4 & 5: Controlled quality-gate distortion sweeps and ONNX FP16 CAM verification."""

import json
import math
from pathlib import Path
import sys
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml"))
from src.preprocessing import compute_quality_metrics, normalize_for_model, preprocess_fundus_rgb

OUT_DIR = ROOT / "paper_package" / "jmbe_submission"
TABLES = OUT_DIR / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def pwa_style_quality_metrics(img_rgb: np.ndarray) -> dict:
    """Exact numpy equivalent of pwa/src/ml/qualityGate.ts::evaluateQualityFromPixels on 224x224 resize."""
    resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    r = resized[:, :, 0].astype(np.float64)
    g = resized[:, :, 1].astype(np.float64)
    b = resized[:, :, 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    retina_mask = gray > 12.0
    coverage = float(np.mean(retina_mask))
    if np.any(retina_mask):
        mean_brightness = float(np.mean(gray[retina_mask]))
        overexposed_frac = float(np.mean(gray[retina_mask] > 248.0))
    else:
        mean_brightness = float(np.mean(gray))
        overexposed_frac = 0.0

    # Interior 3x3 Laplacian: center - 4-neighbors vs full cv2.Laplacian
    lap_interior = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    lap_var = float(np.var(lap_interior))

    reasons = []
    if coverage < 0.30:
        reasons.append("insufficient_retinal_fov")
    if lap_var < 35.0:
        reasons.append("motion_or_focus_blur")
    if mean_brightness < 25.0:
        reasons.append("underexposed")
    if mean_brightness > 230.0 or overexposed_frac > 0.35:
        reasons.append("overexposed_glare")

    return {
        "pwa_laplacian_var": round(lap_var, 2),
        "pwa_mean_brightness": round(mean_brightness, 2),
        "pwa_retina_coverage": round(coverage, 4),
        "pwa_overexposed_frac": round(overexposed_frac, 4),
        "pwa_passed": len(reasons) == 0,
        "pwa_reasons": ",".join(reasons) if reasons else "ok",
    }


def eval_both(name: str, experiment: str, param_name: str, param_val: float, img_rgb: np.ndarray) -> dict:
    py_m = compute_quality_metrics(img_rgb)
    pw_m = pwa_style_quality_metrics(img_rgb)
    return {
        "sample": name,
        "experiment": experiment,
        "param_name": param_name,
        "param_value": param_val,
        "py_laplacian_var": py_m["laplacian_var"],
        "py_mean_brightness": py_m["mean_brightness"],
        "py_retina_coverage": py_m["retina_coverage"],
        "py_overexposed_frac": py_m["overexposed_frac"],
        "py_passed": py_m["passed"],
        "py_reasons": py_m["reasons"],
        **pw_m,
    }


def run_quality_experiments() -> pd.DataFrame:
    orig_bgr = cv2.imread(str(ROOT / "IDRiD_028.jpg"))
    blur_bgr = cv2.imread("/home/boobesh/Downloads/IDRiD_028_blurred.jpg")
    assert orig_bgr is not None and blur_bgr is not None, "Missing IDRiD_028 fixture(s)"
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    blur_rgb = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2RGB)

    rows = []
    rows.append(eval_both("IDRiD_028_original", "reference", "none", 0.0, orig_rgb))
    rows.append(eval_both("IDRiD_028_blurred_disk", "reference", "blurred_file", 1.0, blur_rgb))

    # 1. Separate Gaussian Blur sweep (sigma)
    for sigma in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 18.0]:
        if sigma == 0.0:
            im = orig_rgb
        else:
            ksize = int(math.ceil(sigma * 6)) | 1
            im = cv2.GaussianBlur(orig_rgb, (ksize, ksize), sigmaX=sigma)
        rows.append(eval_both(f"blur_sigma_{sigma}", "gaussian_blur", "sigma_px", sigma, im))

    # 2. Separate Brightness / Exposure Gain sweep
    for gain in [0.08, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00, 4.00]:
        im = np.clip(orig_rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        rows.append(eval_both(f"brightness_gain_{gain}", "brightness_gain", "gain_mult", gain, im))

    # 3. Separate Synthetic Specular Glare Spot sweep (target circular white flare over retinal FOV)
    h, w = orig_rgb.shape[:2]
    gray0 = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    fov_pixels = int(np.sum(gray0 > 12))
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    for target_fov_frac in [0.0, 0.05, 0.15, 0.25, 0.33, 0.38, 0.45, 0.60, 0.75]:
        if target_fov_frac == 0.0:
            im = orig_rgb
        else:
            radius = math.sqrt((target_fov_frac * fov_pixels) / math.pi)
            im = orig_rgb.copy()
            mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius ** 2)
            im[mask] = 255
        rows.append(eval_both(f"glare_frac_{target_fov_frac}", "glare_spot", "fov_area_frac", target_fov_frac, im))

    # 4. Separate FOV Coverage Crop / Dark-Mask sweep
    for keep_frac in [1.0, 0.85, 0.70, 0.55, 0.45, 0.35, 0.25, 0.15]:
        im = orig_rgb.copy()
        if keep_frac < 1.0:
            # Darken outer border by radial radius scaling inside retina bbox
            r_keep = math.sqrt(keep_frac * fov_pixels / math.pi)
            mask_dark = ((yy - cy) ** 2 + (xx - cx) ** 2) > (r_keep ** 2)
            im[mask_dark] = 0
        rows.append(eval_both(f"fov_keep_{keep_frac}", "fov_vignette", "retina_fov_keep_frac", keep_frac, im))

    # 5. Non-Fundus Positive Controls (testing heuristic vulnerability to non-retinal imagery)
    rng = np.random.default_rng(42)
    # (a) 16px high-contrast checkerboard
    board = np.zeros((448, 448, 3), dtype=np.uint8)
    for y in range(448):
        for x in range(448):
            if ((y // 16) + (x // 16)) % 2 == 0:
                board[y, x] = (200, 200, 200)
            else:
                board[y, x] = (40, 40, 40)
    rows.append(eval_both("control_checkerboard_16px", "non_fundus_control", "control_id", 1.0, board))

    # (b) Random uint8 RGB noise centered at gray 120 +- 40
    noise = np.clip(rng.normal(120, 35, size=(448, 448, 3)), 0, 255).astype(np.uint8)
    rows.append(eval_both("control_gaussian_noise", "non_fundus_control", "control_id", 2.0, noise))

    # (c) Text/Document-like synthetic card (dark text lines on light-gray background)
    doc = np.full((448, 448, 3), 185, dtype=np.uint8)
    for row_y in range(40, 420, 36):
        cv2.putText(doc, "CLINIC REPORT 12345", (28, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)
    rows.append(eval_both("control_text_document", "non_fundus_control", "control_id", 3.0, doc))

    # (d) Uniform solid frame
    solid = np.full((448, 448, 3), 128, dtype=np.uint8)
    rows.append(eval_both("control_uniform_gray", "non_fundus_control", "control_id", 4.0, solid))

    # (e) All black empty lens cap
    black = np.zeros((448, 448, 3), dtype=np.uint8)
    rows.append(eval_both("control_black_frame", "non_fundus_control", "control_id", 5.0, black))

    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "quality_gate_controlled_sweeps.csv", index=False)
    return df


def verify_onnx_cam() -> dict:
    orig_bgr = cv2.imread(str(ROOT / "IDRiD_028.jpg"))
    blur_bgr = cv2.imread("/home/boobesh/Downloads/IDRiD_028_blurred.jpg")
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    blur_rgb = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2RGB)

    with open(ROOT / "pwa" / "public" / "models" / "model_metadata.json") as f:
        meta = json.load(f)
    with open(ROOT / "pwa" / "public" / "models" / "head_weights.json") as f:
        head = json.load(f)
    w_head = np.array(head["weights"], dtype=np.float32)  # (5, 960)
    temp = float(meta["temperature"])
    ref_t = float(meta["referable_threshold"])

    sess = ort.InferenceSession(str(ROOT / "pwa" / "public" / "models" / "drscreen_student_fp16.onnx"), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]

    # Reference CSV row for IDRiD_028 (Testing Set idx 440)
    id_df = pd.read_csv("/tmp/idrid_fixed/results_idrid_fixed/predictions/Student_KD_fold0_IDRiD_ZeroShot.csv")
    csv_row = id_df.iloc[440].to_dict()

    out = {"model_meta": meta, "onnx_input": input_name, "onnx_outputs": output_names, "csv_idrid028_row440": csv_row, "onnx_runs": {}, "arrays_for_plot": {}}
    for label, rgb in [("IDRiD_028_original", orig_rgb), ("IDRiD_028_blurred", blur_rgb)]:
        pre = preprocess_fundus_rgb(rgb, img_size=224, use_ben_graham=True, sigma_x=10.0, tol=7)
        ten = normalize_for_model(pre)[None, ...]
        logits, conv = sess.run(output_names, {input_name: ten})
        logits = logits[0].astype(np.float64)
        scaled = logits / temp
        exps = np.exp(scaled - np.max(scaled))
        probs = exps / np.sum(exps)
        pred_grade = int(np.argmax(probs))
        ref_score = float(probs[2:].sum())

        # Weight-based CAM: ReLU(sum_k W[c, k] * A[k, y, x]) / max
        fmap = conv[0].astype(np.float64)  # (960, 7, 7)
        raw_cam = np.tensordot(w_head[pred_grade], fmap, axes=([0], [0]))  # (7, 7)
        relu_cam = np.maximum(raw_cam, 0.0)
        cam_max = float(relu_cam.max())
        norm_cam = relu_cam / cam_max if cam_max > 0 else relu_cam
        # Spatial stats & uniform chance comparator (fractional area of top-20% cells = top 10 of 49 = 0.2041)
        flat_sorted = np.sort(norm_cam.ravel())[::-1]
        top20_thr = flat_sorted[9]  # top 10 / 49 cells (~20.4%)
        top20_energy = float(norm_cam[norm_cam >= top20_thr].sum() / max(norm_cam.sum(), 1e-12))

        out["onnx_runs"][label] = {
            "logits": [round(float(x), 5) for x in logits],
            "probs": [round(float(x), 6) for x in probs],
            "pred_grade": pred_grade,
            "ref_score": round(ref_score, 6),
            "pwa_referable": bool(ref_score >= ref_t),
            "cam_min": round(float(norm_cam.min()), 4),
            "cam_mean": round(float(norm_cam.mean()), 4),
            "cam_max_raw": round(cam_max, 4),
            "cam_active_cells_gt_05": int(np.sum(norm_cam >= 0.5)),
            "cam_top20pct_energy_frac": round(top20_energy, 4),
            "cam_7x7": [[round(float(v), 4) for v in row] for row in norm_cam],
        }
        out["arrays_for_plot"][label] = {
            "orig_224_path": str(TABLES / f"{label}_orig224.png"),
            "ben_224_path": str(TABLES / f"{label}_ben224.png"),
        }
        cv2.imwrite(str(TABLES / f"{label}_orig224.png"), cv2.cvtColor(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(TABLES / f"{label}_ben224.png"), cv2.cvtColor(pre, cv2.COLOR_RGB2BGR))

    # Max prob diff vs CSV row
    p_onnx = np.array(out["onnx_runs"]["IDRiD_028_original"]["probs"])
    p_csv = np.array([csv_row[f"p{i}"] for i in range(5)])
    out["idrid028_onnx_vs_csv_max_prob_diff"] = round(float(np.max(np.abs(p_onnx - p_csv))), 6)

    with open(TABLES / "cam_verification_idrid028.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def main() -> None:
    q_df = run_quality_experiments()
    print("=== QUALITY GATE CONTROLLED SWEEPS SUMMARY ===")
    print(q_df[["sample", "experiment", "py_laplacian_var", "py_mean_brightness", "py_retina_coverage", "py_overexposed_frac", "py_passed", "pwa_passed", "pwa_reasons"]].to_string(index=False))

    cam_out = verify_onnx_cam()
    print("\n=== ONNX FP16 CAM VERIFICATION (IDRiD_028) ===")
    print("CSV reference probs:", [cam_out["csv_idrid028_row440"][f"p{i}"] for i in range(5)])
    print("Deployed FP16 probs:", cam_out["onnx_runs"]["IDRiD_028_original"]["probs"])
    print("Max prob diff (FP16 ONNX vs PyTorch FP32 CSV):", cam_out["idrid028_onnx_vs_csv_max_prob_diff"])
    print("Blurred IDRiD_028 FP16 pred:", cam_out["onnx_runs"]["IDRiD_028_blurred"]["pred_grade"], "probs:", cam_out["onnx_runs"]["IDRiD_028_blurred"]["probs"])


if __name__ == "__main__":
    main()