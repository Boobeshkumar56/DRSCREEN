"""Compare Python and TypeScript preprocessing (pixels, tensors, and ONNX predictions) on 50 non-IDRiD images."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TrainConfig
from src.preprocessing import normalize_for_model, preprocess_fundus_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Python vs TypeScript preprocessing on N images.")
    parser.add_argument("--splits-csv", type=Path, default=None, help="APTOS splits.csv (non-IDRiD)")
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional raw images dir if no splits-csv")
    parser.add_argument("--onnx", type=Path, default=None, help="Optional ONNX model path to compare predictions")
    parser.add_argument("--temperature", type=float, default=1.0336, help="Calibration temperature for probs/referral")
    parser.add_argument("--ref-threshold", type=float, default=0.493593, help="Referral threshold t")
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    cfg = TrainConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    image_entries = []
    if args.splits_csv and args.splits_csv.exists():
        df = pd.read_csv(args.splits_csv)
        df = df[df["dataset"] != "idrid"].head(args.num_images)
        for _, r in df.iterrows():
            image_entries.append((str(r["image_id"]), Path(r["image_path"])))
    elif args.images_dir and args.images_dir.exists():
        paths = sorted(list(args.images_dir.glob("*.png")) + list(args.images_dir.glob("*.jpg")))[: args.num_images]
        for p in paths:
            image_entries.append((p.stem, p))
    else:
        raise ValueError("Provide --splits-csv (non-IDRiD) or --images-dir")

    ort_sess = None
    ort_input = None
    if args.onnx and args.onnx.exists():
        import onnxruntime as ort
        ort_sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        ort_input = ort_sess.get_inputs()[0].name

    repo_root = Path(__file__).resolve().parents[2]
    node_script = repo_root / "pwa" / "scripts" / "compare_preprocess.mjs"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        manifest = []
        py_data = []

        for idx, (img_id, img_path) in enumerate(image_entries):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise RuntimeError(f"Unreadable image: {img_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            rgba = np.dstack([rgb, np.full((h, w), 255, dtype=np.uint8)])

            py_rgb = preprocess_fundus_rgb(
                rgb, img_size=cfg.img_size, use_ben_graham=cfg.use_ben_graham, sigma_x=cfg.ben_graham_sigma, tol=cfg.crop_tolerance
            )
            py_tensor = normalize_for_model(py_rgb)

            rgba_path = tmp_dir / f"{idx}_in.rgba"
            ts_rgb_path = tmp_dir / f"{idx}_ts.rgba"
            ts_tensor_path = tmp_dir / f"{idx}_ts.bin"
            rgba_path.write_bytes(rgba.tobytes())

            manifest.append(
                {
                    "image_id": img_id,
                    "width": w,
                    "height": h,
                    "rgba_path": str(rgba_path),
                    "ts_rgb_path": str(ts_rgb_path),
                    "ts_tensor_path": str(ts_tensor_path),
                }
            )
            py_data.append((img_id, py_rgb, py_tensor, ts_rgb_path, ts_tensor_path))

        manifest_path = tmp_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        subprocess.run(["node", str(node_script), str(manifest_path), str(tmp_dir)], check=True)

        rows = []
        for img_id, py_rgb, py_tensor, ts_rgb_path, ts_tensor_path in py_data:
            ts_rgba = np.frombuffer(ts_rgb_path.read_bytes(), dtype=np.uint8).reshape(cfg.img_size, cfg.img_size, 4)
            ts_rgb = ts_rgba[:, :, :3]
            ts_tensor = np.frombuffer(ts_tensor_path.read_bytes(), dtype=np.float32).reshape(3, cfg.img_size, cfg.img_size)

            pix_diff = np.abs(py_rgb.astype(np.int32) - ts_rgb.astype(np.int32))
            ten_diff = np.abs(py_tensor - ts_tensor)

            row = {
                "image_id": img_id,
                "pixel_max_abs_diff": int(pix_diff.max()),
                "pixel_mean_abs_diff": round(float(pix_diff.mean()), 6),
                "pixel_exact_match_frac": round(float((pix_diff == 0).mean()), 6),
                "tensor_max_abs_diff": round(float(ten_diff.max()), 6),
                "tensor_mean_abs_diff": round(float(ten_diff.mean()), 6),
            }

            if ort_sess is not None and ort_input is not None:
                py_logits = ort_sess.run(None, {ort_input: py_tensor[None, ...].astype(np.float32)})[0][0]
                ts_logits = ort_sess.run(None, {ort_input: ts_tensor[None, ...].astype(np.float32)})[0][0]
                def _softmax_t(lg, temp):
                    z = (lg - np.max(lg)) / temp
                    e = np.exp(z)
                    return e / np.sum(e)
                py_probs = _softmax_t(py_logits, args.temperature)
                ts_probs = _softmax_t(ts_logits, args.temperature)
                py_pred = int(np.argmax(py_probs))
                ts_pred = int(np.argmax(ts_probs))
                py_ref = bool(py_pred >= 2 or float(np.sum(py_probs[2:])) >= args.ref_threshold)
                ts_ref = bool(ts_pred >= 2 or float(np.sum(ts_probs[2:])) >= args.ref_threshold)
                row["logit_max_abs_diff"] = round(float(np.max(np.abs(py_logits - ts_logits))), 6)
                row["py_pred"] = py_pred
                row["ts_pred"] = ts_pred
                row["pred_match"] = bool(py_pred == ts_pred)
                row["py_ref_flag"] = py_ref
                row["ts_ref_flag"] = ts_ref
                row["ref_match"] = bool(py_ref == ts_ref)
                row["py_probs"] = ",".join(f"{p:.4f}" for p in py_probs)
                row["ts_probs"] = ",".join(f"{p:.4f}" for p in ts_probs)

            rows.append(row)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(args.out_dir / "preprocessing_match_50.csv", index=False)

    lines = [
        "# Python vs TypeScript Preprocessing Parity Report",
        "",
        f"- Images compared: **{len(res_df)}** (non-IDRiD)",
        f"- Pixel max abs diff (0-255): **{int(res_df['pixel_max_abs_diff'].max())}** (mean across images: {res_df['pixel_mean_abs_diff'].mean():.4f})",
        f"- Pixel exact-match fraction: **{res_df['pixel_exact_match_frac'].mean():.4f}**",
        f"- Tensor max abs diff: **{res_df['tensor_max_abs_diff'].max():.6f}** (mean: {res_df['tensor_mean_abs_diff'].mean():.6f})",
    ]
    if "pred_match" in res_df.columns:
        lines.extend(
            [
                f"- ONNX logit max abs diff: **{res_df['logit_max_abs_diff'].max():.6f}**",
                f"- ONNX top-1 prediction agreement: **{res_df['pred_match'].mean() * 100:.2f}%** ({int(res_df['pred_match'].sum())}/{len(res_df)})",
            ]
        )
    report_path = args.out_dir / "preprocessing_match_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
