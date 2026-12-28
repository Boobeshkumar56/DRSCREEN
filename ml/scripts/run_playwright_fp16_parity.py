"""Run 50 non-IDRiD APTOS images through the built PWA (pwa/dist) in headless Chromium with FP16 ONNX."""

import argparse
import base64
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TrainConfig
from src.preprocessing import normalize_for_model, preprocess_fundus_rgb


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _softmax_t(logits: np.ndarray, temp: float) -> np.ndarray:
    z = (logits - np.max(logits)) / max(temp, 1e-4)
    e = np.exp(z)
    return e / np.sum(e)


def main() -> None:
    parser = argparse.ArgumentParser(description="Playwright Chromium FP16 parity on 50 non-IDRiD images.")
    parser.add_argument("--splits-csv", type=Path, required=True)
    parser.add_argument("--pwa-dist", type=Path, required=True)
    parser.add_argument("--fp16-onnx", type=Path, required=True)
    parser.add_argument("--metadata-json", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg = TrainConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.metadata_json.read_text(encoding="utf-8"))
    temp = float(meta.get("temperature", 1.0))
    ref_t = float(meta.get("referable_threshold", 0.5))

    df = pd.read_csv(args.splits_csv)
    df = df[df["dataset"] != "idrid"].head(args.num_images).reset_index(drop=True)

    ort_sess = ort.InferenceSession(str(args.fp16_onnx), providers=["CPUExecutionProvider"])
    ort_in = ort_sess.get_inputs()[0].name

    port = _free_port()
    srv = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", str(args.pwa_dist)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.5)

    rows = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            status = page.evaluate("() => window.__DRSCREEN_ML__.initModelSession('/models/drscreen_student_fp16.onnx')")
            assert status["ready"], f"ONNX init failed in Chromium: {status}"

            for _, r in df.iterrows():
                img_id = str(r["image_id"])
                img_path = Path(str(r["image_path"]))
                bgr = cv2.imread(str(img_path))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                py_rgb = preprocess_fundus_rgb(
                    rgb, img_size=cfg.img_size, use_ben_graham=cfg.use_ben_graham,
                    sigma_x=cfg.ben_graham_sigma, tol=cfg.crop_tolerance,
                )
                py_tensor = normalize_for_model(py_rgb)
                py_logits = ort_sess.run(None, {ort_in: py_tensor[None, ...].astype(np.float32)})[0][0]
                py_probs = _softmax_t(py_logits, temp)
                py_pred = int(np.argmax(py_probs))
                py_ref = bool(py_pred >= 2 or float(np.sum(py_probs[2:])) >= ref_t)

                ext = img_path.suffix.lstrip(".").lower() or "png"
                if ext == "jpg":
                    ext = "jpeg"
                b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                data_url = f"data:image/{ext};base64,{b64}"

                res_js = page.evaluate(
                    """async (url) => {
                        const img = new Image();
                        img.src = url;
                        await img.decode();
                        const pre = window.__DRSCREEN_ML__.preprocessFundusImage(img);
                        const inf = await window.__DRSCREEN_ML__.runOnnxInference(pre.tensor, '/models/drscreen_student_fp16.onnx');
                        return {
                            rgba: Array.from(pre.preprocessedImageData.data),
                            tensor: Array.from(pre.tensor),
                            logits: inf.logits,
                            probs: inf.probs,
                            predGrade: inf.predGrade,
                            isReferable: inf.isReferable,
                        };
                    }""",
                    data_url,
                )

                br_rgba = np.array(res_js["rgba"], dtype=np.uint8).reshape(cfg.img_size, cfg.img_size, 4)
                br_rgb = br_rgba[:, :, :3]
                br_tensor = np.array(res_js["tensor"], dtype=np.float32).reshape(3, cfg.img_size, cfg.img_size)
                br_logits = np.array(res_js["logits"], dtype=np.float32)

                pix_diff = np.abs(py_rgb.astype(np.int32) - br_rgb.astype(np.int32))
                ten_diff = np.abs(py_tensor - br_tensor)

                rows.append({
                    "image_id": img_id,
                    "pixel_max_abs_diff": int(pix_diff.max()),
                    "pixel_mean_abs_diff": round(float(pix_diff.mean()), 6),
                    "pixel_exact_match_frac": round(float((pix_diff == 0).mean()), 6),
                    "tensor_max_abs_diff": round(float(ten_diff.max()), 6),
                    "tensor_mean_abs_diff": round(float(ten_diff.mean()), 6),
                    "logit_max_abs_diff": round(float(np.max(np.abs(py_logits - br_logits))), 6),
                    "py_pred": py_pred,
                    "browser_pred": int(res_js["predGrade"]),
                    "pred_match": bool(py_pred == int(res_js["predGrade"])),
                    "py_ref_flag": py_ref,
                    "browser_ref_flag": bool(res_js["isReferable"]),
                    "ref_match": bool(py_ref == bool(res_js["isReferable"])),
                })

            browser.close()
    finally:
        srv.terminate()

    res_df = pd.DataFrame(rows)
    res_df.to_csv(args.out_dir / "playwright_fp16_parity_50.csv", index=False)

    lines = [
        "# Real Chromium (Playwright) FP16 Parity Report",
        "",
        f"- Images compared: **{len(res_df)}** (non-IDRiD APTOS)",
        f"- Pixel max abs diff (0-255): **{int(res_df['pixel_max_abs_diff'].max())}** (mean: {res_df['pixel_mean_abs_diff'].mean():.4f})",
        f"- Pixel exact-match fraction: **{res_df['pixel_exact_match_frac'].mean():.4f}**",
        f"- Tensor max abs diff: **{res_df['tensor_max_abs_diff'].max():.6f}** (mean: {res_df['tensor_mean_abs_diff'].mean():.6f})",
        f"- FP16 ONNX logit max abs diff: **{res_df['logit_max_abs_diff'].max():.6f}**",
        f"- Top-1 grade agreement: **{res_df['pred_match'].mean() * 100:.2f}%** ({int(res_df['pred_match'].sum())}/{len(res_df)})",
        f"- Referral-flag agreement: **{res_df['ref_match'].mean() * 100:.2f}%** ({int(res_df['ref_match'].sum())}/{len(res_df)})",
    ]
    (args.out_dir / "playwright_fp16_parity_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
