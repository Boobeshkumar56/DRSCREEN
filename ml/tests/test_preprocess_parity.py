"""Test 1:1 Python vs TypeScript preprocessing parity on 50 synthetic retinal images."""

import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def test_python_ts_preprocessing_parity_50_images(tmp_path: Path) -> None:
    img_dir = tmp_path / "synthetic_fundus"
    img_dir.mkdir()
    rng = np.random.default_rng(42)

    for i in range(50):
        # Varying aspect ratios & dark borders to exercise full-res crop, pad_to_square, and area resize
        h = int(rng.integers(320, 560))
        w = int(rng.integers(360, 640))
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cx, cy = w // 2 + int(rng.integers(-15, 16)), h // 2 + int(rng.integers(-15, 16))
        rad = min(h, w) // 3
        cv2.circle(img, (cx, cy), rad, (140, 90, 60), -1)
        for _ in range(10):
            px = int(rng.integers(cx - rad // 2, cx + rad // 2))
            py = int(rng.integers(cy - rad // 2, cy + rad // 2))
            cv2.circle(img, (px, py), int(rng.integers(3, 10)), (200, 160, 80), -1)
        cv2.imwrite(str(img_dir / f"syn_{i:02d}.png"), img)

    out_dir = tmp_path / "parity_out"
    script = Path(__file__).resolve().parents[1] / "scripts" / "compare_py_ts_preprocess.py"
    onnx_path = Path(__file__).resolve().parents[1] / "export_bundle" / "drscreen_student_fp32.onnx"

    cmd = [
        sys.executable,
        str(script),
        "--images-dir",
        str(img_dir),
        "--num-images",
        "50",
        "--out-dir",
        str(out_dir),
    ]
    if onnx_path.exists():
        cmd.extend(["--onnx", str(onnx_path)])

    subprocess.run(cmd, check=True)
    df = pd.read_csv(out_dir / "preprocessing_match_50.csv")
    assert len(df) == 50
    assert df["pixel_exact_match_frac"].mean() >= 0.95
    assert df["pixel_mean_abs_diff"].mean() < 0.2
    assert df["tensor_mean_abs_diff"].mean() < 0.005
    if "pred_match" in df.columns:
        assert df["pred_match"].mean() >= 0.98
