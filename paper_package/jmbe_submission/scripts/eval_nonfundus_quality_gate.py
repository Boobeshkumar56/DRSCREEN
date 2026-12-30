#!/usr/bin/env python3
"""Separate Quality-Gate evaluation on non-fundus inputs (Python vs Chrome Canvas).

Freezes the production quality-gate thresholds and measures false acceptance /
rejection behavior across real non-fundus photographs, UI screenshots, and
synthetic camera-failure phantoms.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "ml"))

from src.preprocessing import compute_quality_metrics  # noqa: E402

TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"
BRIDGE = Path(__file__).resolve().parent / "canvas_quality_gate_bridge.mjs"
PHANTOM_DIR = Path("/tmp/drscreen_datasets/nonfundus_phantoms")


def build_phantoms() -> list[dict]:
    PHANTOM_DIR.mkdir(parents=True, exist_ok=True)
    specs = []

    # 1. Pure dark / lens-cap frame
    dark = np.full((480, 640, 3), 5, dtype=np.uint8)
    p = PHANTOM_DIR / "phantom_lens_cap_dark.png"
    cv2.imwrite(str(p), dark)
    specs.append({"id": "phantom_lens_cap_dark", "category": "camera_phantom", "path": str(p)})

    # 2. Overexposed flash / ceiling lamp frame
    glare = np.full((480, 640, 3), 252, dtype=np.uint8)
    p = PHANTOM_DIR / "phantom_overexposed_flash.png"
    cv2.imwrite(str(p), glare)
    specs.append({"id": "phantom_overexposed_flash", "category": "camera_phantom", "path": str(p)})

    # 3. Uniform mid-gray wall
    wall = np.full((480, 640, 3), 120, dtype=np.uint8)
    p = PHANTOM_DIR / "phantom_uniform_gray_wall.png"
    cv2.imwrite(str(p), wall)
    specs.append({"id": "phantom_uniform_gray_wall", "category": "camera_phantom", "path": str(p)})

    # 4. Blurred white paper (low texture + soft gradient)
    rng = np.random.default_rng(42)
    paper = np.clip(200 + rng.normal(0, 6, (480, 640, 3)), 0, 255).astype(np.uint8)
    paper = cv2.GaussianBlur(paper, (31, 31), 9.0)
    p = PHANTOM_DIR / "phantom_blurred_paper.png"
    cv2.imwrite(str(p), paper)
    specs.append({"id": "phantom_blurred_paper", "category": "camera_phantom", "path": str(p)})

    # 5. Sharp text page / document scan (normal office-paper luminance ~185 so it tests shape/FOV, not glare)
    doc = np.full((480, 640, 3), 185, dtype=np.uint8)
    for idx, y in enumerate(range(40, 440, 42)):
        cv2.putText(
            doc,
            f"DRScreen Clinic Document Line {idx + 1}: Routine Chart",
            (28, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    p = PHANTOM_DIR / "phantom_text_document.png"
    cv2.imwrite(str(p), doc)
    specs.append({"id": "phantom_text_document", "category": "document_phantom", "path": str(p)})

    # 6. Random Gaussian noise frame (unfocused sensor static)
    noise = rng.integers(30, 210, size=(480, 640, 3), dtype=np.uint8)
    p = PHANTOM_DIR / "phantom_random_noise.png"
    cv2.imwrite(str(p), noise)
    specs.append({"id": "phantom_random_noise", "category": "camera_phantom", "path": str(p)})

    return specs


def collect_nonfundus_inputs() -> list[dict]:
    items = []
    seen_realpaths = set()

    def add_item(item_id: str, category: str, p: Path) -> None:
        rp = str(p.resolve())
        if rp in seen_realpaths:
            return
        seen_realpaths.add(rp)
        items.append({"id": item_id, "category": category, "path": str(p)})

    bg_dir = Path("/usr/share/backgrounds")
    if bg_dir.exists():
        for p in sorted(list(bg_dir.glob("*.jpg")) + list(bg_dir.glob("*.png"))):
            add_item(f"bg_{p.stem}", "natural_scene", p)

    faces_dir = Path("/usr/share/pixmaps/faces")
    if faces_dir.exists():
        for p in sorted(list(faces_dir.rglob("*.jpg")) + list(faces_dir.rglob("*.png"))):
            add_item(f"object_{p.relative_to(faces_dir).with_suffix('').as_posix().replace('/', '_')}", "object_or_portrait", p)

    ss_dir = REPO_ROOT / "paper_package" / "screenshots"
    if ss_dir.exists():
        for p in sorted(ss_dir.glob("*.png")):
            add_item(f"ui_{p.stem}", "ui_screenshot", p)

    for ph in build_phantoms():
        add_item(ph["id"], ph["category"], Path(ph["path"]))
    return items


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    items = collect_nonfundus_inputs()
    print(f"Collected {len(items)} non-fundus inputs.")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        manifest_path = tmp / "manifest.json"
        chrome_out_path = tmp / "chrome_out.json"
        manifest_path.write_text(json.dumps([{"id": x["id"], "path": x["path"]} for x in items]))
        subprocess.run(["node", str(BRIDGE), str(manifest_path), str(chrome_out_path)], check=True)
        chrome_map = {r["id"]: r for r in json.loads(chrome_out_path.read_text())}

    rows = []
    for item in items:
        bgr = cv2.imread(item["path"], cv2.IMREAD_UNCHANGED)
        if bgr is None:
            continue
        if bgr.ndim == 2:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
        elif bgr.shape[2] == 4:
            # Match HTML Canvas transparent-black compositing (CSS canvas starts transparent black rgba(0,0,0,0))
            alpha = (bgr[:, :, 3:4].astype(np.float32) / 255.0)
            rgb = np.clip(cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        py_res = compute_quality_metrics(rgb)
        ch_res = chrome_map[item["id"]]
        py_reasons = py_res["reasons"] if isinstance(py_res["reasons"], str) else ";".join(py_res["reasons"])
        ch_metrics = ch_res.get("metrics", {})
        ch_issues = ch_res.get("issues", [])
        ch_issues_str = ch_issues if isinstance(ch_issues, str) else ",".join(ch_issues)
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
                "py_passed": bool(py_res["passed"]),
                "py_reasons": py_reasons,
                "py_coverage": round(float(py_res["retina_coverage"]), 6),
                "py_brightness": round(float(py_res["mean_brightness"]), 4),
                "py_overexposed": round(float(py_res["overexposed_frac"]), 6),
                "py_blur_var": round(float(py_res["laplacian_var"]), 4),
                "canvas_passed": bool(ch_res["passed"]),
                "canvas_reasons": ch_issues_str,
                "canvas_coverage": round(float(ch_metrics["retinaCoverage"]), 6),
                "canvas_brightness": round(float(ch_metrics["meanBrightness"]), 4),
                "canvas_overexposed": round(float(ch_metrics["overexposedFrac"]), 6),
                "canvas_blur_var": round(float(ch_metrics["laplacianVar"]), 4),
                "pass_agree": bool(py_res["passed"] == ch_res["passed"]),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "nonfundus_quality_gate_results.csv", index=False)

    summary = {
        "n_total": int(len(df)),
        "py_rejected": int((~df["py_passed"]).sum()),
        "py_false_accepted": int(df["py_passed"].sum()),
        "py_rejection_rate": float((~df["py_passed"]).mean()),
        "py_false_accept_rate": float(df["py_passed"].mean()),
        "canvas_rejected": int((~df["canvas_passed"]).sum()),
        "canvas_false_accepted": int(df["canvas_passed"].sum()),
        "canvas_rejection_rate": float((~df["canvas_passed"]).mean()),
        "canvas_false_accept_rate": float(df["canvas_passed"].mean()),
        "canvas_vs_python_agreement": float(df["pass_agree"].mean()),
        "by_category": {},
    }
    for cat, g in df.groupby("category"):
        summary["by_category"][cat] = {
            "n": int(len(g)),
            "py_rejected": int((~g["py_passed"]).sum()),
            "py_false_accepted": int(g["py_passed"].sum()),
            "canvas_rejected": int((~g["canvas_passed"]).sum()),
            "canvas_false_accepted": int(g["canvas_passed"].sum()),
            "agreement": float(g["pass_agree"].mean()),
        }

    (TABLES_DIR / "nonfundus_quality_gate_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
