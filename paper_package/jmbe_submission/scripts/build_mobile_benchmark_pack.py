#!/usr/bin/env python3
"""Select a fixed set of diverse public retinal images (IDRiD CC-BY-4.0 & DeepDRiD CC-BY-SA-4.0)
for physical smartphone benchmarking, compute exact Python Fold-0 FP16 ONNX & frozen Quality-Gate
reference outputs, and export `mobile_benchmark_reference_pack.json`.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "ml"))

from src.preprocessing import compute_quality_metrics, normalize_for_model, preprocess_fundus_rgb  # noqa: E402

ONNX_PATH = REPO_ROOT / "pwa" / "public" / "models" / "drscreen_student_fp16.onnx"
META_PATH = REPO_ROOT / "pwa" / "public" / "models" / "model_metadata.json"
TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"
KIT_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "mobile_benchmark_kit"
PACK_IMG_DIR = Path("/tmp/drscreen_datasets/mobile_benchmark_images")

IDRID_GRADING = Path("/tmp/drscreen_datasets/idrid/grading/B. Disease Grading")
F0_IDRID_CSV = Path("/tmp/idrid_fixed/results_idrid_fixed/predictions/Student_KD_fold0_IDRiD_ZeroShot.csv")


def main() -> None:
    KIT_DIR.mkdir(parents=True, exist_ok=True)
    PACK_IMG_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads(META_PATH.read_text())
    temp = float(meta["temperature"])
    ref_t = float(meta["referable_threshold"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    f0_df = pd.read_csv(F0_IDRID_CSV)
    f0_df["ref_score"] = f0_df["p2"] + f0_df["p3"] + f0_df["p4"]

    tr_labels = pd.read_csv(IDRID_GRADING / "2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv")
    te_labels = pd.read_csv(IDRID_GRADING / "2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv")

    # Map row offset -> image file path cleanly
    idrid_paths = {}
    for i, r in tr_labels.iterrows():
        iid = str(r["Image name"]).strip()
        idrid_paths[i] = (f"idrid_train_{iid}", IDRID_GRADING / "1. Original Images/a. Training Set" / f"{iid}.jpg", int(r["Retinopathy grade"]))
    for i, r in te_labels.iterrows():
        iid = str(r["Image name"]).strip()
        idrid_paths[413 + i] = (f"idrid_test_{iid}", IDRID_GRADING / "1. Original Images/b. Testing Set" / f"{iid}.jpg", int(r["Retinopathy grade"]))

    selections = []

    def pick_idrid_row(condition: str, mask: pd.Series, fallback_idx: int | None = None):
        sub = f0_df[mask]
        idx = int(sub.index[0]) if len(sub) else fallback_idx
        if idx is None:
            return
        name, path, tg = idrid_paths[idx]
        selections.append({"id": name, "dataset": "IDRiD", "license": "CC-BY-4.0", "condition": condition, "true_grade": tg, "true_quality": 1, "src_path": path})

    # Fixed diverse IDRiD clinical cases spanning G0-G4 + boundary conditions
    pick_idrid_row("Grade 0 clear non-referable", (f0_df["true_grade"] == 0) & (f0_df["predicted_grade"] == 0) & (f0_df["p0"] > 0.85))
    pick_idrid_row("Grade 1 clear mild non-referable", (f0_df["true_grade"] == 1) & (f0_df["predicted_grade"] == 1) & (f0_df["ref_score"] < 0.30))
    pick_idrid_row("Grade 1 borderline score-only referable (pred<2, score>=t)", (f0_df["predicted_grade"] < 2) & (f0_df["referral_flag"] == 1))
    pick_idrid_row("Grade 2 discordant score<t override (IDRiD_248)", f0_df["image_id"] == "IDRiD_248")
    pick_idrid_row("Grade 2 clear moderate referable", (f0_df["true_grade"] == 2) & (f0_df["predicted_grade"] == 2) & (f0_df["ref_score"] > 0.85))
    pick_idrid_row("Grade 3 severe NPDR (IDRiD_028 reference)", f0_df["image_id"] == "IDRiD_028")
    pick_idrid_row("Grade 4 PDR clear referable", (f0_df["true_grade"] == 4) & (f0_df["predicted_grade"] == 4) & (f0_df["p4"] > 0.6))
    pick_idrid_row("Grade 4 PDR false-negative/undergraded risk", (f0_df["true_grade"] == 4) & (f0_df["predicted_grade"] <= 2))

    # Fixed diverse DeepDRiD quality-gate conditions
    dd_csv = TABLES_DIR / "deepdrid_quality_gate_predictions.csv"
    dd_manifest_script = pd.DataFrame()
    if dd_csv.exists():
        from eval_deepdrid_quality_gate import load_deepdrid_manifest  # type: ignore
        m_df = load_deepdrid_manifest().set_index("image_id")
        dd_df = pd.read_csv(dd_csv)
        # Merge path
        dd_df["src_path"] = dd_df["image_id"].map(m_df["path"])

        def pick_dd(condition: str, cond_mask: pd.Series):
            sub = dd_df[cond_mask]
            if len(sub):
                r = sub.iloc[0]
                selections.append({
                    "id": f"deepdrid_{r['image_id']}",
                    "dataset": "DeepDRiD",
                    "license": "CC-BY-SA-4.0",
                    "condition": condition,
                    "true_grade": int(r["eye_dr_level"]),
                    "true_quality": int(r["overall_quality"]),
                    "src_path": Path(r["src_path"]),
                })

        pick_dd("DeepDRiD gradable clear (OQ=1, passed)", (dd_df["overall_quality"] == 1) & (dd_df["py_passed"]) & (dd_df["canvas_passed"]) & (dd_df["clarity"] >= 8))
        pick_dd("DeepDRiD rejected blur (OQ=0, failed blur)", (dd_df["overall_quality"] == 0) & (dd_df["py_reasons"].str.contains("blur")) & (dd_df["canvas_reasons"].str.contains("blur|motion", regex=True)))
        pick_dd("DeepDRiD rejected underexposed/low-FOV (OQ=0)", (dd_df["overall_quality"] == 0) & (dd_df["py_reasons"].str.contains("underexposed|fov")))
        pick_dd("DeepDRiD rejected glare/overexposed (OQ=0)", (dd_df["overall_quality"] == 0) & (dd_df["py_reasons"].str.contains("glare|overexposed")))
        pick_dd("DeepDRiD gradable borderline FRR (OQ=1, failed gate)", (dd_df["overall_quality"] == 1) & (~dd_df["py_passed"]))
        pick_dd("DeepDRiD ungradable artifact FAR (OQ=0, passed gate)", (dd_df["overall_quality"] == 0) & (dd_df["py_passed"]) & (dd_df["artifact"] >= 8))

    # Deduplicate by id and evaluate Python FP16 ONNX + Frozen Quality Gate on each selected image
    seen = set()
    pack_entries = []
    for item in selections:
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        src = Path(item["src_path"])
        dest_img = PACK_IMG_DIR / f"{item['id']}{src.suffix.lower()}"
        shutil.copy2(src, dest_img)
        bgr = cv2.imread(str(src))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        qm = compute_quality_metrics(rgb)
        prep = preprocess_fundus_rgb(rgb, img_size=224, use_ben_graham=True, sigma_x=10.0, tol=7)
        ten = normalize_for_model(prep)
        logits = sess.run(None, {in_name: ten[None, ...].astype(np.float32)})[0][0]
        z = (logits - logits.max()) / temp
        probs = np.exp(z) / np.sum(np.exp(z))
        pred_grade = int(np.argmax(probs))
        ref_score = float(probs[2:].sum())
        is_ref_unified = bool(pred_grade >= 2 or ref_score >= ref_t)
        sha = hashlib.sha256(dest_img.read_bytes()).hexdigest()[:16]

        pack_entries.append({
            "image_id": item["id"],
            "filename": dest_img.name,
            "dataset": item["dataset"],
            "license": item["license"],
            "condition": item["condition"],
            "image_sha256_prefix": sha,
            "true_grade": item["true_grade"],
            "true_overall_quality": item["true_quality"],
            "expected_quality_pass": bool(qm["passed"]),
            "expected_quality_reasons": str(qm["reasons"]),
            "expected_grade": pred_grade,
            "expected_confidence": round(float(probs[pred_grade]), 6),
            "expected_referable_score": round(ref_score, 6),
            "expected_referable": is_ref_unified,
            "python_fp16_probs": [round(float(x), 6) for x in probs],
        })

    pack_obj = {
        "schema_version": "drscreen_mobile_benchmark_reference_pack_v1",
        "model_file": "drscreen_student_fp16.onnx",
        "model_sha256_prefix": hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest()[:16],
        "temperature": temp,
        "referable_threshold": ref_t,
        "referral_rule_unified": "pred_grade >= 2 OR sum(p2..p4) >= referable_threshold",
        "n_images": len(pack_entries),
        "transfer_dir_note": f"Images copied locally to {PACK_IMG_DIR} for phone gallery upload (excluded from submission ZIP to keep size small & respect license boundaries).",
        "images": pack_entries,
    }
    (KIT_DIR / "mobile_benchmark_reference_pack.json").write_text(json.dumps(pack_obj, indent=2))
    pd.DataFrame(pack_entries).to_csv(KIT_DIR / "mobile_benchmark_reference_pack.csv", index=False)
    print(f"Built {len(pack_entries)}-image public mobile benchmark pack -> {KIT_DIR}")


if __name__ == "__main__":
    main()
