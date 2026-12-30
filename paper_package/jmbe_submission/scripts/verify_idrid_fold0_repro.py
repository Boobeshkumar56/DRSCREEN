#!/usr/bin/env python3
"""Independently reproduce deployed Fold-0 Student_KD FP16 ONNX inference on all 516 raw IDRiD images
and verify exact agreement against the archived Colab Fold-0 prediction CSV (`Student_KD_fold0_IDRiD_ZeroShot.csv`).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "ml"))

from src.preprocessing import normalize_for_model, preprocess_fundus_rgb  # noqa: E402

ONNX_PATH = REPO_ROOT / "pwa" / "public" / "models" / "drscreen_student_fp16.onnx"
META_PATH = REPO_ROOT / "pwa" / "public" / "models" / "model_metadata.json"
ARCHIVED_CSV = Path("/tmp/idrid_fixed/results_idrid_fixed/predictions/Student_KD_fold0_IDRiD_ZeroShot.csv")
GRADING_ROOT = Path("/tmp/drscreen_datasets/idrid/grading/B. Disease Grading")
TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"


def main() -> None:
    meta = json.loads(META_PATH.read_text())
    temp = float(meta["temperature"])
    ref_t = float(meta["referable_threshold"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    arch = pd.read_csv(ARCHIVED_CSV)
    tr_df = pd.read_csv(GRADING_ROOT / "2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv")
    te_df = pd.read_csv(GRADING_ROOT / "2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv")

    img_paths = [
        GRADING_ROOT / "1. Original Images/a. Training Set" / f"{str(r['Image name']).strip()}.jpg"
        for _, r in tr_df.iterrows()
    ] + [
        GRADING_ROOT / "1. Original Images/b. Testing Set" / f"{str(r['Image name']).strip()}.jpg"
        for _, r in te_df.iterrows()
    ]
    assert len(img_paths) == len(arch) == 516

    rows = []
    for idx, (img_p, (_, ar)) in enumerate(zip(img_paths, arch.iterrows())):
        assert img_p.stem == str(ar["image_id"]).strip()
        if (idx + 1) % 100 == 0 or idx == 0:
            print(f"Repro Fold-0 IDRiD {idx + 1}/516", flush=True)
        bgr = cv2.imread(str(img_p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prep = preprocess_fundus_rgb(rgb, img_size=224, use_ben_graham=True, sigma_x=10.0, tol=7)
        ten = normalize_for_model(prep)
        logits = sess.run(None, {in_name: ten[None, ...].astype(np.float32)})[0][0]
        z = (logits - logits.max()) / temp
        probs = np.exp(z) / np.sum(np.exp(z))
        pg = int(np.argmax(probs))
        rs = float(probs[2:].sum())
        ref_u = int(pg >= 2 or rs >= ref_t)

        arch_logits = np.array([ar[f"logit{i}"] for i in range(5)], dtype=np.float32)
        arch_probs = np.array([ar[f"p{i}"] for i in range(5)], dtype=np.float32)
        max_l_diff = float(np.max(np.abs(logits - arch_logits)))
        max_p_diff = float(np.max(np.abs(probs - arch_probs)))

        rows.append({
            "row_idx": idx,
            "image_id": img_p.stem,
            "true_grade": int(ar["true_grade"]),
            "arch_pred": int(ar["predicted_grade"]),
            "onnx_pred": pg,
            "pred_match": int(pg == int(ar["predicted_grade"])),
            "arch_ref": int(ar["referral_flag"]),
            "onnx_ref": ref_u,
            "ref_match": int(ref_u == int(ar["referral_flag"])),
            "max_logit_diff": max_l_diff,
            "max_prob_diff": max_p_diff,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES_DIR / "idrid_fold0_fp16_repro_516.csv", index=False)
    summary = {
        "n": int(len(out_df)),
        "top1_match_count": int(out_df["pred_match"].sum()),
        "top1_match_rate": float(out_df["pred_match"].mean()),
        "referral_match_count": int(out_df["ref_match"].sum()),
        "referral_match_rate": float(out_df["ref_match"].mean()),
        "max_logit_abs_diff": float(out_df["max_logit_diff"].max()),
        "mean_logit_abs_diff": float(out_df["max_logit_diff"].mean()),
        "max_prob_abs_diff": float(out_df["max_prob_diff"].max()),
        "mean_prob_abs_diff": float(out_df["max_prob_diff"].mean()),
    }
    (TABLES_DIR / "idrid_fold0_fp16_repro_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
