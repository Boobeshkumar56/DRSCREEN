#!/usr/bin/env python3
"""Frozen Quality-Gate validation on DeepDRiD (CC-BY-SA-4.0) + Canvas vs Python consistency.

Evaluates the frozen pre-inference quality gate:
  - Python OpenCV INTER_AREA (`ml/src/preprocessing.py::compute_quality_metrics`)
  - Real Google Chrome HTML5 Canvas (`pwa/src/ml/qualityGate.ts::runQualityGate`)
across all 2,000 expert-graded regular fundus images (500 patients) in DeepDRiD.

Defines ungradable (`Overall quality == 0`) as the rejection target:
  - Sensitivity (ungradable recall) = P(reject | OQ=0)
  - Specificity (gradable retention) = P(accept | OQ=1)
  - False Acceptance Rate (FAR) = P(accept | OQ=0) = 1 - Sensitivity
  - False Rejection Rate (FRR) = P(reject | OQ=1) = 1 - Specificity
Confidence intervals use patient-clustered bootstrap (500 patients, n_boot=2000, seed=42).
"""

import csv
import json
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "ml"))

from src.preprocessing import compute_quality_metrics  # noqa: E402

DEEPDRID_ROOT = Path("/tmp/drscreen_datasets/deepdrid/regular_fundus_images")
TABLES_DIR = REPO_ROOT / "paper_package" / "jmbe_submission" / "tables"
BRIDGE = Path(__file__).resolve().parent / "canvas_quality_gate_bridge.mjs"

N_BOOT = 2000
SEED = 42


def read_xlsx_rows(xlsx_path: Path) -> list[list[str]]:
    with zipfile.ZipFile(xlsx_path) as z:
        sst = []
        ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("x:si", ns):
                sst.append("".join(t.text or "" for t in si.iter(f"{{{ns['x']}}}t")))
        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows = []
        for r in root.findall(".//x:row", ns):
            vals = []
            for c in r.findall("x:c", ns):
                t = c.attrib.get("t", "")
                v = c.find("x:v", ns)
                if v is not None and v.text is not None:
                    vals.append(sst[int(v.text)] if t == "s" else v.text)
                else:
                    vals.append("")
            rows.append(vals)
        return rows


def load_deepdrid_manifest() -> pd.DataFrame:
    records = []

    # 1 & 2. Training (1,200 images, 300 patients) & Validation (400 images, 100 patients)
    for split_name, sub_dir, csv_name in [
        ("train", "regular-fundus-training", "regular-fundus-training.csv"),
        ("validation", "regular-fundus-validation", "regular-fundus-validation.csv"),
    ]:
        split_dir = DEEPDRID_ROOT / sub_dir
        img_index = {
            p.stem: p
            for ext in ("*.jpg", "*.jpeg", "*.png")
            for p in (split_dir / "Images").rglob(ext)
        }
        with open(split_dir / csv_name, newline="") as fh:
            for r in csv.DictReader(fh):
                img_id = r["image_id"].strip()
                p = img_index.get(img_id)
                if p is None:
                    rel_clean = r["image_path"].replace("\\", "/").lstrip("/")
                    cand = DEEPDRID_ROOT / rel_clean
                    if cand.exists():
                        p = cand
                if p is None or not p.exists():
                    raise FileNotFoundError(f"Missing DeepDRiD {split_name} image {img_id}")
                dr_left = r.get("left_eye_DR_Level", "").strip()
                dr_right = r.get("right_eye_DR_Level", "").strip()
                eye_dr = dr_left if dr_left != "" else dr_right
                records.append(
                    {
                        "split": split_name,
                        "patient_id": f"{split_name}_{r['patient_id'].strip()}",
                        "raw_patient_id": r["patient_id"].strip(),
                        "image_id": img_id,
                        "path": str(p),
                        "overall_quality": int(float(r["Overall quality"])),
                        "clarity": float(r["Clarity"]),
                        "field_definition": float(r["Field definition"]),
                        "artifact": float(r["Artifact"]),
                        "eye_dr_level": int(float(eye_dr)) if eye_dr != "" else -1,
                    }
                )

    # 3. Online Challenge 1&2 Evaluation (400 images, 100 patients)
    eval_dir = DEEPDRID_ROOT / "Online-Challenge1&2-Evaluation"
    c1_rows = read_xlsx_rows(eval_dir / "Challenge1_labels.xlsx")
    dr_map = {r[0].strip(): int(float(r[1])) for r in c1_rows[1:] if r and r[0].strip()}

    c2_rows = read_xlsx_rows(eval_dir / "Challenge2_labels.xlsx")
    eval_index = {
        p.stem: p
        for ext in ("*.jpg", "*.jpeg", "*.png")
        for p in (eval_dir / "Images").rglob(ext)
    }
    for r in c2_rows[1:]:
        if not r or not r[0].strip():
            continue
        img_id = r[0].strip()
        raw_pid = img_id.split("_")[0]
        p = eval_index.get(img_id)
        if p is None or not p.exists():
            raise FileNotFoundError(f"Missing DeepDRiD online_eval image {img_id}")
        records.append(
            {
                "split": "online_eval",
                "patient_id": f"eval_{raw_pid}",
                "raw_patient_id": raw_pid,
                "image_id": img_id,
                "path": str(p),
                "overall_quality": int(float(r[1])),
                "artifact": float(r[2]),
                "clarity": float(r[3]),
                "field_definition": float(r[4]),
                "eye_dr_level": dr_map.get(img_id, -1),
            }
        )

    return pd.DataFrame(records)


def gate_metrics(y_ungrad: np.ndarray, y_reject: np.ndarray) -> dict[str, float]:
    n_ungrad = int((y_ungrad == 1).sum())
    n_grad = int((y_ungrad == 0).sum())
    tp = int(((y_ungrad == 1) & (y_reject == 1)).sum())
    fn = int(((y_ungrad == 1) & (y_reject == 0)).sum())  # False Acceptance (bad accepted)
    fp = int(((y_ungrad == 0) & (y_reject == 1)).sum())  # False Rejection (good rejected)
    tn = int(((y_ungrad == 0) & (y_reject == 0)).sum())

    sens = tp / n_ungrad if n_ungrad else float("nan")
    spec = tn / n_grad if n_grad else float("nan")
    far = fn / n_ungrad if n_ungrad else float("nan")
    frr = fp / n_grad if n_grad else float("nan")
    ppv_rej = tp / (tp + fp) if (tp + fp) else float("nan")
    npv_acc = tn / (tn + fn) if (tn + fn) else float("nan")
    bal_acc = 0.5 * (sens + spec)
    acc = (tp + tn) / len(y_ungrad)
    return {
        "n": int(len(y_ungrad)),
        "n_ungradable_oq0": n_ungrad,
        "n_gradable_oq1": n_grad,
        "tp_reject_ungrad": tp,
        "fn_false_accept": fn,
        "fp_false_reject": fp,
        "tn_accept_grad": tn,
        "sensitivity_ungrad": sens,
        "specificity_grad": spec,
        "false_acceptance_rate": far,
        "false_rejection_rate": frr,
        "ppv_reject": ppv_rej,
        "npv_accept": npv_acc,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
    }


def patient_clustered_bootstrap(df: pd.DataFrame, reject_col: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("patient_id", sort=True)]
    n_p = len(groups)
    y_true_list = [g["overall_quality"].to_numpy() == 0 for g in groups]
    y_rej_list = [g[reject_col].to_numpy().astype(bool) for g in groups]

    point = gate_metrics(df["overall_quality"].to_numpy() == 0, df[reject_col].to_numpy().astype(bool))
    keys = [
        "sensitivity_ungrad",
        "specificity_grad",
        "false_acceptance_rate",
        "false_rejection_rate",
        "balanced_accuracy",
        "accuracy",
    ]
    boot_vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        yt = np.concatenate([y_true_list[i] for i in idx])
        yr = np.concatenate([y_rej_list[i] for i in idx])
        m = gate_metrics(yt, yr)
        for k in keys:
            boot_vals[k].append(m[k])

    ci = {}
    for k in keys:
        arr = np.asarray(boot_vals[k], dtype=np.float64)
        ci[k] = {
            "point": float(point[k]),
            "ci95_low": float(np.nanpercentile(arr, 2.5)),
            "ci95_high": float(np.nanpercentile(arr, 97.5)),
        }
    return {"point": point, "n_patients": n_p, "n_boot": n_boot, "seed": seed, "bootstrap_ci": ci}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial p-value for p=0.5
    p_one = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return float(min(1.0, 2.0 * p_one))


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_deepdrid_manifest()
    print(f"Loaded {len(df)} DeepDRiD images across {df['patient_id'].nunique()} patients.")
    print(df.groupby(["split", "overall_quality"]).size())

    # 1. Chrome HTML5 Canvas Quality Gate (pwa/src/ml/qualityGate.ts)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        mpath = tmp / "manifest.json"
        opath = tmp / "chrome_out.json"
        mpath.write_text(json.dumps([{"id": r.image_id, "path": r.path} for r in df.itertuples()]))
        subprocess.run(["node", str(BRIDGE), str(mpath), str(opath)], check=True)
        chrome_map = {r["id"]: r for r in json.loads(opath.read_text())}

    # 2. Python OpenCV INTER_AREA Quality Gate (ml/src/preprocessing.py)
    py_rows = []
    for r in df.itertuples():
        bgr = cv2.imread(r.path)
        if bgr is None:
            raise RuntimeError(f"Failed to read {r.path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        py_res = compute_quality_metrics(rgb)
        ch_res = chrome_map[r.image_id]
        if "error" in ch_res:
            raise RuntimeError(f"Chrome error on {r.image_id}: {ch_res['error']}")

        ch_metrics = ch_res["metrics"]
        ch_issues = ch_res.get("issues", [])
        ch_reasons_str = ch_issues if isinstance(ch_issues, str) else ",".join(ch_issues)
        py_rows.append(
            {
                "split": r.split,
                "patient_id": r.patient_id,
                "image_id": r.image_id,
                "height": int(rgb.shape[0]),
                "width": int(rgb.shape[1]),
                "overall_quality": int(r.overall_quality),
                "is_ungradable": int(r.overall_quality == 0),
                "clarity": float(r.clarity),
                "field_definition": float(r.field_definition),
                "artifact": float(r.artifact),
                "eye_dr_level": int(r.eye_dr_level),
                "py_passed": bool(py_res["passed"]),
                "py_reject": int(not py_res["passed"]),
                "py_reasons": str(py_res["reasons"]),
                "py_coverage": float(py_res["retina_coverage"]),
                "py_brightness": float(py_res["mean_brightness"]),
                "py_overexposed": float(py_res["overexposed_frac"]),
                "py_blur_var": float(py_res["laplacian_var"]),
                "canvas_passed": bool(ch_res["passed"]),
                "canvas_reject": int(not ch_res["passed"]),
                "canvas_reasons": ch_reasons_str,
                "canvas_coverage": float(ch_metrics["retinaCoverage"]),
                "canvas_brightness": float(ch_metrics["meanBrightness"]),
                "canvas_overexposed": float(ch_metrics["overexposedFrac"]),
                "canvas_blur_var": float(ch_metrics["laplacianVar"]),
                "pass_agree": int(bool(py_res["passed"]) == bool(ch_res["passed"])),
            }
        )

    out_df = pd.DataFrame(py_rows)
    out_df.to_csv(TABLES_DIR / "deepdrid_quality_gate_predictions.csv", index=False)

    # 3. Aggregate statistics & patient-clustered bootstrap CIs
    py_overall = patient_clustered_bootstrap(out_df, "py_reject")
    canvas_overall = patient_clustered_bootstrap(out_df, "canvas_reject")

    split_summary = []
    for sp, g in out_df.groupby("split", sort=False):
        split_summary.append(
            {
                "split": sp,
                "python": patient_clustered_bootstrap(g, "py_reject"),
                "canvas": patient_clustered_bootstrap(g, "canvas_reject"),
            }
        )

    # 4. Reason breakdown and DeepDRiD sub-criterion correlation
    reason_counts = {
        "python": {
            "insufficient_retinal_fov": int(out_df["py_reasons"].str.contains("insufficient_retinal_fov", regex=False).sum()),
            "motion_or_focus_blur": int(out_df["py_reasons"].str.contains("motion_or_focus_blur", regex=False).sum()),
            "underexposed": int(out_df["py_reasons"].str.contains("underexposed", regex=False).sum()),
            "overexposed": int(out_df["py_reasons"].str.contains("overexposed", regex=False).sum()),
            "specular_glare": int(out_df["py_reasons"].str.contains("specular_glare", regex=False).sum()),
        },
        "canvas": {
            "low_fov": int(out_df["canvas_reasons"].str.contains("low_fov", regex=False).sum()),
            "blurry": int(out_df["canvas_reasons"].str.contains("blurry", regex=False).sum()),
            "underexposed": int(out_df["canvas_reasons"].str.contains("underexposed", regex=False).sum()),
            "overexposed_glare": int(out_df["canvas_reasons"].str.contains("overexposed_glare", regex=False).sum()),
            "glare_hotspot": int(out_df["canvas_reasons"].str.contains("glare_hotspot", regex=False).sum()),
        },
    }

    # Subgroups among OQ==0
    ungrad = out_df[out_df["overall_quality"] == 0]
    subgroups = {
        "oq0_low_clarity_le4": {
            "n": int((ungrad["clarity"] <= 4).sum()),
            "py_reject_rate": float(ungrad.loc[ungrad["clarity"] <= 4, "py_reject"].mean()) if (ungrad["clarity"] <= 4).any() else None,
            "canvas_reject_rate": float(ungrad.loc[ungrad["clarity"] <= 4, "canvas_reject"].mean()) if (ungrad["clarity"] <= 4).any() else None,
        },
        "oq0_severe_artifact_ge6": {
            "n": int((ungrad["artifact"] >= 6).sum()),
            "py_reject_rate": float(ungrad.loc[ungrad["artifact"] >= 6, "py_reject"].mean()) if (ungrad["artifact"] >= 6).any() else None,
            "canvas_reject_rate": float(ungrad.loc[ungrad["artifact"] >= 6, "canvas_reject"].mean()) if (ungrad["artifact"] >= 6).any() else None,
        },
        "oq0_low_field_le4": {
            "n": int((ungrad["field_definition"] <= 4).sum()),
            "py_reject_rate": float(ungrad.loc[ungrad["field_definition"] <= 4, "py_reject"].mean()) if (ungrad["field_definition"] <= 4).any() else None,
            "canvas_reject_rate": float(ungrad.loc[ungrad["field_definition"] <= 4, "canvas_reject"].mean()) if (ungrad["field_definition"] <= 4).any() else None,
        },
    }

    # 5. Canvas vs Python downsampling consistency
    n_agree = int(out_df["pass_agree"].sum())
    b_py_rej_can_acc = int(((out_df["py_reject"] == 1) & (out_df["canvas_reject"] == 0)).sum())
    c_py_acc_can_rej = int(((out_df["py_reject"] == 0) & (out_df["canvas_reject"] == 1)).sum())
    p_obs = n_agree / len(out_df)
    p_py = float(out_df["py_reject"].mean())
    p_can = float(out_df["canvas_reject"].mean())
    p_exp = p_py * p_can + (1.0 - p_py) * (1.0 - p_can)
    kappa = (p_obs - p_exp) / (1.0 - p_exp) if (1.0 - p_exp) > 0 else 1.0

    consistency = {
        "n": int(len(out_df)),
        "pass_agreement_count": n_agree,
        "pass_agreement_rate": float(p_obs),
        "cohens_kappa": float(kappa),
        "py_reject_canvas_accept": b_py_rej_can_acc,
        "py_accept_canvas_reject": c_py_acc_can_rej,
        "mcnemar_exact_p": mcnemar_exact(b_py_rej_can_acc, c_py_acc_can_rej),
        "metrics_comparison": {},
    }
    for py_col, ch_col, label in [
        ("py_blur_var", "canvas_blur_var", "laplacian_var"),
        ("py_brightness", "canvas_brightness", "mean_brightness"),
        ("py_coverage", "canvas_coverage", "retina_coverage"),
        ("py_overexposed", "canvas_overexposed", "overexposed_frac"),
    ]:
        a = out_df[py_col].to_numpy()
        b = out_df[ch_col].to_numpy()
        diff = b - a
        r = float(np.corrcoef(a, b)[0, 1])
        consistency["metrics_comparison"][label] = {
            "python_mean": float(a.mean()),
            "python_median": float(np.median(a)),
            "canvas_mean": float(b.mean()),
            "canvas_median": float(np.median(b)),
            "mean_signed_diff_canvas_minus_py": float(diff.mean()),
            "mean_abs_diff": float(np.abs(diff).mean()),
            "median_abs_diff": float(np.median(np.abs(diff))),
            "max_abs_diff": float(np.abs(diff).max()),
            "pearson_r": r,
            "canvas_to_py_ratio_median": float(np.median(np.where(a > 1e-6, b / a, 1.0))),
        }

    # Spearman-like Pearson correlations with expert Clarity/Artifact/Field
    expert_corr = {}
    for qm in ("py_blur_var", "canvas_blur_var", "py_brightness", "py_coverage", "py_overexposed"):
        expert_corr[qm] = {
            "pearson_vs_clarity": float(np.corrcoef(out_df[qm], out_df["clarity"])[0, 1]),
            "pearson_vs_artifact": float(np.corrcoef(out_df[qm], out_df["artifact"])[0, 1]),
            "pearson_vs_field": float(np.corrcoef(out_df[qm], out_df["field_definition"])[0, 1]),
            "pearson_vs_oq": float(np.corrcoef(out_df[qm], out_df["overall_quality"])[0, 1]),
        }

    summary = {
        "dataset": "DeepDRiD regular_fundus_images (CC-BY-SA-4.0, Liu et al., Patterns 2022)",
        "thresholds_frozen": {
            "min_coverage": 0.30,
            "min_brightness": 25.0,
            "max_brightness": 230.0,
            "max_overexposed_frac": 0.35,
            "min_blur_var": 35.0,
        },
        "python_inter_area": py_overall,
        "chrome_canvas_high": canvas_overall,
        "by_split": split_summary,
        "failure_reason_counts": reason_counts,
        "ungradable_subgroups": subgroups,
        "canvas_vs_python_consistency": consistency,
        "expert_subscore_correlations": expert_corr,
    }
    (TABLES_DIR / "deepdrid_quality_gate_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
