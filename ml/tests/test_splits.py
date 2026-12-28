"""Tests proving duplicate-aware 5-fold split isolation and unified referral rule behavior."""

from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import build_aptos_5fold_splits
from src.metrics import compute_all_metrics, compute_referral_flags, fit_referral_threshold


def _make_synthetic_fundus(path: Path, seed: int, brightness_shift: int = 0) -> None:
    rng = np.random.default_rng(seed)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.circle(img, (64, 64), 48, (120 + brightness_shift, 80, 50), -1)
    # Add deterministic pattern so each base image has a distinct pHash
    for _ in range(12):
        x, y = int(rng.integers(32, 96)), int(rng.integers(32, 96))
        r = int(rng.integers(3, 9))
        c = (int(rng.integers(40, 220)), int(rng.integers(40, 220)), int(rng.integers(40, 220)))
        cv2.circle(img, (x, y), r, c, -1)
    cv2.imwrite(str(path), img)


def test_no_image_or_duplicate_group_crosses_splits(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rows = []

    # Create 75 distinct images across 5 classes (15 per class so n_splits=10 inner split is valid)
    for i in range(75):
        img_id = f"img_{i:03d}"
        _make_synthetic_fundus(img_dir / f"{img_id}.png", seed=1000 + i)
        rows.append({"id_code": img_id, "diagnosis": i % 5})

    # Add 3 exact MD5 duplicates of img_000 (one with conflicting label!)
    src_bytes = (img_dir / "img_000.png").read_bytes()
    for j in range(3):
        dup_id = f"exact_dup_{j}"
        (img_dir / f"{dup_id}.png").write_bytes(src_bytes)
        rows.append({"id_code": dup_id, "diagnosis": 0 if j < 2 else 3})

    # Add 2 near-duplicates (slight brightness shift) of img_001
    for j in range(2):
        near_id = f"near_dup_{j}"
        _make_synthetic_fundus(img_dir / f"{near_id}.png", seed=1001, brightness_shift=2 + j)
        rows.append({"id_code": near_id, "diagnosis": 1})

    train_csv = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(train_csv, index=False)

    splits_csv = tmp_path / "splits.csv"
    dup_csv = tmp_path / "duplicate_report.csv"
    df = build_aptos_5fold_splits(
        train_csv=train_csv,
        img_dir=img_dir,
        out_csv=splits_csv,
        n_splits=5,
        seed=42,
        phash_threshold=4,
        ssim_threshold=0.98,
        dup_report_csv=dup_csv,
    )

    assert len(df) == 80
    assert df["image_id"].nunique() == 80

    # Exact duplicate group + near duplicate group must be detected
    dup_df = pd.read_csv(dup_csv)
    assert len(dup_df) >= 2
    assert dup_df["has_label_conflict"].any()

    # Exact duplicates must share the exact same dup_group_id
    exact_group_ids = df[df["image_id"].isin(["img_000", "exact_dup_0", "exact_dup_1", "exact_dup_2"])]["dup_group_id"]
    assert exact_group_ids.nunique() == 1

    # Near duplicates must share the exact same dup_group_id with img_001
    near_group_ids = df[df["image_id"].isin(["img_001", "near_dup_0", "near_dup_1"])]["dup_group_id"]
    assert near_group_ids.nunique() == 1

    # Prove NO image and NO dup_group_id crosses splits within any fold
    for k in range(5):
        col = f"fold{k}"
        splits = set(df[col].unique())
        assert splits == {"train", "selection", "calibration", "test"}

        # Check disjoint image_ids
        seen_ids = set()
        seen_groups = set()
        for split_name in ("train", "selection", "calibration", "test"):
            sub = df[df[col] == split_name]
            ids = set(sub["image_id"])
            groups = set(sub["dup_group_id"])
            assert seen_ids.isdisjoint(ids), f"Image leaked across splits in {col}"
            assert seen_groups.isdisjoint(groups), f"Duplicate group leaked across splits in {col}"
            seen_ids.update(ids)
            seen_groups.update(groups)


def test_unified_referral_rule_and_threshold_fitting() -> None:
    probs = np.array(
        [
            [0.80, 0.15, 0.03, 0.01, 0.01],  # G0: argmax=0, sum=0.05
            [0.10, 0.45, 0.25, 0.15, 0.05],  # G2: argmax=1, sum=0.45
            [0.05, 0.40, 0.30, 0.15, 0.10],  # G2: argmax=1, sum=0.55
            [0.25, 0.26, 0.30, 0.10, 0.09],  # G2: argmax=2, sum=0.49 (caught by argmax>=2!)
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 2, 2, 2], dtype=np.int64)

    flags_05, pred, score = compute_referral_flags(probs, threshold=0.5)
    assert pred.tolist() == [0, 1, 1, 2]
    assert flags_05.tolist() == [0, 0, 1, 1]  # sample 3 caught by argmax>=2 even though sum=0.49<0.5

    best_t, sens, _ = fit_referral_threshold(probs, labels, target_sensitivity=0.95)
    assert best_t is not None
    assert np.isclose(best_t, 0.45, atol=1e-5)
    assert sens == 1.0

    m = compute_all_metrics(labels, probs, referable_threshold=best_t)
    assert m["ref_sensitivity"] == 1.0
    assert m["ref_sensitivity_t05"] == round(2 / 3, 4)
