"""Dataset loading, duplicate-aware stratified group splitting, and PyTorch Dataset for APTOS 2019 & IDRiD."""

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, WeightedRandomSampler

from .preprocessing import crop_image_from_gray, normalize_for_model, pad_to_square, preprocess_fundus_rgb


def resolve_image_path(base_dir: Path, image_id: str) -> Path:
    """Resolve image path supporting .png, .jpg, .jpeg extensions."""
    direct = base_dir / image_id
    if direct.exists():
        return direct
    for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"):
        candidate = base_dir / f"{image_id}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not locate image '{image_id}' inside {base_dir}")


def compute_md5(file_path: Path) -> str:
    """Compute exact MD5 hex digest of an image file."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_cropped_gray_224(img_path: Path, crop_tol: int = 7) -> np.ndarray:
    """Load plain RGB image, crop black borders, square-pad, resize to 224x224, and return uint8 grayscale."""
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise RuntimeError(f"Unreadable image for duplicate check: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cropped = crop_image_from_gray(rgb, tol=crop_tol)
    squared = pad_to_square(cropped)
    resized = cv2.resize(squared, (224, 224), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)


def phash64_from_gray(gray_224: np.ndarray) -> int:
    """Compute 64-bit DCT perceptual hash (pHash) on a cropped plain-resized grayscale image."""
    resized = cv2.resize(gray_224, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8]
    # Exclude DC component [0, 0] for median calculation
    ac = low_freq.flatten()[1:]
    med = float(np.median(ac))
    bits = (low_freq.flatten() > med).astype(np.uint64)
    val = np.uint64(0)
    for idx, b in enumerate(bits):
        if b:
            val |= np.uint64(1) << np.uint64(idx)
    return int(val)


def ssim_gray(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) between two aligned uint8 grayscale crops."""
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1_sq = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu1_sq
    sig2_sq = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu2_sq
    sig12 = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu1_mu2
    num = (2 * mu1_mu2 + c1) * (2 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    return float(np.mean(num / den))


def find_duplicate_groups(
    df: pd.DataFrame,
    phash_threshold: int = 4,
    ssim_threshold: float = 0.98,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Identify exact (MD5) and SSIM-confirmed near-duplicate (cropped pHash) groups via Union-Find.

    Rule: MD5 match OR (phash_dist <= phash_threshold AND SSIM >= ssim_threshold).
    """
    n = len(df)
    md5s: List[str] = []
    grays = np.zeros((n, 224, 224), dtype=np.uint8)
    phashes = np.zeros(n, dtype=np.uint64)
    for i, path_str in enumerate(df["image_path"]):
        p = Path(path_str)
        md5s.append(compute_md5(p))
        g = compute_cropped_gray_224(p)
        grays[i] = g
        phashes[i] = np.uint64(phash64_from_gray(g))

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1. Exact MD5 matches (always kept)
    md5_seen: Dict[str, int] = {}
    for i, m in enumerate(md5s):
        if m in md5_seen:
            union(md5_seen[m], i)
        else:
            md5_seen[m] = i

    # 2. Cropped pHash candidates confirmed by SSIM on aligned 224x224 grayscale crops
    popcount_lut = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)
    for i in range(n - 1):
        xor_vals = np.bitwise_xor(phashes[i], phashes[i + 1 :])
        bytes_view = xor_vals.view(np.uint8).reshape(-1, 8)
        dists = popcount_lut[bytes_view].sum(axis=1)
        matches = np.where(dists <= phash_threshold)[0]
        for offset in matches:
            j = i + 1 + int(offset)
            if md5s[i] == md5s[j]:
                continue
            if ssim_gray(grays[i], grays[j]) >= ssim_threshold:
                union(i, j)

    # Normalize group IDs deterministically
    comp_map: Dict[int, int] = {}
    group_ids = []
    for i in range(n):
        root = find(i)
        if root not in comp_map:
            comp_map[root] = len(comp_map)
        group_ids.append(comp_map[root])

    out = df.copy()
    out["md5"] = md5s
    out["phash"] = [f"{int(h):016x}" for h in phashes]
    out["dup_group_id"] = group_ids

    # Build duplicate report for all groups with >= 2 images
    report_rows = []
    for gid, grp in out.groupby("dup_group_id"):
        if len(grp) < 2:
            continue
        unique_md5 = grp["md5"].nunique()
        unique_labels = sorted(grp["diagnosis"].unique().tolist())
        match_type = "exact_md5" if unique_md5 == 1 else "near_phash_or_mixed"
        report_rows.append(
            {
                "dup_group_id": int(gid),
                "size": int(len(grp)),
                "match_type": match_type,
                "image_ids": "|".join(grp["image_id"].astype(str).tolist()),
                "diagnoses": "|".join(grp["diagnosis"].astype(str).tolist()),
                "has_label_conflict": len(unique_labels) > 1,
                "md5s": "|".join(grp["md5"].unique().tolist()),
                "phashes": "|".join(grp["phash"].unique().tolist()),
            }
        )

    dup_report_df = pd.DataFrame(
        report_rows,
        columns=[
            "dup_group_id",
            "size",
            "match_type",
            "image_ids",
            "diagnoses",
            "has_label_conflict",
            "md5s",
            "phashes",
        ],
    )
    return out, dup_report_df


def assign_group_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign duplicate-group-aware outer_fold and per-fold train/selection/calibration/test splits.

    Requires columns: `diagnosis`, `dup_group_id`.
    """
    out = df.copy().reset_index(drop=True)
    sgkf_outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out["outer_fold"] = -1
    for fold_idx, (_, test_idx) in enumerate(sgkf_outer.split(out, out["diagnosis"], out["dup_group_id"])):
        out.loc[test_idx, "outer_fold"] = fold_idx

    # For each outer fold k, split the remaining 4 folds into:
    #   selection (~10% of remaining), calibration (~10% of remaining), train (~80% of remaining)
    # using StratifiedGroupKFold(n_splits=10) so no dup_group_id ever crosses splits.
    for k in range(n_splits):
        col = f"fold{k}"
        out[col] = ""
        test_mask = out["outer_fold"] == k
        out.loc[test_mask, col] = "test"

        rest_idx = out.index[~test_mask].to_numpy()
        rest_df = out.loc[rest_idx]
        sgkf_inner = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed + k)
        for inner_fold, (_, val_pos) in enumerate(
            sgkf_inner.split(rest_df, rest_df["diagnosis"], rest_df["dup_group_id"])
        ):
            target_idx = rest_idx[val_pos]
            if inner_fold == 0:
                out.loc[target_idx, col] = "selection"
            elif inner_fold == 1:
                out.loc[target_idx, col] = "calibration"
            else:
                out.loc[target_idx, col] = "train"

    return out


def build_aptos_5fold_splits(
    train_csv: Path,
    img_dir: Path,
    out_csv: Path,
    n_splits: int = 5,
    seed: int = 42,
    phash_threshold: int = 4,
    ssim_threshold: float = 0.98,
    dup_report_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Create deterministic, duplicate-group-aware stratified 5-fold splits.csv for APTOS 2019."""
    df = pd.read_csv(train_csv)
    if "id_code" not in df.columns or "diagnosis" not in df.columns:
        raise ValueError(f"Expected columns ['id_code', 'diagnosis'] in {train_csv}, got {list(df.columns)}")

    df = df.copy()
    df["image_id"] = df["id_code"].astype(str)
    df["image_path"] = df["image_id"].apply(lambda x: str(resolve_image_path(img_dir, x)))
    df["diagnosis"] = df["diagnosis"].astype(int)
    df["dataset"] = "aptos2019"

    df, dup_report_df = find_duplicate_groups(
        df, phash_threshold=phash_threshold, ssim_threshold=ssim_threshold
    )
    df = assign_group_splits(df, n_splits=n_splits, seed=seed)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fold_cols = [f"fold{k}" for k in range(n_splits)]
    cols = ["image_id", "image_path", "diagnosis", "md5", "phash", "dup_group_id", "outer_fold", *fold_cols, "dataset"]
    df[cols].to_csv(out_csv, index=False)

    if dup_report_csv is not None:
        dup_report_csv.parent.mkdir(parents=True, exist_ok=True)
        dup_report_df.to_csv(dup_report_csv, index=False)

    return df[cols]


def build_idrid_external_csv(
    labels_csvs: Tuple[Path, ...],
    img_dirs: Tuple[Path, ...],
    out_csv: Path,
) -> pd.DataFrame:
    """Normalize IDRiD grading CSV(s) into unified external test schema."""
    rows = []
    for csv_path, img_dir in zip(labels_csvs, img_dirs):
        if not csv_path.exists():
            continue
        raw = pd.read_csv(csv_path)
        raw.columns = [c.strip() for c in raw.columns]
        id_col = next((c for c in raw.columns if "image" in c.lower()), raw.columns[0])
        grade_col = next((c for c in raw.columns if "retinopathy" in c.lower() or "grade" in c.lower()), raw.columns[1])

        for _, r in raw.iterrows():
            img_id = str(r[id_col]).strip()
            grade_val = r[grade_col]
            if pd.isna(grade_val):
                continue
            try:
                img_path = resolve_image_path(img_dir, img_id)
            except FileNotFoundError:
                continue
            rows.append(
                {
                    "image_id": img_id,
                    "image_path": str(img_path),
                    "diagnosis": int(grade_val),
                    "fold": -1,
                    "dataset": "idrid",
                }
            )

    if not rows:
        raise RuntimeError("No valid IDRiD samples found. Check CSV paths and image directories.")

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def compute_class_weights(labels: np.ndarray, num_classes: int = 5, power: float = 0.5) -> torch.Tensor:
    """Smoothed inverse-frequency class weights to combat severe DR grade imbalance."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = (counts.sum() / counts) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(labels: np.ndarray, num_classes: int = 5, power: float = 0.5) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler for balanced mini-batches."""
    cw = compute_class_weights(labels, num_classes=num_classes, power=power).numpy()
    sample_weights = cw[labels]
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(labels), replacement=True)


class DRDataset(Dataset):
    """PyTorch Dataset supporting raw fundus images or pre-cached 224x224 preprocessed images."""

    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int = 224,
        use_ben_graham: bool = True,
        ben_graham_sigma: float = 10.0,
        crop_tolerance: int = 7,
        is_pre_cached: bool = False,
        augment_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        self.use_ben_graham = use_ben_graham
        self.ben_graham_sigma = ben_graham_sigma
        self.crop_tolerance = crop_tolerance
        self.is_pre_cached = is_pre_cached
        self.augment_fn = augment_fn

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        path = str(row["image_path"])
        bgr = cv2.imread(path)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if not self.is_pre_cached:
            rgb = preprocess_fundus_rgb(
                rgb,
                img_size=self.img_size,
                use_ben_graham=self.use_ben_graham,
                sigma_x=self.ben_graham_sigma,
                tol=self.crop_tolerance,
            )

        if self.augment_fn is not None:
            rgb = self.augment_fn(rgb)

        tensor = torch.from_numpy(normalize_for_model(rgb))
        label = int(row["diagnosis"])
        return tensor, label
