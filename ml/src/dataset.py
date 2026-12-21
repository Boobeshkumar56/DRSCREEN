"""Dataset loading, stratified splitting, and PyTorch Dataset for APTOS 2019 & IDRiD."""

from pathlib import Path
from typing import Callable, Optional, Tuple
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, WeightedRandomSampler

from .preprocessing import normalize_for_model, preprocess_fundus_rgb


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


def build_aptos_5fold_splits(
    train_csv: Path,
    img_dir: Path,
    out_csv: Path,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic stratified 5-fold CSV for APTOS 2019."""
    df = pd.read_csv(train_csv)
    if "id_code" not in df.columns or "diagnosis" not in df.columns:
        raise ValueError(f"Expected columns ['id_code', 'diagnosis'] in {train_csv}, got {list(df.columns)}")

    df = df.copy()
    df["image_id"] = df["id_code"].astype(str)
    df["image_path"] = df["image_id"].apply(lambda x: str(resolve_image_path(img_dir, x)))
    df["diagnosis"] = df["diagnosis"].astype(int)
    df["dataset"] = "aptos2019"

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["diagnosis"])):
        df.loc[val_idx, "fold"] = fold_idx

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = ["image_id", "image_path", "diagnosis", "fold", "dataset"]
    df[cols].to_csv(out_csv, index=False)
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
