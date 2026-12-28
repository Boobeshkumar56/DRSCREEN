"""Prepare APTOS 2019 & IDRiD datasets, deterministic splits, and optional 224x224 pre-cache."""

import argparse
from pathlib import Path
import cv2
import pandas as pd
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TrainConfig
from src.dataset import build_aptos_5fold_splits, build_idrid_external_csv
from src.preprocessing import preprocess_fundus_rgb


def pre_cache_split(df: pd.DataFrame, cache_dir: Path, cfg: TrainConfig) -> pd.DataFrame:
    """Preprocess and cache 224x224 PNGs once so Colab GPU epochs run 5-10x faster."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy().reset_index(drop=True)
    new_paths = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Pre-caching to {cache_dir.name}"):
        out_path = cache_dir / f"{row['dataset']}_{idx:05d}_{row['image_id']}.png"
        if not out_path.exists():
            bgr = cv2.imread(str(row["image_path"]))
            if bgr is None:
                raise RuntimeError(f"Unreadable image: {row['image_path']}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            proc = preprocess_fundus_rgb(
                rgb,
                img_size=cfg.img_size,
                use_ben_graham=cfg.use_ben_graham,
                sigma_x=cfg.ben_graham_sigma,
                tol=cfg.crop_tolerance,
            )
            cv2.imwrite(str(out_path), cv2.cvtColor(proc, cv2.COLOR_RGB2BGR))
        new_paths.append(str(out_path))
    assert len(set(new_paths)) == len(df), "Duplicate cached file paths detected!"
    df["image_path"] = new_paths
    return df


def write_duplicate_report_md(dup_csv: Path, out_md: Path, total_images: int) -> None:
    """Write human-readable Markdown summary of exact/near duplicates and label conflicts."""
    dup_df = pd.read_csv(dup_csv) if dup_csv.exists() and dup_csv.stat().st_size > 0 else pd.DataFrame()
    lines = [
        "# APTOS 2019 Duplicate & Near-Duplicate Report",
        "",
        f"- Total images: **{total_images}**",
        f"- Multi-image duplicate groups: **{len(dup_df)}**",
    ]
    if not dup_df.empty:
        n_exact = int((dup_df["match_type"] == "exact_md5").sum())
        n_near = int((dup_df["match_type"] != "exact_md5").sum())
        n_extra = int((dup_df["size"] - 1).sum())
        conflicts = dup_df[dup_df["has_label_conflict"] == True]  # noqa: E712
        lines.extend(
            [
                f"- Exact MD5 groups: **{n_exact}**",
                f"- Near-duplicate (pHash) or mixed groups: **{n_near}**",
                f"- Redundant images inside duplicate groups: **{n_extra}**",
                f"- Groups with conflicting labels: **{len(conflicts)}**",
                "",
                "## Groups with Conflicting Labels",
                "",
            ]
        )
        if conflicts.empty:
            lines.append("None.")
        else:
            lines.append(conflicts[["dup_group_id", "size", "match_type", "image_ids", "diagnoses"]].to_markdown(index=False))
    else:
        lines.append("- Groups with conflicting labels: **0**")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build APTOS duplicate-aware 5-fold splits.csv and IDRiD external splits.")
    parser.add_argument("--aptos-csv", type=Path, required=True, help="Path to APTOS train.csv")
    parser.add_argument("--aptos-images", type=Path, required=True, help="Path to APTOS train_images dir")
    parser.add_argument("--idrid-train-csv", type=Path, default=None, help="Optional IDRiD train grading CSV")
    parser.add_argument("--idrid-train-images", type=Path, default=None, help="Optional IDRiD train images dir")
    parser.add_argument("--idrid-test-csv", type=Path, default=None, help="Optional IDRiD test grading CSV")
    parser.add_argument("--idrid-test-images", type=Path, default=None, help="Optional IDRiD test images dir")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"), help="Output splits & cache dir")
    parser.add_argument("--phash-threshold", type=int, default=4, help="Max 64-bit cropped pHash Hamming distance")
    parser.add_argument("--ssim-threshold", type=float, default=0.98, help="Min SSIM on aligned 224x224 crops")
    parser.add_argument("--pre-cache", action="store_true", help="Save preprocessed 224x224 PNGs for fast training")
    args = parser.parse_args()

    cfg = TrainConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    aptos_csv_out = args.out_dir / "splits.csv"
    dup_csv_out = args.out_dir / "duplicate_report.csv"
    dup_md_out = args.out_dir / "duplicate_report.md"

    aptos_df = build_aptos_5fold_splits(
        train_csv=args.aptos_csv,
        img_dir=args.aptos_images,
        out_csv=aptos_csv_out,
        n_splits=cfg.num_folds,
        seed=cfg.seed,
        phash_threshold=args.phash_threshold,
        ssim_threshold=args.ssim_threshold,
        dup_report_csv=dup_csv_out,
    )
    write_duplicate_report_md(dup_csv_out, dup_md_out, total_images=len(aptos_df))

    print("\nAPTOS 2019 Class Distribution:")
    print(aptos_df["diagnosis"].value_counts().sort_index())
    print("\nPer-Fold Split Counts:")
    for k in range(cfg.num_folds):
        counts = aptos_df[f"fold{k}"].value_counts().to_dict()
        print(f"  fold{k}: {counts}")

    if args.pre_cache:
        aptos_df = pre_cache_split(aptos_df, args.out_dir / "cache_aptos", cfg)
        aptos_df.to_csv(args.out_dir / "splits_cached.csv", index=False)
        print(f"Saved pre-cached APTOS splits -> {args.out_dir / 'splits_cached.csv'}")

    csv_list = []
    dir_list = []
    if args.idrid_train_csv and args.idrid_train_images:
        csv_list.append(args.idrid_train_csv)
        dir_list.append(args.idrid_train_images)
    if args.idrid_test_csv and args.idrid_test_images:
        csv_list.append(args.idrid_test_csv)
        dir_list.append(args.idrid_test_images)

    if csv_list:
        idrid_csv_out = args.out_dir / "idrid_external.csv"
        idrid_df = build_idrid_external_csv(tuple(csv_list), tuple(dir_list), idrid_csv_out)
        print("\nIDRiD External Test Class Distribution:")
        print(idrid_df["diagnosis"].value_counts().sort_index())
        if args.pre_cache:
            idrid_df = pre_cache_split(idrid_df, args.out_dir / "cache_idrid", cfg)
            idrid_df.to_csv(args.out_dir / "idrid_external_cached.csv", index=False)
            print(f"Saved pre-cached IDRiD split -> {args.out_dir / 'idrid_external_cached.csv'}")


if __name__ == "__main__":
    main()
