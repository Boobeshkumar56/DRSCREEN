"""Shared training, validation, and checkpoint utilities for Teacher and Student models."""

import json
import random
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augmentations import build_train_augmentations
from .dataset import DRDataset, compute_class_weights, make_weighted_sampler
from .metrics import compute_all_metrics, fit_temperature_scaling


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_dataloaders(
    splits_csv: Path,
    fold: int,
    img_size: int,
    batch_size: int,
    num_workers: int,
    use_ben_graham: bool,
    is_pre_cached: bool,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame, torch.Tensor]:
    """Build train & validation DataLoaders for the requested CV fold."""
    df = pd.read_csv(splits_csv)
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    val_df = df[df["fold"] == fold].reset_index(drop=True)

    train_ds = DRDataset(
        train_df,
        img_size=img_size,
        use_ben_graham=use_ben_graham,
        is_pre_cached=is_pre_cached,
        augment_fn=build_train_augmentations(img_size=img_size),
    )
    val_ds = DRDataset(
        val_df,
        img_size=img_size,
        use_ben_graham=use_ben_graham,
        is_pre_cached=is_pre_cached,
        augment_fn=None,
    )

    labels = train_df["diagnosis"].to_numpy(dtype=np.int64)
    class_weights = compute_class_weights(labels)

    if use_weighted_sampler:
        sampler = make_weighted_sampler(labels)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, train_df, val_df, class_weights


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """Run inference and return (metrics_dict, raw_logits, ground_truth_labels)."""
    model.eval()
    all_logits = []
    all_labels = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(images)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    probs = torch.softmax(torch.tensor(logits_np) / temperature, dim=-1).numpy()
    metrics = compute_all_metrics(labels_np, probs)
    return metrics, logits_np, labels_np


def run_training_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epochs: int,
    device: torch.device,
    out_dir: Path,
    run_name: str,
    step_loss_fn,
    backbone_name: str,
    img_size: int,
    extra_meta: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Unified training loop tracking best QWK checkpoint and fitting Temperature Scaling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    best_qwk = -1.0
    best_metrics: Dict[str, object] = {}
    best_ckpt = out_dir / f"{run_name}_best.pt"
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"[{run_name}] Epoch {epoch}/{epochs}", leave=False)
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                loss = step_loss_fn(model, images, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1
            pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)
        val_metrics, val_logits, val_labels = evaluate_model(model, val_loader, device)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_qwk": val_metrics["qwk"],
            "val_acc": val_metrics["accuracy"],
            "val_ref_sens": val_metrics["ref_sensitivity"],
            "val_ref_auroc": val_metrics["ref_auroc"],
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"QWK={val_metrics['qwk']:.4f} | Acc={val_metrics['accuracy']:.4f} | "
            f"RefSens={val_metrics['ref_sensitivity']:.4f} | RefAUROC={val_metrics['ref_auroc']:.4f}"
        )

        if float(val_metrics["qwk"]) > best_qwk:
            best_qwk = float(val_metrics["qwk"])
            best_metrics = val_metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone_name": backbone_name,
                    "img_size": img_size,
                    "num_classes": 5,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "extra_meta": extra_meta or {},
                },
                best_ckpt,
            )

    # Reload best checkpoint and fit validation Temperature Scaling
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    _, val_logits, val_labels = evaluate_model(model, val_loader, device)
    best_temp, ece_before, ece_after = fit_temperature_scaling(val_logits, val_labels)

    ckpt["temperature"] = best_temp
    ckpt["ece_before_temp"] = ece_before
    ckpt["ece_after_temp"] = ece_after
    torch.save(ckpt, best_ckpt)

    summary = {
        "run_name": run_name,
        "backbone_name": backbone_name,
        "best_epoch": ckpt["epoch"],
        "temperature": best_temp,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "best_val_metrics": best_metrics,
        "history": history,
        "checkpoint": str(best_ckpt),
    }
    with open(out_dir / f"{run_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nSaved best checkpoint: {best_ckpt} | Best QWK={best_qwk:.4f} | "
        f"Temp={best_temp} (ECE {ece_before:.4f} -> {ece_after:.4f})"
    )
    return summary
