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
from .metrics import compute_all_metrics, fit_referral_threshold, fit_temperature_scaling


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
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Build train, selection, calibration, and test DataLoaders for the requested CV fold."""
    df = pd.read_csv(splits_csv)
    fold_col = f"fold{fold}"
    if fold_col not in df.columns:
        raise ValueError(f"Expected split column '{fold_col}' in {splits_csv}; found {list(df.columns)}")

    train_df = df[df[fold_col] == "train"].reset_index(drop=True)
    selection_df = df[df[fold_col] == "selection"].reset_index(drop=True)
    calibration_df = df[df[fold_col] == "calibration"].reset_index(drop=True)
    test_df = df[df[fold_col] == "test"].reset_index(drop=True)

    train_ds = DRDataset(
        train_df,
        img_size=img_size,
        use_ben_graham=use_ben_graham,
        is_pre_cached=is_pre_cached,
        augment_fn=build_train_augmentations(img_size=img_size),
    )
    eval_ds_kwargs = dict(
        img_size=img_size,
        use_ben_graham=use_ben_graham,
        is_pre_cached=is_pre_cached,
        augment_fn=None,
    )
    selection_ds = DRDataset(selection_df, **eval_ds_kwargs)
    calibration_ds = DRDataset(calibration_df, **eval_ds_kwargs)
    test_ds = DRDataset(test_df, **eval_ds_kwargs)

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

    selection_loader = DataLoader(
        selection_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    calibration_loader = DataLoader(
        calibration_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, selection_loader, calibration_loader, test_loader, class_weights


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
    referable_threshold: float = 0.5,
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
    metrics = compute_all_metrics(labels_np, probs, referable_threshold=referable_threshold)
    return metrics, logits_np, labels_np


def run_training_loop(
    model: nn.Module,
    train_loader: DataLoader,
    selection_loader: DataLoader,
    calibration_loader: DataLoader,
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
    resume: bool = True,
) -> Dict[str, object]:
    """Unified training loop with per-epoch resume checkpoints, selection-only model choice, and calibration-only T/t."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    best_qwk = -1.0
    best_metrics: Dict[str, object] = {}
    best_ckpt = out_dir / f"{run_name}_best.pt"
    last_ckpt = out_dir / f"{run_name}_last.pt"
    log_csv = out_dir / f"{run_name}_log.csv"
    history = []
    start_epoch = 1

    if resume and last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        best_qwk = float(state.get("best_qwk", -1.0))
        best_metrics = state.get("best_metrics", {})
        history = state.get("history", [])
        start_epoch = int(state["epoch"]) + 1
        print(f"[{run_name}] Resuming from epoch {start_epoch}/{epochs} (best_selection_qwk={best_qwk:.4f})")

    for epoch in range(start_epoch, epochs + 1):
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
        sel_metrics, _, _ = evaluate_model(model, selection_loader, device)

        epoch_record = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_loss": round(train_loss, 4),
            "sel_qwk": sel_metrics["qwk"],
            "sel_acc": sel_metrics["accuracy"],
            "sel_ref_sens": sel_metrics["ref_sensitivity"],
            "sel_ref_auroc": sel_metrics["ref_auroc"],
        }
        history.append(epoch_record)
        pd.DataFrame(history).to_csv(log_csv, index=False)

        print(
            f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"Sel-QWK={sel_metrics['qwk']:.4f} | Sel-Acc={sel_metrics['accuracy']:.4f} | "
            f"Sel-RefSens={sel_metrics['ref_sensitivity']:.4f} | Sel-RefAUROC={sel_metrics['ref_auroc']:.4f}"
        )

        if float(sel_metrics["qwk"]) > best_qwk:
            best_qwk = float(sel_metrics["qwk"])
            best_metrics = sel_metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone_name": backbone_name,
                    "img_size": img_size,
                    "num_classes": 5,
                    "epoch": epoch,
                    "selection_metrics": sel_metrics,
                    "extra_meta": extra_meta or {},
                },
                best_ckpt,
            )

        # Save resumable state after every epoch (Rule 4)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_qwk": best_qwk,
                "best_metrics": best_metrics,
                "history": history,
            },
            last_ckpt,
        )

    # Reload best selection checkpoint and fit Temperature & Referral Threshold on calibration_loader ONLY
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    _, cal_logits, cal_labels = evaluate_model(model, calibration_loader, device)
    best_temp, ece_before, ece_after = fit_temperature_scaling(cal_logits, cal_labels)

    cal_probs = torch.softmax(torch.tensor(cal_logits) / best_temp, dim=-1).numpy()
    best_t, cal_sens_at_t, cal_spec_at_t = fit_referral_threshold(cal_probs, cal_labels, target_sensitivity=0.95)
    threshold_achieved_095 = best_t is not None
    effective_t = best_t if best_t is not None else 0.5

    ckpt["temperature"] = best_temp
    ckpt["ece_before_temp"] = ece_before
    ckpt["ece_after_temp"] = ece_after
    ckpt["referral_threshold"] = effective_t
    ckpt["referral_threshold_achieved_095"] = threshold_achieved_095
    ckpt["cal_ref_sens_at_t"] = cal_sens_at_t
    ckpt["cal_ref_spec_at_t"] = cal_spec_at_t
    torch.save(ckpt, best_ckpt)

    summary = {
        "run_name": run_name,
        "backbone_name": backbone_name,
        "best_epoch": ckpt["epoch"],
        "temperature": best_temp,
        "ece_before_cal": ece_before,
        "ece_after_cal": ece_after,
        "referral_threshold": effective_t,
        "referral_threshold_achieved_095": threshold_achieved_095,
        "cal_ref_sens_at_t": cal_sens_at_t,
        "cal_ref_spec_at_t": cal_spec_at_t,
        "best_selection_metrics": best_metrics,
        "history": history,
        "checkpoint": str(best_ckpt),
    }
    with open(out_dir / f"{run_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    t_msg = f"t={effective_t:.4f}" if threshold_achieved_095 else "NO t achieved >=0.95 sens (fallback t=0.5)"
    print(
        f"\nSaved best checkpoint: {best_ckpt} | Best Sel-QWK={best_qwk:.4f} | "
        f"Cal Temp={best_temp} (ECE {ece_before:.4f} -> {ece_after:.4f}) | Cal {t_msg}"
    )
    return summary
