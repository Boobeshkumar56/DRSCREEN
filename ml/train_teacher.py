"""Phase 1: Train high-capacity Teacher CNN (e.g., ResNet152 / EfficientNet-B4) on APTOS 2019."""

import argparse
from pathlib import Path
import torch

from src.config import TrainConfig
from src.losses import FocalCrossEntropyLoss
from src.models import DRClassifier
from src.trainer_utils import make_dataloaders, run_training_loop, seed_everything


def main() -> None:
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Train Teacher model for DRScreen Knowledge Distillation.")
    parser.add_argument("--splits-csv", type=Path, required=True, help="APTOS 5-fold CSV path")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/teacher"))
    parser.add_argument("--backbone", type=str, default=cfg.teacher_backbone)
    parser.add_argument("--fold", type=int, default=cfg.fold)
    parser.add_argument("--epochs", type=int, default=cfg.teacher_epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.teacher_lr)
    parser.add_argument("--pre-cached", action="store_true", help="Set if splits CSV points to pre-cached 224x224 PNGs")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming from *_last.pt")
    args = parser.parse_args()

    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Teacher '{args.backbone}' on {device} (fold={args.fold})")

    train_loader, selection_loader, calibration_loader, _, class_weights = make_dataloaders(
        splits_csv=args.splits_csv,
        fold=args.fold,
        img_size=cfg.img_size,
        batch_size=args.batch_size,
        num_workers=cfg.num_workers,
        use_ben_graham=cfg.use_ben_graham,
        is_pre_cached=args.pre_cached,
    )

    model = DRClassifier(backbone_name=args.backbone, num_classes=cfg.num_classes, pretrained=True).to(device)
    criterion = FocalCrossEntropyLoss(class_weights=class_weights.to(device), label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    def step_fn(m: DRClassifier, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = m(images)
        return criterion(logits, labels)

    run_training_loop(
        model=model,
        train_loader=train_loader,
        selection_loader=selection_loader,
        calibration_loader=calibration_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        device=device,
        out_dir=args.out_dir,
        run_name=f"teacher_{args.backbone}_fold{args.fold}",
        step_loss_fn=step_fn,
        backbone_name=args.backbone,
        img_size=cfg.img_size,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
