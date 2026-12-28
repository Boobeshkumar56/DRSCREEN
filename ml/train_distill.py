"""Phase 1: Train lightweight Student CNN (Baseline without KD or Distilled from Teacher)."""

import argparse
from pathlib import Path
import torch

from src.config import TrainConfig
from src.losses import FocalCrossEntropyLoss, HybridDistillationLoss
from src.models import DRClassifier
from src.trainer_utils import make_dataloaders, run_training_loop, seed_everything


def main() -> None:
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Train Baseline or Knowledge-Distilled Student model.")
    parser.add_argument("--mode", choices=["baseline", "distill", "logit_only", "feat_only"], required=True)
    parser.add_argument("--splits-csv", type=Path, required=True, help="APTOS 5-fold CSV path")
    parser.add_argument("--teacher-ckpt", type=Path, default=None, help="Required for distill/logit_only/feat_only")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/student"))
    parser.add_argument("--backbone", type=str, default=cfg.student_backbone)
    parser.add_argument("--fold", type=int, default=cfg.fold)
    parser.add_argument("--epochs", type=int, default=cfg.student_epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.student_lr)
    parser.add_argument("--alpha", type=float, default=cfg.kd_alpha)
    parser.add_argument("--beta", type=float, default=cfg.kd_beta)
    parser.add_argument("--temperature", type=float, default=cfg.kd_temperature)
    parser.add_argument("--pre-cached", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming from *_last.pt")
    args = parser.parse_args()

    uses_teacher = args.mode != "baseline"
    if uses_teacher and args.teacher_ckpt is None:
        parser.error("--teacher-ckpt is required unless --mode baseline")

    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, selection_loader, calibration_loader, _, class_weights = make_dataloaders(
        splits_csv=args.splits_csv,
        fold=args.fold,
        img_size=cfg.img_size,
        batch_size=args.batch_size,
        num_workers=cfg.num_workers,
        use_ben_graham=cfg.use_ben_graham,
        is_pre_cached=args.pre_cached,
    )

    hard_loss = FocalCrossEntropyLoss(class_weights=class_weights.to(device), label_smoothing=cfg.label_smoothing)
    teacher = None
    teacher_feat_dim = None

    if uses_teacher:
        t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
        teacher = DRClassifier(
            backbone_name=t_ckpt["backbone_name"],
            num_classes=cfg.num_classes,
            pretrained=False,
            dropout=0.0,
        ).to(device)
        teacher.load_state_dict(t_ckpt["model_state_dict"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        teacher_feat_dim = teacher.feat_dim if args.mode in ("distill", "feat_only") else None
        print(f"Loaded frozen Teacher '{t_ckpt['backbone_name']}' (feat_dim={teacher.feat_dim})")

    student = DRClassifier(
        backbone_name=args.backbone,
        num_classes=cfg.num_classes,
        pretrained=True,
        proj_dim=teacher_feat_dim,
    ).to(device)

    eff_alpha = 1.0 if args.mode == "feat_only" else args.alpha
    eff_beta = 0.0 if args.mode == "logit_only" else args.beta
    kd_criterion = (
        HybridDistillationLoss(hard_loss=hard_loss, alpha=eff_alpha, beta=eff_beta, temperature=args.temperature)
        if uses_teacher
        else None
    )

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    def step_fn(m: DRClassifier, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        s_logits, s_pooled, _ = m.forward_all(images)
        if args.mode == "baseline":
            return hard_loss(s_logits, labels)
        assert teacher is not None and kd_criterion is not None
        with torch.no_grad():
            t_logits, t_pooled, _ = teacher.forward_all(images)
        if args.mode == "logit_only":
            # Dummy aligned features when beta == 0
            s_proj = t_pooled
        else:
            s_proj = m.forward_projected_features(s_pooled)
        return kd_criterion(s_logits, t_logits, s_proj, t_pooled, labels)

    run_name = f"student_{args.backbone}_{args.mode}_fold{args.fold}"
    print(f"Training Student '{args.backbone}' ({args.mode}) on {device} (fold={args.fold})")
    run_training_loop(
        model=student,
        train_loader=train_loader,
        selection_loader=selection_loader,
        calibration_loader=calibration_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        device=device,
        out_dir=args.out_dir,
        run_name=run_name,
        step_loss_fn=step_fn,
        backbone_name=args.backbone,
        img_size=cfg.img_size,
        extra_meta={"mode": args.mode, "teacher_ckpt": str(args.teacher_ckpt) if args.teacher_ckpt else None},
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
