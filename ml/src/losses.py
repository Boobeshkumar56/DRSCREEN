"""Loss functions for imbalanced 5-grade DR classification and Knowledge Distillation."""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalCrossEntropyLoss(nn.Module):
    """Class-weighted Focal Cross-Entropy with optional label smoothing."""

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        focal_factor = (1.0 - pt).pow(self.gamma)
        return (focal_factor * ce).mean()


class HybridDistillationLoss(nn.Module):
    """Hard-label Focal CE + Soft-label KL Divergence + Cosine Feature Alignment."""

    def __init__(
        self,
        hard_loss: nn.Module,
        alpha: float = 0.4,
        beta: float = 0.2,
        temperature: float = 4.0,
    ) -> None:
        super().__init__()
        self.hard_loss = hard_loss
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_feat_proj: torch.Tensor,
        teacher_feat: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        loss_hard = self.hard_loss(student_logits, targets)

        t = self.temperature
        log_p_s = F.log_softmax(student_logits / t, dim=-1)
        p_t = F.softmax(teacher_logits.detach() / t, dim=-1)
        loss_kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)

        s_norm = F.normalize(student_feat_proj, dim=-1)
        t_norm = F.normalize(teacher_feat.detach(), dim=-1)
        loss_feat = (1.0 - (s_norm * t_norm).sum(dim=-1)).mean()

        return self.alpha * loss_hard + (1.0 - self.alpha) * loss_kd + self.beta * loss_feat
