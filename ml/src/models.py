"""Unified DR classification model for Teacher, Student, KD, and Dual-Output ONNX export."""

from typing import Optional, Tuple
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class DRClassifier(nn.Module):
    """Backbone -> Spatial Conv Map -> Global Avg Pool -> Linear Head.

    Using a single Linear head directly after GAP guarantees that weighted spatial
    feature summation in the browser (Grad-CAM / CAM) is mathematically exact without
    backpropagation.
    """

    def __init__(
        self,
        backbone_name: str,
        num_classes: int = 5,
        pretrained: bool = True,
        dropout: float = 0.2,
        proj_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.encoder = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )

        # Dynamically determine exact channel count from forward_features
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            feat_map = self.encoder.forward_features(dummy)
            if feat_map.ndim != 4:
                raise ValueError(
                    f"Backbone {backbone_name} forward_features must return 4D [B,C,H,W], got {feat_map.shape}"
                )
            self.feat_dim = int(feat_map.shape[1])

        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self.feat_dim, num_classes)
        self.feature_proj = (
            nn.Linear(self.feat_dim, proj_dim, bias=False)
            if proj_dim is not None and proj_dim != self.feat_dim
            else None
        )

    def forward_all(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logits, pooled_features, spatial_conv_map)."""
        conv_map = self.encoder.forward_features(x)
        pooled = F.adaptive_avg_pool2d(conv_map, 1).flatten(1)
        logits = self.classifier(self.dropout(pooled))
        return logits, pooled, conv_map

    def forward_projected_features(self, pooled: torch.Tensor) -> torch.Tensor:
        """Project student pooled features to teacher feature dimension for KD alignment."""
        if self.feature_proj is not None:
            return self.feature_proj(pooled)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_all(x)
        return logits


class DualOutputONNXWrapper(nn.Module):
    """Wrapper exporting both classification logits and last-conv feature maps to ONNX."""

    def __init__(self, model: DRClassifier) -> None:
        super().__init__()
        self.encoder = model.encoder
        self.classifier = model.classifier

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        conv_map = self.encoder.forward_features(x)
        pooled = F.adaptive_avg_pool2d(conv_map, 1).flatten(1)
        logits = self.classifier(pooled)
        return logits, conv_map
