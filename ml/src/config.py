"""Central configuration for DRScreen ML training, distillation, and ONNX export."""

from dataclasses import dataclass, field
from typing import Tuple


IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

DR_CLASS_NAMES = (
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
)


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    img_size: int = 224
    num_classes: int = 5
    num_folds: int = 5
    fold: int = 0
    batch_size: int = 32
    num_workers: int = 2
    # Teacher & Student backbones (timm identifiers)
    teacher_backbone: str = "resnet152"
    student_backbone: str = "mobilenetv3_large_100"
    # Optimization
    teacher_epochs: int = 18
    student_epochs: int = 22
    teacher_lr: float = 2e-4
    student_lr: float = 4e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    # Knowledge Distillation hyperparameters
    kd_alpha: float = 0.4          # Weight on hard-label loss
    kd_beta: float = 0.2           # Weight on cosine feature alignment loss
    kd_temperature: float = 4.0    # Softmax temperature for KL distillation
    # Preprocessing
    use_ben_graham: bool = True
    ben_graham_sigma: float = 10.0
    crop_tolerance: int = 7
    # Quality Gate thresholds (matched in Phase 2 PWA Canvas)
    min_blur_laplacian_var: float = 35.0
    min_mean_brightness: float = 25.0
    max_mean_brightness: float = 230.0
    min_retina_coverage: float = 0.30
    # Class names
    class_names: Tuple[str, ...] = field(default_factory=lambda: DR_CLASS_NAMES)
