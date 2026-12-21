"""Fundus-safe Albumentations data augmentation."""

from typing import Callable
import albumentations as A
import numpy as np


def build_train_augmentations(img_size: int = 224) -> Callable[[np.ndarray], np.ndarray]:
    """Geometric + mild photometric augmentations preserving retinal lesion morphology."""
    pipeline = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.92, 1.08),
                translate_percent=(-0.04, 0.04),
                rotate=(-25, 25),
                border_mode=0,
                p=0.7,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.5),
            A.GaussianBlur(blur_limit=(3, 5), p=0.15),
        ]
    )

    def _apply(img_rgb: np.ndarray) -> np.ndarray:
        return pipeline(image=img_rgb)["image"]

    return _apply
