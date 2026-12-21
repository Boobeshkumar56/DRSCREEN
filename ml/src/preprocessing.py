"""Fundus image preprocessing and quality gate utilities.

Designed for 1:1 parity between Python training and Phase 2 Browser Canvas inference.
"""

from typing import Dict, Tuple
import cv2
import numpy as np

from .config import IMAGENET_MEAN, IMAGENET_STD


def crop_image_from_gray(img_rgb: np.ndarray, tol: int = 7) -> np.ndarray:
    """Remove dark scanner/lens borders around a circular retinal fundus image."""
    if img_rgb.ndim == 2:
        mask = img_rgb > tol
        if not np.any(mask):
            return img_rgb
        return img_rgb[np.ix_(mask.any(1), mask.any(0))]

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    check_shape = img_rgb[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape[0]
    if check_shape == 0:
        return img_rgb

    img1 = img_rgb[:, :, 0][np.ix_(mask.any(1), mask.any(0))]
    img2 = img_rgb[:, :, 1][np.ix_(mask.any(1), mask.any(0))]
    img3 = img_rgb[:, :, 2][np.ix_(mask.any(1), mask.any(0))]
    return np.stack([img1, img2, img3], axis=-1)


def pad_to_square(img_rgb: np.ndarray) -> np.ndarray:
    """Pad an image symmetrically with black pixels to make it square."""
    h, w = img_rgb.shape[:2]
    if h == w:
        return img_rgb
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    return cv2.copyMakeBorder(img_rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def apply_ben_graham(img_rgb: np.ndarray, sigma_x: float = 10.0) -> np.ndarray:
    """Ben Graham local contrast enhancement for cross-camera illumination invariance."""
    blurred = cv2.GaussianBlur(img_rgb, (0, 0), sigmaX=sigma_x)
    enhanced = cv2.addWeighted(img_rgb, 4.0, blurred, -4.0, 128.0)
    return np.clip(enhanced, 0, 255).astype(np.uint8)


def preprocess_fundus_rgb(
    img_rgb: np.ndarray,
    img_size: int = 224,
    use_ben_graham: bool = True,
    sigma_x: float = 10.0,
    tol: int = 7,
) -> np.ndarray:
    """Full deterministic fundus preprocessing returning uint8 RGB of shape (img_size, img_size, 3)."""
    cropped = crop_image_from_gray(img_rgb, tol=tol)
    squared = pad_to_square(cropped)
    resized = cv2.resize(squared, (img_size, img_size), interpolation=cv2.INTER_AREA)
    if use_ben_graham:
        resized = apply_ben_graham(resized, sigma_x=sigma_x)
    return resized


def normalize_for_model(img_rgb_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) to float32 CHW tensor normalized with ImageNet stats."""
    x = img_rgb_uint8.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    x = (x - mean) / std
    return np.transpose(x, (2, 0, 1)).astype(np.float32)


def compute_quality_metrics(
    img_rgb: np.ndarray,
    min_blur_var: float = 35.0,
    min_brightness: float = 25.0,
    max_brightness: float = 230.0,
    min_coverage: float = 0.30,
) -> Dict[str, float | bool | str]:
    """Evaluate image sharpness, illumination, and retinal FOV coverage."""
    resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    retina_mask = gray > 12
    coverage = float(np.mean(retina_mask))
    if np.any(retina_mask):
        mean_brightness = float(np.mean(gray[retina_mask]))
        overexposed_frac = float(np.mean(gray[retina_mask] > 248))
    else:
        mean_brightness = float(np.mean(gray))
        overexposed_frac = 0.0

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    reasons = []
    if coverage < min_coverage:
        reasons.append("insufficient_retinal_fov")
    if lap_var < min_blur_var:
        reasons.append("motion_or_focus_blur")
    if mean_brightness < min_brightness:
        reasons.append("underexposed")
    if mean_brightness > max_brightness or overexposed_frac > 0.35:
        reasons.append("overexposed_glare")

    return {
        "laplacian_var": round(lap_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "retina_coverage": round(coverage, 4),
        "overexposed_frac": round(overexposed_frac, 4),
        "passed": len(reasons) == 0,
        "reasons": ",".join(reasons) if reasons else "ok",
    }
