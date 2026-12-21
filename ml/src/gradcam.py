"""Exact zero-backprop Grad-CAM computation and IDRiD lesion localization faithfulness."""

from typing import Dict, Tuple
import cv2
import numpy as np


def compute_cam_heatmap(
    conv_map: np.ndarray,
    classifier_weights: np.ndarray,
    target_class: int,
    out_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Compute ReLU-normalized Grad-CAM heatmap from (C, H, W) feature map and (K, C) weights.

    Mathematically identical to Grad-CAM for GAP + single Linear classifier architectures,
    enabling exact offline execution in the PWA without backpropagation.
    """
    weights_c = classifier_weights[target_class]  # (C,)
    cam = np.tensordot(weights_c, conv_map, axes=([0], [0]))  # (H, W)
    cam = np.maximum(cam, 0.0)
    max_val = float(np.max(cam))
    if max_val > 1e-8:
        cam = cam / max_val
    cam_resized = cv2.resize(cam.astype(np.float32), out_size, interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    return cam_resized


def overlay_cam_on_rgb(
    img_rgb_uint8: np.ndarray,
    cam_01: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend JET heatmap onto RGB fundus image."""
    heatmap_bgr = cv2.applyColorMap((cam_01 * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * img_rgb_uint8.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def evaluate_cam_against_lesion_mask(
    cam_01: np.ndarray,
    binary_lesion_mask: np.ndarray,
    top_percentile: float = 0.80,
) -> Dict[str, float]:
    """Compute Pointing-Game hit and CAM energy ratio inside ground-truth lesion masks."""
    mask = binary_lesion_mask > 0
    if not np.any(mask):
        return {"has_lesion": 0.0, "pointing_hit": np.nan, "energy_inside": np.nan, "iou_top20": np.nan}

    peak_y, peak_x = np.unravel_index(np.argmax(cam_01), cam_01.shape)
    pointing_hit = float(mask[peak_y, peak_x])

    total_energy = float(np.sum(cam_01)) + 1e-8
    energy_inside = float(np.sum(cam_01[mask])) / total_energy

    thresh = float(np.quantile(cam_01, top_percentile))
    cam_bin = cam_01 >= thresh
    inter = float(np.sum(cam_bin & mask))
    union = float(np.sum(cam_bin | mask)) + 1e-8
    iou = inter / union

    return {
        "has_lesion": 1.0,
        "pointing_hit": pointing_hit,
        "energy_inside": energy_inside,
        "iou_top20": iou,
    }
