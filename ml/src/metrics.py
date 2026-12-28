"""IEEE clinical and statistical evaluation metrics + Temperature Scaling calibration."""

from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over top predicted confidence."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > low) & (confidences <= high) if i > 0 else (confidences >= low) & (confidences <= high)
        prop = np.sum(in_bin) / max(n, 1)
        if prop > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(acc_in_bin - conf_in_bin) * prop
    return float(ece)


def compute_referral_flags(
    probs: np.ndarray,
    threshold: float = 0.5,
    referable_grade: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified referral rule: argmax >= 2 OR (p2 + p3 + p4) >= threshold."""
    pred_grade = np.argmax(probs, axis=1)
    ref_score = np.sum(probs[:, referable_grade:], axis=1)
    flags = ((pred_grade >= referable_grade) | (ref_score >= threshold)).astype(int)
    return flags, pred_grade, ref_score


def binary_screening_metrics_from_flags(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
    y_score_bin: np.ndarray,
) -> Dict[str, float]:
    """Compute Sensitivity, Specificity, PPV, NPV, and AUROC from binary flags & continuous scores."""
    tp = int(np.sum((y_pred_bin == 1) & (y_true_bin == 1)))
    tn = int(np.sum((y_pred_bin == 0) & (y_true_bin == 0)))
    fp = int(np.sum((y_pred_bin == 1) & (y_true_bin == 0)))
    fn = int(np.sum((y_pred_bin == 0) & (y_true_bin == 1)))

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    auroc = float(roc_auc_score(y_true_bin, y_score_bin)) if len(np.unique(y_true_bin)) > 1 else float("nan")
    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv": float(ppv),
        "npv": float(np.nan_to_num(npv)),
        "auroc": auroc,
    }


def binary_screening_metrics(
    y_true_bin: np.ndarray,
    y_score_bin: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute Sensitivity, Specificity, PPV, NPV, and AUROC for clinical screening."""
    y_pred = (y_score_bin >= threshold).astype(int)
    return binary_screening_metrics_from_flags(y_true_bin, y_pred, y_score_bin)


def fit_referral_threshold(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    target_sensitivity: float = 0.95,
    referable_grade: int = 2,
) -> Tuple[Optional[float], float, float]:
    """Choose the highest t in [0, 1] such that (argmax >= 2 OR p2+p3+p4 >= t) gives >= target_sensitivity.

    Returns:
        (best_t, achieved_sensitivity, achieved_specificity).
        If no t in [0, 1] achieves target_sensitivity, best_t is None and fallback t=0.5 metrics are returned.
    """
    ref_true = (cal_labels >= referable_grade).astype(int)
    # Candidate thresholds: 1.0, unique ref_scores of positive cases, and 0.0, sorted descending
    _, _, ref_score = compute_referral_flags(cal_probs, threshold=0.5, referable_grade=referable_grade)
    pos_scores = np.unique(ref_score[ref_true == 1])
    candidates = np.unique(np.concatenate([np.array([1.0, 0.0]), pos_scores]))
    candidates = np.sort(candidates)[::-1]  # descending: highest t first

    for t in candidates:
        flags, _, _ = compute_referral_flags(cal_probs, threshold=float(t), referable_grade=referable_grade)
        m = binary_screening_metrics_from_flags(ref_true, flags, ref_score)
        if m["sensitivity"] >= target_sensitivity:
            return round(float(t), 6), round(m["sensitivity"], 4), round(m["specificity"], 4)

    flags_05, _, _ = compute_referral_flags(cal_probs, threshold=0.5, referable_grade=referable_grade)
    m_05 = binary_screening_metrics_from_flags(ref_true, flags_05, ref_score)
    return None, round(m_05["sensitivity"], 4), round(m_05["specificity"], 4)


def compute_all_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    referable_threshold: float = 0.5,
    referable_grade: int = 2,
) -> Dict[str, object]:
    """Compute 5-class ordinal grading metrics + Referable DR (argmax >= 2 OR sum >= t) & VTDR metrics."""
    ref_flags, y_pred, ref_score = compute_referral_flags(
        probs, threshold=referable_threshold, referable_grade=referable_grade
    )
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    ece = compute_ece(probs, y_true)

    # Referable DR: argmax >= 2 OR (p2 + p3 + p4) >= referable_threshold
    ref_true = (y_true >= referable_grade).astype(int)
    ref_metrics = binary_screening_metrics_from_flags(ref_true, ref_flags, ref_score)

    # Also compute t=0.5 metrics if referable_threshold != 0.5
    ref_flags_05, _, _ = compute_referral_flags(probs, threshold=0.5, referable_grade=referable_grade)
    ref_metrics_05 = binary_screening_metrics_from_flags(ref_true, ref_flags_05, ref_score)

    # Vision-Threatening DR (VTDR): Grade >= 3 (Severe, Proliferative)
    vtdr_true = (y_true >= 3).astype(int)
    vtdr_flags, _, vtdr_score = compute_referral_flags(probs, threshold=0.5, referable_grade=3)
    vtdr_metrics = binary_screening_metrics_from_flags(vtdr_true, vtdr_flags, vtdr_score)

    prec, rec, f1_pc, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3, 4], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])

    return {
        "qwk": round(qwk, 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "ece": round(ece, 4),
        "referral_threshold": round(float(referable_threshold), 6),
        "ref_sensitivity": round(ref_metrics["sensitivity"], 4),
        "ref_specificity": round(ref_metrics["specificity"], 4),
        "ref_ppv": round(ref_metrics["ppv"], 4),
        "ref_npv": round(ref_metrics["npv"], 4),
        "ref_auroc": round(ref_metrics["auroc"], 4),
        "ref_sensitivity_t05": round(ref_metrics_05["sensitivity"], 4),
        "ref_specificity_t05": round(ref_metrics_05["specificity"], 4),
        "vtdr_sensitivity": round(vtdr_metrics["sensitivity"], 4),
        "vtdr_auroc": round(vtdr_metrics["auroc"], 4),
        "per_class_precision": [round(float(x), 4) for x in prec],
        "per_class_recall": [round(float(x), 4) for x in rec],
        "per_class_f1": [round(float(x), 4) for x in f1_pc],
        "per_class_support": [int(x) for x in sup],
        "confusion_matrix": cm.tolist(),
    }


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    max_iter: int = 100,
) -> Tuple[float, float, float]:
    """Learn optimal softmax temperature T > 0 on validation logits to minimize NLL/ECE."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.2, max=10.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    best_temp = float(torch.exp(log_temp).clamp(min=0.2, max=10.0).item())

    ece_before = compute_ece(F.softmax(logits_t, dim=-1).numpy(), val_labels)
    ece_after = compute_ece(F.softmax(logits_t / best_temp, dim=-1).numpy(), val_labels)
    return round(best_temp, 4), round(ece_before, 4), round(ece_after, 4)
