"""Evaluation metrics for the Biomedical Cell Segmentation project.

Implements batch-wise, channel-wise, numerically stable metrics for classification
targets (Dice, IoU, Precision, Recall, F1, Accuracy) and regression targets (MSE, MAE).
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional

# Import configuration and exceptions
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger
from src.utils.exceptions import MetricCalculationError

logger = get_logger(__name__)


def compute_pixel_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Computes basic classification metrics (TP, FP, FN, TN, Dice, IoU, etc.) for binary inputs.

    Handles batch-wise flat tensors, calculating parameters stably.

    Args:
        preds: Probability tensor (after Sigmoid) of shape [B, 1, H, W] or flat.
        targets: Binary ground truth tensor of shape [B, 1, H, W] or flat.
        threshold: Classification decision boundary.
        smooth: Smoothing coefficient to prevent division by zero.

    Returns:
        Dict[str, torch.Tensor]: Tensor metrics averaged across the batch.
    """
    # Threshold predictions to obtain binary maps
    binary_preds = (preds >= threshold).float()
    binary_targets = (targets >= 0.5).float()

    # Flatten spatial dimensions to compute batch-wise elements
    binary_preds = binary_preds.view(binary_preds.size(0), -1)
    binary_targets = binary_targets.view(binary_targets.size(0), -1)

    tp = torch.sum(binary_preds * binary_targets, dim=-1)
    fp = torch.sum(binary_preds * (1.0 - binary_targets), dim=-1)
    fn = torch.sum((1.0 - binary_preds) * binary_targets, dim=-1)
    tn = torch.sum((1.0 - binary_preds) * (1.0 - binary_targets), dim=-1)

    # Calculate metrics per sample in batch
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    f1 = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    accuracy = (tp + tn) / (tp + tn + fp + fn + smooth)

    # Average metrics across the batch
    return {
        "dice": f1.mean(),
        "iou": iou.mean(),
        "precision": precision.mean(),
        "recall": recall.mean(),
        "accuracy": accuracy.mean(),
    }


def evaluate_predictions(
    logits: torch.Tensor,
    targets: torch.Tensor,
    settings: Optional[AppSettings] = None,
) -> Dict[str, float]:
    """Evaluates multi-task predictions against ground truth maps.

    Computes semantic overlap (Dice, IoU, accuracy) on Channel 0, boundary overlap
    on Channel 1, and regression errors (MSE, MAE) on Channel 2 (distance map).

    Args:
        logits: Raw predictions from U-Net [B, C, H, W].
        targets: Target maps [B, C, H, W].
        settings: Optional AppSettings instance.

    Returns:
        Dict[str, float]: Metric outputs compiled for logging.

    Raises:
        MetricCalculationError: If input shapes are mismatched or invalid.
    """
    if logits.shape != targets.shape:
        raise MetricCalculationError(
            f"Shape mismatch: logits={list(logits.shape)}, targets={list(targets.shape)}"
        )

    settings = settings or load_settings()
    threshold = settings.inference.semantic_threshold

    # Apply sigmoid to logits to map predictions to [0.0, 1.0] range
    probs = torch.sigmoid(logits)
    metrics_dict: Dict[str, float] = {}

    try:
        # Channel 0: Semantic Nucleus Mask (Classification)
        semantic_metrics = compute_pixel_metrics(
            probs[:, 0:1, :, :], targets[:, 0:1, :, :], threshold=threshold
        )
        for k, v in semantic_metrics.items():
            metrics_dict[f"semantic_{k}"] = float(v.item())

        # Channel 1: Boundary Contours (Classification)
        boundary_metrics = compute_pixel_metrics(
            probs[:, 1:2, :, :], targets[:, 1:2, :, :], threshold=threshold
        )
        for k, v in boundary_metrics.items():
            metrics_dict[f"boundary_{k}"] = float(v.item())

        # Channel 2: Distance Map (Regression)
        pred_dist = probs[:, 2:3, :, :]
        target_dist = targets[:, 2:3, :, :]

        mse = F.mse_loss(pred_dist, target_dist)
        mae = F.l1_loss(pred_dist, target_dist)

        metrics_dict["distance_mse"] = float(mse.item())
        metrics_dict["distance_mae"] = float(mae.item())

        # Mean classification metrics across both discrete tasks
        metrics_dict["mean_dice"] = (metrics_dict["semantic_dice"] + metrics_dict["boundary_dice"]) / 2.0
        metrics_dict["mean_iou"] = (metrics_dict["semantic_iou"] + metrics_dict["boundary_iou"]) / 2.0

    except Exception as e:
        logger.error(f"Failed to calculate metrics: {str(e)}")
        raise MetricCalculationError(f"Metrics computation error: {str(e)}") from e

    return metrics_dict
