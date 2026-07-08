"""Loss functions implementation for the Biomedical Cell Segmentation project.

Defines numerically stable Dice, Binary Cross Entropy (BCE), combined Dice-BCE,
and multi-task losses tailored to classification and regression targets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

# Import logger and exceptions
from src.utils.logger import get_logger
from src.utils.exceptions import LossFunctionError

logger = get_logger(__name__)


class DiceLoss(nn.Module):
    """Computes the Dice Similarity Coefficient (DSC) loss.

    Calculates the overlap index channel-wise and averages across the batch,
    ensuring numerical stability with a smoothing factor.
    """

    def __init__(self, smooth: float = 1e-6):
        """Initializes the Dice Loss module.

        Args:
            smooth: Smoothing factor to prevent division by zero.
        """
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Computes the Dice loss.

        Args:
            logits: Output predictions from the network [B, C, H, W] (raw logits).
            targets: Binary ground truth maps [B, C, H, W].

        Returns:
            torch.Tensor: Scalar Dice loss value.

        Raises:
            LossFunctionError: If input shapes are mismatched.
        """
        if logits.shape != targets.shape:
            raise LossFunctionError(
                f"Shape mismatch in DiceLoss: logits={list(logits.shape)}, targets={list(targets.shape)}"
            )

        # Apply sigmoid to raw logits to obtain probabilities
        probs = torch.sigmoid(logits)

        # Flatten spatial dimensions: [B, C, H*W]
        probs = probs.view(probs.size(0), probs.size(1), -1)
        targets = targets.view(targets.size(0), targets.size(1), -1)

        # Compute intersection and union channel-wise
        intersection = torch.sum(probs * targets, dim=-1)
        cardinality = torch.sum(probs + targets, dim=-1)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        
        # Minimize (1 - Dice) averaged across batch and channel dimensions
        return 1.0 - dice.mean()


class BCELoss(nn.Module):
    """Computes Binary Cross Entropy loss directly from raw logits.

    Leverages PyTorch's stable BCEWithLogitsLoss under the hood.
    """

    def __init__(self):
        """Initializes the BCE Loss wrapper."""
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Computes the BCE loss.

        Args:
            logits: Raw logits [B, C, H, W].
            targets: Target binary maps [B, C, H, W].

        Returns:
            torch.Tensor: Scalar BCE loss.

        Raises:
            LossFunctionError: If input shapes are mismatched.
        """
        if logits.shape != targets.shape:
            raise LossFunctionError(
                f"Shape mismatch in BCELoss: logits={list(logits.shape)}, targets={list(targets.shape)}"
            )
        return self.bce(logits, targets)


class DiceBCELoss(nn.Module):
    """Combined loss function merging Dice Loss and BCE Loss.

    Provides balanced gradient flow, blending local pixel-level cross entropy
    with global boundary-aware Dice overlap.
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        smooth: float = 1e-6,
    ):
        """Initializes the combined Dice-BCE loss.

        Args:
            dice_weight: Coefficient weight for Dice loss.
            bce_weight: Coefficient weight for BCE loss.
            smooth: Dice smoothing factor.
        """
        super().__init__()
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = BCELoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Computes the combined loss.

        Args:
            logits: Raw logits [B, C, H, W].
            targets: Target maps [B, C, H, W].

        Returns:
            torch.Tensor: Combined scalar loss.
        """
        dice = self.dice_loss(logits, targets)
        bce = self.bce_loss(logits, targets)
        return self.dice_weight * dice + self.bce_weight * bce


class MultiTaskLoss(nn.Module):
    """Multi-task loss manager for combined classification and regression targets.

    Computes DiceBCELoss for discrete semantic/boundary classes (channels 0 and 1)
    and Mean Squared Error (MSE) loss for continuous distance regressors (channel 2).
    """

    def __init__(
        self,
        loss_weights: Optional[List[float]] = None,
        dice_weight: float = 0.5,
        bce_weight: float = 0.5,
        smooth: float = 1e-6,
    ):
        """Initializes the multi-task loss.

        Args:
            loss_weights: List of weights for each task head:
                [Semantic weight, Boundary weight, Distance weight].
                Defaults to [1.0, 1.0, 0.5].
            dice_weight: Weight of Dice loss in classification heads.
            bce_weight: Weight of BCE loss in classification heads.
            smooth: Dice smoothing factor.
        """
        super().__init__()
        self.weights = loss_weights if loss_weights is not None else [1.0, 1.0, 0.5]
        
        # Loss definitions for distinct tasks
        self.classification_loss = DiceBCELoss(
            dice_weight=dice_weight, bce_weight=bce_weight, smooth=smooth
        )
        self.regression_loss = nn.MSELoss()

        logger.info(f"Initialized MultiTaskLoss with task weights: {self.weights}")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Computes weighted multi-task loss across prediction channels.

        Args:
            logits: Output predictions from U-Net [B, C, H, W] (raw logits).
            targets: Preprocessed target maps [B, C, H, W].

        Returns:
            torch.Tensor: Weighted sum of task losses.

        Raises:
            LossFunctionError: If channels counts or shapes are invalid.
        """
        if logits.shape != targets.shape:
            raise LossFunctionError(
                f"Shape mismatch in MultiTaskLoss: logits={list(logits.shape)}, targets={list(targets.shape)}"
            )

        num_channels = logits.size(1)
        if num_channels != len(self.weights):
            raise LossFunctionError(
                f"Received predictions with {num_channels} channels, but loss weights expect {len(self.weights)}."
            )

        total_loss = torch.tensor(0.0, device=logits.device)

        # Channel 0: Semantic Mask (discrete classification)
        loss_semantic = self.classification_loss(
            logits[:, 0:1, :, :], targets[:, 0:1, :, :]
        )
        total_loss += self.weights[0] * loss_semantic

        # Channel 1: Boundary Contour (discrete classification)
        loss_boundary = self.classification_loss(
            logits[:, 1:2, :, :], targets[:, 1:2, :, :]
        )
        total_loss += self.weights[1] * loss_boundary

        # Channel 2: Distance Map (continuous regression)
        # Note: Regression targets are continuous, so we apply MSE directly on the outputs
        # output is regression map, we do not apply sigmoid to the distance logit, or we do
        # depending on target format. In standard setup, distance map regression targets are
        # fitted using raw logits or MSE with sigmoid if distance is normalized in [0, 1].
        # Let's apply sigmoid to map it to [0, 1] range to match target normalization.
        pred_distance = torch.sigmoid(logits[:, 2:3, :, :])
        loss_distance = self.regression_loss(
            pred_distance, targets[:, 2:3, :, :]
        )
        total_loss += self.weights[2] * loss_distance

        return total_loss
