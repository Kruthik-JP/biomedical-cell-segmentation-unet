"""Preprocessing transforms for the Biomedical Cell Segmentation project.

Provides class-based image and mask transformations (resizing, normalization, color
conversions, tensor conversion) that preserve mask integers and respect
shape constraints.
"""

import cv2
import numpy as np
import torch
from typing import Any, Dict, Optional, Tuple, Union

# Import settings, logger, constants, and exceptions
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger
from src.utils.constants import NORM_MIN_VAL, NORM_MAX_VAL
from src.utils.exceptions import (
    ImageDimensionError,
    ImageNormalizationError,
    ImageFormatError,
)

logger = get_logger(__name__)


class ResizeTransform:
    """Resizes images and masks to target spatial dimensions.

    Uses bilinear interpolation for raw images to maintain smooth gray-level gradients
    and nearest-neighbor interpolation for masks to preserve discrete boundary
    labels and distance-map markers.
    """

    def __init__(self, target_size: Tuple[int, int]):
        """Initializes the resize transform.

        Args:
            target_size: Desired output dimensions as (height, width).
        """
        self.target_size = target_size

    def __call__(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Applies resizing to input image and optional mask.

        Args:
            image: NumPy array of shape [H, W, C] or [H, W].
            mask: Optional target mask of shape [H, W, C_mask] or [H, W].

        Returns:
            Tuple[np.ndarray, Optional[np.ndarray]]: Resized image and resized mask.

        Raises:
            ImageDimensionError: If input shapes are empty or invalid.
        """
        th, tw = self.target_size
        if th <= 0 or tw <= 0:
            raise ImageDimensionError(f"Target size dimensions must be positive, got {self.target_size}")

        if image.size == 0:
            raise ImageDimensionError("Input image is empty.")

        # Resize image using bilinear interpolation
        try:
            resized_image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_LINEAR)
            if len(resized_image.shape) == 2:
                resized_image = np.expand_dims(resized_image, axis=-1)
        except Exception as e:
            raise ImageDimensionError(f"Failed to resize image: {str(e)}") from e

        # Resize mask using nearest-neighbor interpolation to preserve discrete boundaries
        resized_mask = None
        if mask is not None:
            if mask.size == 0:
                raise ImageDimensionError("Input mask is empty.")
            try:
                resized_mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
                if len(resized_mask.shape) == 2:
                    resized_mask = np.expand_dims(resized_mask, axis=-1)
            except Exception as e:
                raise ImageDimensionError(f"Failed to resize mask: {str(e)}") from e

        return resized_image, resized_mask


class NormalizeTransform:
    """Normalizes image pixel values to a target range."""

    def __init__(self, min_val: float = NORM_MIN_VAL, max_val: float = NORM_MAX_VAL):
        """Initializes the normalizer.

        Args:
            min_val: Target minimum value (default 0.0).
            max_val: Target maximum value (default 1.0).
        """
        self.min_val = min_val
        self.max_val = max_val

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Scales image pixels to [min_val, max_val] range.

        Args:
            image: NumPy array.

        Returns:
            np.ndarray: Normalized float32 image array.

        Raises:
            ImageNormalizationError: If scaling fails or encounters division by zero.
        """
        if image.size == 0:
            raise ImageNormalizationError("Cannot normalize an empty image.")

        img_float = image.astype(np.float32)

        # Min-Max Scaling
        img_min = img_float.min()
        img_max = img_float.max()
        denom = img_max - img_min

        try:
            if denom < 1e-8:
                # Flat intensity image (e.g. all zero or constant background)
                logger.warning("Min-max normalization division by zero avoided. Setting image to zero.")
                normalized = np.zeros_like(img_float)
            else:
                normalized = self.min_val + (img_float - img_min) * (self.max_val - self.min_val) / denom
        except Exception as e:
            raise ImageNormalizationError(f"Normalization failed: {str(e)}") from e

        return normalized


class ColorConvertTransform:
    """Converts image channels between grayscale and RGB spaces."""

    def __init__(self, to_grayscale: bool = True):
        """Initializes the color converter.

        Args:
            to_grayscale: If True, converts RGB to grayscale. If False, converts grayscale to RGB.
        """
        self.to_grayscale = to_grayscale

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Converts input image color format.

        Args:
            image: NumPy array of shape [H, W, C].

        Returns:
            np.ndarray: Converted image array.

        Raises:
            ImageFormatError: If image shape does not match conversion specifications.
        """
        h, w, c = image.shape
        try:
            if self.to_grayscale:
                if c == 1:
                    return image  # Already grayscale
                if c == 3:
                    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                    return np.expand_dims(gray, axis=-1)
                raise ImageFormatError(f"Cannot convert image with {c} channels to grayscale.")
            else:
                if c == 3:
                    return image  # Already RGB
                if c == 1:
                    # Convert single channel to 3-channel RGB (replicated channels)
                    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                    return rgb
                raise ImageFormatError(f"Cannot convert image with {c} channels to RGB.")
        except Exception as e:
            if isinstance(e, ImageFormatError):
                raise
            raise ImageFormatError(f"Color conversion failed: {str(e)}") from e


class ToTensorTransform:
    """Converts NumPy arrays into PyTorch Tensors.

    Transposes axes from [H, W, C] to PyTorch standard [C, H, W] format.
    """

    def __call__(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Converts image and optional mask to PyTorch tensors.

        Args:
            image: NumPy array of shape [H, W, C].
            mask: Optional NumPy array of shape [H, W, C_mask].

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: PyTorch tensors of shape [C, H, W].
        """
        # Transpose and cast image
        img_transposed = image.transpose(2, 0, 1)
        img_tensor = torch.from_numpy(img_transposed)

        # Transpose and cast mask
        mask_tensor = None
        if mask is not None:
            mask_transposed = mask.transpose(2, 0, 1)
            mask_tensor = torch.from_numpy(mask_transposed)

        return img_tensor, mask_tensor
