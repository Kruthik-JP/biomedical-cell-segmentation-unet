"""Data augmentation pipelines for the Biomedical Cell Segmentation project.

Constructs training and validation augmentation pipelines using Albumentations.
Ensures identical geometric transformations are applied to images and masks while
preserving label integers.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Optional

# Import settings and logging configurations
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger
from src.utils.exceptions import ConfigurationError

logger = get_logger(__name__)


def get_training_augmentations(settings: Optional[AppSettings] = None) -> A.Compose:
    """Builds the Albumentations augmentation pipeline for training.

    Applies spatial/geometric transformations (flips, rotations, elastic deforms) and
    pixel-level modifications (noise, contrast) to diversify the microscopy data.
    Geometric changes are applied identically to images and masks.

    Args:
        settings: Optional AppSettings instance to load hyperparameters.

    Returns:
        A.Compose: The training augmentation pipeline.

    Raises:
        ConfigurationError: If tile size configuration is invalid.
    """
    settings = settings or load_settings()
    tile_size = settings.inference.tile_size

    if tile_size <= 0:
        raise ConfigurationError(
            f"Invalid tile size configuration for augmentations: {tile_size}. Must be positive."
        )

    logger.info(f"Initializing training augmentations with target tile size: {tile_size}")

    return A.Compose(
        [
            # --- Spatial / Geometric Transforms ---
            # Flips
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            
            # Rotations
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=45, interpolation=1, border_mode=0, p=0.5),  # 1 is cv2.INTER_LINEAR for image, masks are handled automatically by nearest neighbor in Albumentations

            # Deformations
            A.ElasticTransform(
                alpha=120,
                sigma=120 * 0.05,
                interpolation=1,
                border_mode=0,
                p=0.2,
            ),
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.3,
                interpolation=1,
                border_mode=0,
                p=0.2,
            ),

            # Cropping & Resizing
            A.RandomCrop(height=tile_size, width=tile_size, p=0.5),
            A.Resize(height=tile_size, width=tile_size, p=1.0),

            # --- Pixel-Level / Intensity Transforms ---
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            A.GaussNoise(std_range=(0.04, 0.2), p=0.2),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),

            # --- Normalization & Tensor Export ---
            # Scales values to [0, 1] and applies standard mean/std if specified
            # For grayscale, we pass single-channel mean/std lists
            A.Normalize(mean=(0.0,), std=(1.0,), max_pixel_value=255.0, p=1.0),
            ToTensorV2(p=1.0),
        ]
    )


def get_validation_augmentations(settings: Optional[AppSettings] = None) -> A.Compose:
    """Builds the Albumentations validation pipeline.

    Applies only deterministic resizing, normalization, and tensor conversion. No random
    augmentations are applied to validation or testing data.

    Args:
        settings: Optional AppSettings instance.

    Returns:
        A.Compose: The validation augmentation pipeline.

    Raises:
        ConfigurationError: If tile size configuration is invalid.
    """
    settings = settings or load_settings()
    tile_size = settings.inference.tile_size

    if tile_size <= 0:
        raise ConfigurationError(
            f"Invalid tile size configuration for validation augmentations: {tile_size}. Must be positive."
        )

    logger.info(f"Initializing validation/inference augmentations with target size: {tile_size}")

    return A.Compose(
        [
            # Deterministic Resize to match model input dimensions
            A.Resize(height=tile_size, width=tile_size, p=1.0),
            
            # Normalization and Tensor conversion
            A.Normalize(mean=(0.0,), std=(1.0,), max_pixel_value=255.0, p=1.0),
            ToTensorV2(p=1.0),
        ]
    )
