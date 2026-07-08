"""Image loading utility for the Biomedical Cell Segmentation project.

Provides specialized functions to load, validate, format, and decode raw microscopy
images (PNG, TIFF, JPEG) into NumPy arrays using OpenCV.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Union

# Import settings, logging, constants, and exceptions
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger
from src.utils.constants import SUPPORTED_IMAGE_EXTENSIONS
from src.utils.exceptions import (
    FileValidationError,
    ImageFormatError,
    ImageLoadingError,
    ImageDimensionError,
)

logger = get_logger(__name__)


def load_microscopy_image(
    file_path: Union[str, Path],
    as_grayscale: bool = True,
    settings: Optional[AppSettings] = None,
) -> np.ndarray:
    """Loads and validates a raw microscopy image from storage.

    Reads standard scientific formats (TIFF, PNG, JPEG) and returns a NumPy array.
    Validates file existence, supported extensions, readability, and dimensions.

    Args:
        file_path: Target image file path.
        as_grayscale: If True, reads as a single-channel grayscale image.
            If False, reads as a 3-channel RGB image.
        settings: Optional AppSettings instance.

    Returns:
        np.ndarray: Loaded image array of shape [H, W, 1] (grayscale) or [H, W, 3] (RGB).

    Raises:
        FileValidationError: If the file does not exist or is a directory.
        ImageFormatError: If the file extension is not supported.
        ImageLoadingError: If the file is corrupted or cannot be read by OpenCV.
        ImageDimensionError: If the loaded image has zero area or invalid dimensions.
    """
    settings = settings or load_settings()
    path = Path(file_path).resolve()

    # 1. Validate file existence
    if not path.exists():
        raise FileValidationError(f"Image file does not exist: {path}")
    if not path.is_file():
        raise FileValidationError(f"Target path is a directory, not a file: {path}")

    # 2. Validate file format extension
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ImageFormatError(
            f"Unsupported file extension '{path.suffix}'. Supported: {SUPPORTED_IMAGE_EXTENSIONS}"
        )

    # 3. Read image using OpenCV
    try:
        if as_grayscale:
            # Load single-channel grayscale (supports 8-bit and 16-bit depths if IMREAD_ANYDEPTH is enabled)
            # Use IMREAD_GRAYSCALE | IMREAD_ANYDEPTH to handle scientific high-bit TIFFs correctly
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
        else:
            # Load color image
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is not None:
                # Convert BGR (OpenCV default) to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if img is None:
            raise ImageLoadingError(
                f"OpenCV returned None when decoding image file (corrupted or unreadable format): {path}"
            )
    except Exception as e:
        if isinstance(e, ImageLoadingError):
            raise
        raise ImageLoadingError(
            f"Failed to load or parse image at {path} due to system error: {str(e)}"
        ) from e

    # 4. Format arrays to consistent shapes [H, W, Channels]
    if len(img.shape) == 2:
        img = np.expand_dims(img, axis=-1)  # Expand from [H, W] to [H, W, 1]

    # 5. Validate image dimensions
    h, w, c = img.shape
    if h == 0 or w == 0:
        raise ImageDimensionError(
            f"Loaded image has invalid spatial dimensions: height={h}, width={w}. Path: {path}"
        )

    logger.debug(
        f"Loaded image successfully: shape={img.shape}, dtype={img.dtype}, path={path}"
    )
    return img
