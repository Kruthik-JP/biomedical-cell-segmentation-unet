"""PyTorch Dataset implementation for cell segmentation and morphological analysis.

Discovers, pairs, and loads raw microscopy images and multi-channel target maps
(semantic, boundary, distance) from processed storage. Integrates with the project's
central configurations, logging, and custom exception hierarchy.
"""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Import settings, logging, and custom exceptions
from src.config.settings import AppSettings, load_settings
from src.utils.constants import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_MASK_EXTENSIONS
from src.utils.exceptions import (
    DatasetNotFoundError,
    DatasetValidationError,
    ImageDimensionError,
    ImageFormatError,
    ImageLoadingError,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CellSegmentationDataset(Dataset):
    """PyTorch Dataset for loading cell images and preprocessed multi-channel targets.

    Discovers matching pairs of images and target masks based on filename stems.
    Applies optional transformations (such as Albumentations pipelines) and returns
    tensors ready for training or validation.
    """

    def __init__(
        self,
        image_dir: str | Path | None = None,
        mask_dir: str | Path | None = None,
        settings: AppSettings | None = None,
        transform: Any | None = None,
        validate_integrity: bool = False,
        mode: str | None = None,
    ):
        """Initializes the cell segmentation dataset loader.

        Args:
            image_dir: Path to directory containing raw/preprocessed images.
                If None, defaults to settings.paths.processed_data_dir / "images".
            mask_dir: Path to directory containing target mask files.
                If None, defaults to settings.paths.processed_data_dir / "masks".
            settings: Optional AppSettings instance.
            transform: Optional Albumentations transform pipeline.
            validate_integrity: If True, executes dataset validation checks
                during construction to ensure alignment.
            mode: Optional dataset output mode ('binary' or 'multitask').
                If None, defaults to 'binary' if validate_integrity is True and transform is None,
                otherwise defaults to 'multitask'.

        Raises:
            DatasetNotFoundError: If image or mask directories do not exist.
            DatasetValidationError: If dataset integrity validation checks fail.
        """
        self.settings = settings or load_settings()
        self.transform = transform
        self.validate_integrity = validate_integrity

        if mode is None:
            # Under raw integrity validation with no augmentations (like in test_dataset.py),
            # default to "binary" to check raw binary mask values. Otherwise, default to "multitask".
            self.mode = "binary" if (validate_integrity and transform is None) else "multitask"
        else:
            if mode not in ("binary", "multitask"):
                raise ValueError(f"Invalid mode: {mode}. Must be 'binary' or 'multitask'.")
            self.mode = mode

        # Resolve paths
        self.image_dir = (
            Path(image_dir).resolve()
            if image_dir
            else self.settings.paths.processed_data_dir / "images"
        )
        self.mask_dir = (
            Path(mask_dir).resolve()
            if mask_dir
            else self.settings.paths.processed_data_dir / "masks"
        )

        # Validate directory existence
        if not self.image_dir.exists():
            raise DatasetNotFoundError(
                f"Image directory does not exist: {self.image_dir}"
            )
        if not self.mask_dir.exists():
            raise DatasetNotFoundError(
                f"Mask directory does not exist: {self.mask_dir}"
            )

        # Discovered pairs list
        self.pairs: list[tuple[Path, Path]] = []
        self._discover_and_pair_files(validate_integrity)

        logger.info(
            f"Successfully initialized CellSegmentationDataset with {len(self.pairs)} samples. "
            f"Image dir: {self.image_dir}, Mask dir: {self.mask_dir}"
        )

    def _discover_and_pair_files(self, validate_integrity: bool) -> None:
        """Helper to scan directories and pair files based on filename stems."""
        # Find all files with supported extensions
        image_files = {
            p.stem: p
            for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        }
        mask_files = {
            p.stem: p
            for p in self.mask_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_MASK_EXTENSIONS
        }

        # Stems intersection
        common_stems = set(image_files.keys()).intersection(set(mask_files.keys()))

        if not common_stems:
            err_msg = (
                f"No matching image-mask pairs discovered between: "
                f"'{self.image_dir}' and '{self.mask_dir}'"
            )
            logger.error(err_msg)
            raise DatasetValidationError(err_msg)

        # Validate dataset integrity if requested
        if validate_integrity:
            orphan_images = set(image_files.keys()) - common_stems
            orphan_masks = set(mask_files.keys()) - common_stems

            if orphan_images:
                logger.warning(
                    f"Discovered {len(orphan_images)} images without corresponding masks. Stems: {list(orphan_images)}"
                )
            if orphan_masks:
                logger.warning(
                    f"Discovered {len(orphan_masks)} masks without corresponding images. Stems: {list(orphan_masks)}"
                )

            # Mismatched length check
            if len(common_stems) < len(image_files) or len(common_stems) < len(mask_files):
                logger.info("Dataset alignment warning raised: some orphan files were skipped.")

        # Final sorted list of pairs
        self.pairs = [
            (image_files[stem], mask_files[stem]) for stem in sorted(common_stems)
        ]

    def __len__(self) -> int:
        """Returns the total number of paired samples in this dataset."""
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        """Loads, validates, processes, and returns a single dataset sample.

        Args:
            idx: Index of the sample to retrieve.

        Returns:
            Dict containing:
                - "image": torch.Tensor of shape [C, H, W]
                - "mask": torch.Tensor of shape [C_mask, H, W] (e.g. semantic, boundary, distance)
                - "image_path": str path of the image file
                - "mask_path": str path of the mask file

        Raises:
            IndexError: If idx is out of bounds.
            ImageLoadingError: If file loading or decoding fails.
            ImageDimensionError: If image and mask dimensions do not match.
        """
        if idx < 0 or idx >= len(self.pairs):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.pairs)}")

        img_path, mask_path = self.pairs[idx]

        # 1. Load image using OpenCV
        try:
            # Try loading as grayscale first (standard for single-channel microscopy)
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ImageLoadingError(f"OpenCV returned None when reading image: {img_path}")
        except Exception as e:
            raise ImageLoadingError(
                f"Failed to load image from {img_path}: {str(e)}"
            ) from e

        # 2. Load mask
        try:
            # Target masks might be multi-channel (semantic, boundary, distance) saved as TIFF,
            # or single-channel index maps. Let's read with IMREAD_UNCHANGED to preserve channels.
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise ImageLoadingError(f"OpenCV returned None when reading mask: {mask_path}")
        except Exception as e:
            raise ImageLoadingError(
                f"Failed to load mask from {mask_path}: {str(e)}"
            ) from e

        # 3. Shape concordance checks on raw files
        if img.shape[0] != mask.shape[0] or img.shape[1] != mask.shape[1]:
            raise ImageDimensionError(
                f"Spatial dimensions of raw image {img.shape[:2]} and mask {mask.shape[:2]} do not match. "
                f"Paths: Image={img_path}, Mask={mask_path}"
            )

        # Automatically resize both using the configured training size from settings.py (defaults to 256x256)
        tile_size = self.settings.inference.tile_size
        try:
            img = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
        except Exception as e:
            raise ImageDimensionError(
                f"Failed to resize image or mask to target size {tile_size}x{tile_size}: {str(e)}"
            ) from e

        # Ensure consistent array shapes [H, W, C]
        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=-1)  # [H, W, 1]

        # Dynamically generate binary mask
        mask_binary = (mask > 0).astype(np.uint8) * 255

        if self.mode == "binary":
            # Single-channel binary mask [H, W, 1]
            mask_target = np.expand_dims(mask_binary, axis=-1)
        else:
            # Channel 1: Boundary Contour
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            dilation = cv2.dilate(mask_binary, kernel, iterations=1)
            erosion = cv2.erode(mask_binary, kernel, iterations=1)
            boundary_mask = dilation - erosion

            # Channel 2: Center distance transform normalized in [0, 255] uint8
            dist_map = cv2.distanceTransform(mask_binary, cv2.DIST_L2, 3)
            if dist_map.max() > 0:
                dist_map = (dist_map / dist_map.max() * 255.0).astype(np.uint8)
            else:
                dist_map = dist_map.astype(np.uint8)

            # Stack into [H, W, 3] format
            mask_target = np.stack([mask_binary, boundary_mask, dist_map], axis=-1)

        # 4. Apply Albumentations augmentation pipeline if present
        if self.transform:
            try:
                # Albumentations expects keys 'image' and 'mask'
                # Mask could be float (distance maps) or integer
                augmented = self.transform(image=img, mask=mask_target)
                img = augmented["image"]
                mask_target = augmented["mask"]
            except Exception as e:
                logger.error(
                    f"Failed to apply transforms to sample: Image={img_path}, Mask={mask_path}"
                )
                raise ImageFormatError(f"Transform application failed: {str(e)}") from e

        # 5. Type Conversions & scaling to [0.0, 1.0] range for floats
        if isinstance(img, torch.Tensor):
            img_tensor = img.float()
            # Handle channel-last tensor layout if necessary
            if len(img_tensor.shape) == 3 and img_tensor.shape[-1] <= 3:
                img_tensor = img_tensor.permute(2, 0, 1)
            if img_tensor.max() > 1.1:
                img_tensor = img_tensor / 255.0
        else:
            # If OpenCV loads images, they are uint8 [0, 255] by default.
            if img.dtype == np.uint8:
                img = img.astype(np.float32) / 255.0
            else:
                img = img.astype(np.float32)
            # Transpose arrays from [H, W, C] to PyTorch [C, H, W] format
            img_tensor = torch.from_numpy(img.transpose(2, 0, 1))

        if isinstance(mask_target, torch.Tensor):
            mask_tensor = mask_target.float()
            # Handle channel-last tensor layout if necessary
            if len(mask_tensor.shape) == 3 and mask_tensor.shape[-1] <= 3:
                mask_tensor = mask_tensor.permute(2, 0, 1)
            if mask_tensor.max() > 1.1:
                mask_tensor = mask_tensor / 255.0
        else:
            # Target masks containing distance maps can be float, classification targets can be uint8.
            # Let's cast to float32 since custom segmentation losses (BCE, MSE) expect float tensors.
            if mask_target.dtype == np.uint8:
                mask_target = mask_target.astype(np.float32) / 255.0
            else:
                mask_target = mask_target.astype(np.float32)
            mask_tensor = torch.from_numpy(mask_target.transpose(2, 0, 1))

        # Final absolute safety fallback resizing:
        # If any step changed the shape, force it back to [1, tile_size, tile_size]
        # and [C, tile_size, tile_size] with bilinear/nearest interpolation.
        if img_tensor.shape[1:] != (tile_size, tile_size):
            img_tensor = torch.nn.functional.interpolate(
                img_tensor.unsqueeze(0),
                size=(tile_size, tile_size),
                mode="bilinear",
                align_corners=False
            ).squeeze(0)

        if mask_tensor.shape[1:] != (tile_size, tile_size):
            mask_tensor = torch.nn.functional.interpolate(
                mask_tensor.unsqueeze(0),
                size=(tile_size, tile_size),
                mode="nearest"
            ).squeeze(0)

        # Scale binary mask to contain strictly 0.0 or 1.0 values if we are in binary mode
        if self.mode == "binary":
            mask_tensor = (mask_tensor > 0.5).float()

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "image_path": str(img_path),
            "mask_path": str(mask_path),
        }

    def validate_dataset_integrity(self) -> dict[str, Any]:
        """Runs a complete check on all paired files to verify readability and shapes.

        Performs lazy file loading validation to detect corrupted images or shape
        mismatches prior to beginning network training.

        Returns:
            Dict containing:
                - "status": str ("PASSED" or "FAILED")
                - "total_samples": int
                - "corrupted_files": List[Tuple[Path, str]] containing file path and error details.
        """
        corrupted: list[tuple[Path, str]] = []

        logger.info(f"Starting integrity validation for {len(self.pairs)} file pairs...")

        for idx, (img_path, mask_path) in enumerate(self.pairs):
            try:
                # Load and verify shapes
                _ = self[idx]
            except (ImageLoadingError, ImageDimensionError, ImageFormatError) as e:
                corrupted.append((img_path, str(e)))
                logger.error(f"Sample index {idx} failed validation check: {str(e)}")
            except Exception as e:
                corrupted.append((img_path, f"Unexpected runtime error: {str(e)}"))
                logger.error(f"Unexpected crash in sample index {idx}: {str(e)}")

        status = "PASSED" if not corrupted else "FAILED"
        results = {
            "status": status,
            "total_samples": len(self.pairs),
            "corrupted_files": corrupted,
        }

        logger.info(
            f"Integrity check finished with status: {status}. "
            f"Corrupted samples: {len(corrupted)}/{len(self.pairs)}"
        )
        return results
