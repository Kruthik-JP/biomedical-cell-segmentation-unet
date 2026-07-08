"""Unit test suite verifying cell dataset initialization, loading, and value ranges.

Executes shape assertions, values scaling validation, dataset integrity scans,
and random sample extraction checks using pytest.
"""

import random
import numpy as np
import pytest
import torch
from pathlib import Path
from typing import Dict, List, Any

# Import configurations, logger, and custom dataset
from src.config.settings import load_settings
from src.data.dataset import CellSegmentationDataset
from src.utils.logger import get_logger

logger = get_logger(__name__)


def test_cell_segmentation_dataset_integrity() -> None:
    """Verifies dataset instantiation, image-mask pairing, shape constraints, and pixel scaling."""
    # 1. Dataset Initialization
    settings = load_settings()
    
    logger.info("Initializing CellSegmentationDataset for integrity verification...")
    try:
        dataset = CellSegmentationDataset(settings=settings, validate_integrity=True)
    except Exception as e:
        pytest.fail(f"Failed to instantiate CellSegmentationDataset: {str(e)}")

    dataset_len = len(dataset)
    assert dataset_len > 0, "Dataset initialization failed: length is 0."

    # 7. Data Integrity Checks
    image_dir = settings.paths.processed_data_dir / "images"
    mask_dir = settings.paths.processed_data_dir / "masks"

    processed_images = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
    processed_masks = [p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"]

    assert dataset_len == len(processed_images), (
        f"Inconsistent dataset size: dataset reports {dataset_len} samples, "
        f"but raw processed images directory contains {len(processed_images)} files."
    )
    assert dataset_len == len(processed_masks), (
        f"Inconsistent dataset size: dataset reports {dataset_len} samples, "
        f"but raw processed masks directory contains {len(processed_masks)} files."
    )

    # 2. Sample Validation
    logger.info("Loading first sample from dataset for parameter parsing...")
    first_sample = dataset[0]
    
    for key in ["image", "mask", "image_path", "mask_path"]:
        assert key in first_sample, f"Sample dictionary is missing expected key: {key}"

    # 3. Tensor Validation
    image_tensor = first_sample["image"]
    mask_tensor = first_sample["mask"]
    
    assert isinstance(image_tensor, torch.Tensor), "Image object is not a PyTorch Tensor."
    assert isinstance(mask_tensor, torch.Tensor), "Mask object is not a PyTorch Tensor."

    # 4. Shape Validation
    assert len(image_tensor.shape) == 3, f"Image tensor must be 3D [C, H, W], got shape {image_tensor.shape}"
    assert len(mask_tensor.shape) == 3, f"Mask tensor must be 3D [C, H, W], got shape {mask_tensor.shape}"
    
    img_h, img_w = image_tensor.shape[1:]
    msk_h, msk_w = mask_tensor.shape[1:]
    assert (img_h == msk_h) and (img_w == msk_w), (
        f"Spatial dimension mismatch: Image is {img_h}x{img_w}, but Mask is {msk_h}x{msk_w}."
    )

    # 5. Value Validation
    # Raw images should be normalized between 0.0 and 1.0
    assert torch.all(image_tensor >= 0.0) and torch.all(image_tensor <= 1.0), (
        f"Image pixel values out of bounds [0.0, 1.0]. Min: {image_tensor.min()}, Max: {image_tensor.max()}"
    )

    # Mask binary maps should contain strictly 0.0 or 1.0
    unique_mask_vals = torch.unique(mask_tensor)
    for val in unique_mask_vals:
        assert torch.isclose(val, torch.tensor(0.0)) or torch.isclose(val, torch.tensor(1.0)), (
            f"Segmentation masks must contain strictly 0 or 1 values. Found: {val.item()}"
        )

    # 6. Multiple Sample Test
    num_samples_to_test = min(10, dataset_len)
    logger.info(f"Extracting {num_samples_to_test} random samples to verify shape consistency...")
    
    random_indices = random.sample(range(dataset_len), num_samples_to_test)
    expected_image_shape = image_tensor.shape
    expected_mask_shape = mask_tensor.shape

    for idx in random_indices:
        sample = dataset[idx]
        img = sample["image"]
        msk = sample["mask"]
        assert img.shape == expected_image_shape, (
            f"Inconsistent image shape at index {idx}: expected {expected_image_shape}, got {img.shape}"
        )
        assert msk.shape == expected_mask_shape, (
            f"Inconsistent mask shape at index {idx}: expected {expected_mask_shape}, got {msk.shape}"
        )

    # 8. Print Summary Output (printed to standard out during pytest run)
    print(f"\nDataset Size: {dataset_len}")
    print(f"Image Shape: {list(image_tensor.shape)}")
    print(f"Mask Shape: {list(mask_tensor.shape)}")
    print(f"Tensor Types: {image_tensor.dtype} (Image), {mask_tensor.dtype} (Mask)")
    print("Validation Passed")
