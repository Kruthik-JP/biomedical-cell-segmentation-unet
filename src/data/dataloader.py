"""PyTorch DataLoader utility for the Biomedical Cell Segmentation project.

Provides helper functions to build train, validation, and test loaders, with support
for reproducible dataset splitting and multi-threaded background prefetching.
"""

import torch
from torch.utils.data import DataLoader, random_split, Subset
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

# Import settings, logger, dataset, and exceptions
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger
from src.data.dataset import CellSegmentationDataset
from src.utils.exceptions import DatasetError

logger = get_logger(__name__)


def create_dataloaders_from_split(
    dataset: CellSegmentationDataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    settings: Optional[AppSettings] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Dynamically splits a single dataset into train, validation, and test loaders.

    Splits the dataset using a seeded generator to guarantee that sample allocations
    remain identical and reproducible across different training environments.

    Args:
        dataset: The combined CellSegmentationDataset instance.
        train_ratio: Fraction of the dataset to allocate for training.
        val_ratio: Fraction of the dataset to allocate for validation.
        test_ratio: Fraction of the dataset to allocate for testing.
        settings: Optional AppSettings instance.
        batch_size: Optional batch size override.
        num_workers: Optional workers override.
        pin_memory: Optional memory pin override.

    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: The train, validation, and test loaders.

    Raises:
        DatasetError: If split ratios are invalid or splitting process fails.
    """
    settings = settings or load_settings()

    # Validate split ratios
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0) or not (0.0 < test_ratio < 1.0):
        raise DatasetError(f"Split ratios must be between 0.0 and 1.0. Ratios: ({train_ratio}, {val_ratio}, {test_ratio})")
    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5:
        raise DatasetError(f"Split ratios must sum to 1.0. Sum: {train_ratio + val_ratio + test_ratio}")

    total_size = len(dataset)
    if total_size < 3:
        raise DatasetError(f"Dataset has only {total_size} samples. Insufficient data to split.")

    # Calculate split sizes
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size  # Absorb remainder to match total size exactly

    logger.info(
        f"Splitting dataset of size {total_size} with ratios ({train_ratio:.2f}, {val_ratio:.2f}, {test_ratio:.2f}). "
        f"Sizes: Train={train_size}, Val={val_size}, Test={test_size}"
    )

    # Reproducible seed generator
    generator = torch.Generator().manual_seed(settings.system.random_seed)
    
    try:
        train_set, val_set, test_set = random_split(
            dataset, [train_size, val_size, test_size], generator=generator
        )
    except Exception as e:
        raise DatasetError(f"Failed to execute random split: {str(e)}") from e

    # Build data loaders using shared parameters
    train_loader = build_dataloader(
        train_set,
        shuffle=True,
        settings=settings,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = build_dataloader(
        val_set,
        shuffle=False,
        settings=settings,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = build_dataloader(
        test_set,
        shuffle=False,
        settings=settings,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader


def build_dataloader(
    dataset: Union[CellSegmentationDataset, Subset],
    shuffle: bool,
    settings: Optional[AppSettings] = None,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
) -> DataLoader:
    """Builds a single configured PyTorch DataLoader instance.

    Args:
        dataset: The Dataset or Subset to load data from.
        shuffle: Whether to shuffle data keys during epochs.
        settings: Optional AppSettings instance.
        batch_size: Override for batch size (defaults to settings configuration).
        num_workers: Override for worker count (defaults to settings configuration).
        pin_memory: Override for memory pin configuration (defaults to settings).

    Returns:
        DataLoader: The configured PyTorch DataLoader.
    """
    settings = settings or load_settings()

    # Load defaults from config parameters
    bs = batch_size if batch_size is not None else settings.training.batch_size
    workers = num_workers if num_workers is not None else settings.training.num_workers
    pin = pin_memory if pin_memory is not None else settings.training.pin_memory

    # Use persistent workers if we use multiple background threads to save overhead
    persistent = workers > 0

    logger.debug(
        f"Building DataLoader: batch_size={bs}, shuffle={shuffle}, "
        f"num_workers={workers}, pin_memory={pin}, persistent_workers={persistent}"
    )

    try:
        return DataLoader(
            dataset=dataset,
            batch_size=bs,
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=pin,
            persistent_workers=persistent,
            drop_last=False,
        )
    except Exception as e:
        raise DatasetError(f"Failed to construct DataLoader: {str(e)}") from e
