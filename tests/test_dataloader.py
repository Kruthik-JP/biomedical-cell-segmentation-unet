"""Unit test suite verifying PyTorch DataLoader pipelines, splits, and reproducibility.

Validates that dataloaders partition inputs correctly, enforce batch shapes,
prevent index overlaps, maintain seeds, and raise custom errors on invalid configs.
"""

import pytest
import torch
from torch.utils.data import DataLoader
from src.config.settings import load_settings
from src.data.dataset import CellSegmentationDataset
from src.data.dataloader import create_dataloaders_from_split, build_dataloader
from src.utils.exceptions import DatasetError

# Mock class to simulate an empty dataset
class MockEmptyDataset(CellSegmentationDataset):
    """Mock dataset class representing an empty dataset for exception verification."""
    def __init__(self) -> None:
        self.pairs = []
    def __len__(self) -> int:
        return 0


def test_dataloader_pipeline() -> None:
    """Tests dataloader creation, split sizes, overlap prevention, batch shapes, and datatypes."""
    settings = load_settings()
    
    # Initialize the main dataset
    dataset = CellSegmentationDataset(settings=settings)
    dataset_size = len(dataset)

    # 1. Create train/validation/test DataLoaders
    # Configure split ratios
    train_ratio, val_ratio, test_ratio = 0.8, 0.1, 0.1
    train_loader, val_loader, test_loader = create_dataloaders_from_split(
        dataset=dataset,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        settings=settings
    )

    # 2. Verify all returned objects are torch.utils.data.DataLoader
    assert isinstance(train_loader, DataLoader), "Train loader is not a PyTorch DataLoader."
    assert isinstance(val_loader, DataLoader), "Validation loader is not a PyTorch DataLoader."
    assert isinstance(test_loader, DataLoader), "Test loader is not a PyTorch DataLoader."

    # 3. Verify dataset split sizes
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset
    test_dataset = test_loader.dataset

    expected_train_size = int(dataset_size * train_ratio)
    expected_val_size = int(dataset_size * val_ratio)
    expected_test_size = dataset_size - expected_train_size - expected_val_size

    assert len(train_dataset) == expected_train_size, f"Train split size mismatch: {len(train_dataset)} vs {expected_train_size}"
    assert len(val_dataset) == expected_val_size, f"Val split size mismatch: {len(val_dataset)} vs {expected_val_size}"
    assert len(test_dataset) == expected_test_size, f"Test split size mismatch: {len(test_dataset)} vs {expected_test_size}"

    # 4. Verify train+val+test equals dataset size
    assert len(train_dataset) + len(val_dataset) + len(test_dataset) == dataset_size, (
        f"Sum of splits ({len(train_dataset) + len(val_dataset) + len(test_dataset)}) "
        f"does not match total dataset size ({dataset_size})."
    )

    # 5. Verify no overlap between subsets
    train_indices = set(train_dataset.indices)
    val_indices = set(val_dataset.indices)
    test_indices = set(test_dataset.indices)

    assert train_indices.isdisjoint(val_indices), "Index overlap detected between Train and Validation subsets."
    assert train_indices.isdisjoint(test_indices), "Index overlap detected between Train and Test subsets."
    assert val_indices.isdisjoint(test_indices), "Index overlap detected between Validation and Test subsets."

    # 9. Verify batch size matches settings.py config
    expected_batch_size = settings.training.batch_size
    assert train_loader.batch_size == expected_batch_size, (
        f"Dataloader batch size ({train_loader.batch_size}) does not match settings ({expected_batch_size})."
    )

    # Fetch a single batch from the training loader
    batch = next(iter(train_loader))
    images = batch["image"]
    masks = batch["mask"]

    # 6. Verify batch shape: [B, C, H, W]
    b, c, h, w = images.shape
    assert b == expected_batch_size or b < expected_batch_size, f"Invalid batch dimension B: {b}"
    assert c == 1, f"Grayscale image should have exactly 1 channel, got {c}"
    assert h == 256, f"Expected height 256, got {h}"
    assert w == 256, f"Expected width 256, got {w}"

    # Verify mask batch shape
    mb, mc, mh, mw = masks.shape
    assert mb == b, f"Mask batch size mismatch: {mb} vs {b}"
    assert mc == 3, f"Mask should have exactly 3 channels (semantic, boundary, distance), got {mc}"
    assert mh == 256, f"Expected mask height 256, got {mh}"
    assert mw == 256, f"Expected mask width 256, got {mw}"

    # 7. Verify image dtype=torch.float32
    assert images.dtype == torch.float32, f"Expected image dtype torch.float32, got {images.dtype}"

    # 8. Verify mask dtype=torch.float32
    assert masks.dtype == torch.float32, f"Expected mask dtype torch.float32, got {masks.dtype}"

    # 10. Verify reproducible random split using the configured random seed
    train_loader_run2, _, _ = create_dataloaders_from_split(
        dataset=dataset,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        settings=settings
    )
    assert train_loader.dataset.indices == train_loader_run2.dataset.indices, (
        "Dataloader index splits are non-reproducible across identical runs."
    )

    # Print Summary Output
    print(f"\nTrain Samples: {len(train_dataset)}")
    print(f"Validation Samples: {len(val_dataset)}")
    print(f"Test Samples: {len(test_dataset)}")
    print(f"Batch Shape: {list(images.shape)}")
    print("All DataLoader tests passed")


def test_dataloader_exceptions() -> None:
    """Verifies that invalid splits and empty datasets raise appropriate exceptions."""
    settings = load_settings()
    dataset = CellSegmentationDataset(settings=settings)

    # 11. Verify invalid split ratios raise DatasetError
    with pytest.raises(DatasetError):
        # Ratios that do not sum to 1.0
        create_dataloaders_from_split(dataset, train_ratio=0.8, val_ratio=0.3, test_ratio=0.1, settings=settings)

    with pytest.raises(DatasetError):
        # Out of bounds ratios
        create_dataloaders_from_split(dataset, train_ratio=1.2, val_ratio=-0.1, test_ratio=0.0, settings=settings)

    # 12. Verify empty dataset raises DatasetError
    empty_dataset = MockEmptyDataset()
    with pytest.raises(DatasetError):
        create_dataloaders_from_split(empty_dataset, settings=settings)
