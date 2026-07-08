"""Kaggle Data Science Bowl 2018 dataset preparation and mask merging pipeline.

Discovers raw sample folders, validates image-mask alignments, merges individual cell
masks into a unified binary mask, and exports a clean dataset with statistical reporting.
"""

import json
import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple, Any, Optional

# Import configurations, logging, and custom exceptions
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger
from src.utils.exceptions import (
    BiomedicalAIError,
    DatasetNotFoundError,
    DatasetValidationError,
    ImageLoadingError,
    ImageDimensionError,
)

logger = get_logger(__name__)


class DatasetPreparer:
    """Prepares the raw cell dataset by merging individual mask instances."""

    def __init__(self, settings: Optional[AppSettings] = None):
        """Initializes the dataset preparer with directory structures.

        Args:
            settings: Optional AppSettings instance.
        """
        self.settings = settings or load_settings()

        # Input directories
        self.raw_dir = self.settings.paths.raw_data_dir
        self.train_dir = self.raw_dir / "stage1_train"
        if not self.train_dir.exists():
            # Fall back to root raw directory if stage1_train is not nested
            self.train_dir = self.raw_dir

        # Target output directories
        self.processed_images_dir = self.settings.paths.processed_data_dir / "images"
        self.processed_masks_dir = self.settings.paths.processed_data_dir / "masks"

        # Report output
        self.report_dir = self.settings.paths.outputs_dir / "reports"

        # Statistics trackers
        self.total_samples = 0
        self.processed_samples = 0
        self.skipped_samples = 0
        self.cell_counts: List[int] = []
        self.size_distribution: Dict[str, int] = {}
        self.total_masks_merged = 0

    def discover_samples(self) -> List[Path]:
        """Discovers raw sample folders in the dataset.

        Returns:
            List[Path]: List of absolute paths to sample folders.

        Raises:
            DatasetNotFoundError: If no training directories are located.
        """
        if not self.train_dir.exists():
            raise DatasetNotFoundError(f"Training directory does not exist: {self.train_dir}")

        samples = [p for p in self.train_dir.iterdir() if p.is_dir()]
        self.total_samples = len(samples)

        if not samples:
            raise DatasetNotFoundError(f"No sample directories discovered under: {self.train_dir}")

        logger.info(f"Discovered {self.total_samples} raw sample directories.")
        return samples

    def load_image(self, image_folder: Path) -> Tuple[np.ndarray, Path]:
        """Loads the raw microscopy image from the sample's image folder.

        Args:
            image_folder: Path to the 'images' subdirectory.

        Returns:
            Tuple[np.ndarray, Path]: Loaded image array and its source path.

        Raises:
            ImageLoadingError: If the folder is empty or image is unreadable.
        """
        image_files = list(image_folder.iterdir())
        if not image_files:
            raise ImageLoadingError(f"No image files found in folder: {image_folder}")

        image_path = image_files[0]
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ImageLoadingError(f"Failed to read image at path: {image_path}")

        return image, image_path

    def load_masks(self, mask_folder: Path) -> List[Tuple[np.ndarray, Path]]:
        """Loads all individual instance masks from the sample's mask folder.

        Args:
            mask_folder: Path to the 'masks' subdirectory.

        Returns:
            List[Tuple[np.ndarray, Path]]: List of loaded masks and their paths.

        Raises:
            ImageLoadingError: If the masks folder is empty or contains unreadable files.
        """
        mask_files = list(mask_folder.iterdir())
        if not mask_files:
            raise ImageLoadingError(f"No mask files found in folder: {mask_folder}")

        loaded_masks = []
        for mask_path in mask_files:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ImageLoadingError(f"Failed to read mask at path: {mask_path}")
            loaded_masks.append((mask, mask_path))

        return loaded_masks

    def merge_masks(self, masks: List[np.ndarray]) -> np.ndarray:
        """Merges a list of individual cell instance masks into one binary mask.

        Args:
            masks: List of individual mask arrays.

        Returns:
            np.ndarray: Merged binary mask where background is 0 and cells are 255.
        """
        # Initialize a blank canvas of the same shape as the first mask
        merged = np.zeros(masks[0].shape, dtype=np.uint8)

        # Bitwise OR operation across all mask arrays
        for mask in masks:
            merged = cv2.bitwise_or(merged, mask)

        # Ensure strict binary output: 0 for background, 255 for cell foreground
        merged_binary = np.zeros_like(merged, dtype=np.uint8)
        merged_binary[merged > 0] = 255

        return merged_binary

    def validate_sample(
        self,
        image: np.ndarray,
        masks: List[Tuple[np.ndarray, Path]],
        image_path: Path,
    ) -> bool:
        """Validates that a sample's image and masks dimensions align.

        Args:
            image: Loaded image array.
            masks: List of loaded masks and paths.
            image_path: Source path of the image.

        Returns:
            bool: True if sample dimensions align, False otherwise.
        """
        img_h, img_w = image.shape[:2]

        for mask_arr, mask_path in masks:
            mask_h, mask_w = mask_arr.shape[:2]
            if img_h != mask_h or img_w != mask_w:
                logger.warning(
                    f"Dimension mismatch in sample: Image={image_path.parent.parent.name}. "
                    f"Image size ({img_h}x{img_w}) != Mask size ({mask_h}x{mask_w}) for {mask_path.name}."
                )
                return False

        return True

    def process_sample(self, sample_path: Path, index: int) -> bool:
        """Processes a single raw sample folder, exporting merged outputs.

        Args:
            sample_path: Path to the sample folder.
            index: Sequential target file index (1-indexed).

        Returns:
            bool: True if processed successfully, False if skipped.
        """
        image_folder = sample_path / "images"
        mask_folder = sample_path / "masks"

        # Validate directory structure
        if not image_folder.exists() or not mask_folder.exists():
            logger.warning(f"Skipping sample {sample_path.name}: missing 'images' or 'masks' subfolder.")
            return False

        try:
            # 1. Load image and masks
            image, img_path = self.load_image(image_folder)
            masks_data = self.load_masks(mask_folder)

            # 2. Validate shapes concordance
            if not self.validate_sample(image, masks_data, img_path):
                return False

            # 3. Merge masks
            masks_list = [m[0] for m in masks_data]
            merged_mask = self.merge_masks(masks_list)

            # 4. Save to processed folder
            # Generate sequential output filenames
            filename = f"sample_{index:06d}.png"
            target_image_path = self.processed_images_dir / filename
            target_mask_path = self.processed_masks_dir / filename

            cv2.imwrite(str(target_image_path), image)
            cv2.imwrite(str(target_mask_path), merged_mask)

            # Update stats variables
            h, w = image.shape[:2]
            size_str = f"{h}x{w}"
            self.size_distribution[size_str] = self.size_distribution.get(size_str, 0) + 1
            self.cell_counts.append(len(masks_list))
            self.total_masks_merged += len(masks_list)

            return True

        except (ImageLoadingError, ImageDimensionError) as e:
            logger.warning(f"Skipping corrupted sample {sample_path.name}: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error while processing sample {sample_path.name}: {str(e)}")
            return False

    def process_dataset(self, samples: List[Path]) -> None:
        """Iterates through and processes all raw samples with progress bar.

        Args:
            samples: List of discovered sample folders.
        """
        # Ensure output directories are clean and exist
        self.processed_images_dir.mkdir(parents=True, exist_ok=True)
        self.processed_masks_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Processing raw dataset files into: {self.settings.paths.processed_data_dir}")

        progress = tqdm(samples, desc="Processing Dataset", unit="sample")
        for sample in progress:
            # Index represents next sequential ID
            next_idx = self.processed_samples + 1
            success = self.process_sample(sample, next_idx)

            if success:
                self.processed_samples += 1
            else:
                self.skipped_samples += 1

            progress.set_postfix(processed=self.processed_samples, skipped=self.skipped_samples)

    def generate_statistics(self) -> Dict[str, Any]:
        """Compiles final metrics and distribution maps from the run.

        Returns:
            Dict[str, Any]: Summary dictionary of final metrics.
        """
        if not self.cell_counts:
            avg_cells = 0.0
            min_cells = 0
            max_cells = 0
        else:
            avg_cells = float(np.mean(self.cell_counts))
            min_cells = int(np.min(self.cell_counts))
            max_cells = int(np.max(self.cell_counts))

        return {
            "total_samples": self.total_samples,
            "processed_samples": self.processed_samples,
            "skipped_samples": self.skipped_samples,
            "average_cells_per_image": round(avg_cells, 2),
            "minimum_cells": min_cells,
            "maximum_cells": max_cells,
            "image_size_distribution": self.size_distribution,
            "total_masks_merged": self.total_masks_merged,
        }

    def save_statistics(self, stats: Dict[str, Any]) -> None:
        """Saves generated statistics into JSON format.

        Args:
            stats: Dict containing metrics.
        """
        self.report_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.report_dir / "dataset_statistics.json"

        try:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=4)
            logger.info(f"Saved dataset statistics report to: {report_path}")
        except Exception as e:
            logger.error(f"Failed to save statistics report at {report_path}: {str(e)}")

    def run(self) -> Dict[str, Any]:
        """Main execution entry point for the dataset preparation pipeline.

        Returns:
            Dict[str, Any]: The final compiled statistics.
        """
        try:
            samples = self.discover_samples()
            self.process_dataset(samples)
            stats = self.generate_statistics()
            self.save_statistics(stats)
            return stats
        except BiomedicalAIError as e:
            logger.critical(f"Dataset preparation aborted: {str(e)}")
            raise
        except Exception as e:
            logger.critical(f"Unexpected dataset preparation crash: {str(e)}")
            raise


if __name__ == "__main__":
    preparer = DatasetPreparer()
    preparer.run()
