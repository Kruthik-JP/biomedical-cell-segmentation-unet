"""Executable inference pipeline script for the Biomedical Cell Segmentation project.

Loads the best model weights, processes a single image or a folder of images, runs U-Net
inference and marker-controlled watershed segmentation, extracts cell statistics, and
generates report files and visualizations.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Import project modules
from src.config.settings import AppSettings, load_settings
from src.inference.predictor import CellPredictor
from src.morphology.features import extract_morphological_features
from src.postprocessing.watershed import segment_instances_watershed
from src.preprocessing.image_loader import load_microscopy_image
from src.utils.exceptions import InferenceError
from src.utils.logger import get_logger
from src.visualization.plots import (
    plot_instances_and_boundaries,
    plot_morphology_overlays,
)

logger = get_logger(__name__)


def process_single_prediction(
    image_path: Path,
    predictor: CellPredictor,
    settings: AppSettings,
    output_pred_dir: Path,
    output_report_dir: Path,
    prefix_mode: bool = False,
) -> None:
    """Preprocesses a single image, runs inference, postprocessing, and saves outputs.

    Args:
        image_path: Path to the target image file.
        predictor: Loaded CellPredictor instance.
        settings: Application settings container.
        output_pred_dir: Directory where prediction visualisations will be written.
        output_report_dir: Directory where morphology CSV tables will be written.
        prefix_mode: If True, prefixes generated filenames with the image stem name
            to avoid overwriting when running batch evaluations.

    Raises:
        InferenceError: If prediction or postprocessing step fails.
    """
    logger.info(f"Loading and processing image: {image_path}")

    try:
        # 1. Preprocess: Load image as grayscale numpy array
        image = load_microscopy_image(image_path, as_grayscale=True, settings=settings)

        # 2. U-Net Inference
        results = predictor.predict_image(image)
        semantic_prob = results["semantic_prob"]
        boundary_prob = results["boundary_prob"]
        distance_map = results["distance_map"]
        inference_time_ms = results["inference_time_ms"]

        # 3. Postprocessing: Watershed Instance Segmentation
        binary_mask, instance_mask, num_cells = segment_instances_watershed(
            semantic_prob=semantic_prob,
            boundary_prob=boundary_prob,
            distance_map=distance_map,
            settings=settings,
            clear_border_cells=False,
            min_cell_area_pixels=15,
        )

        # 4. Feature Extraction: Morphological analysis
        df, summary = extract_morphological_features(instance_mask)

        # 5. Determine output file naming convention
        stem = image_path.stem
        if prefix_mode:
            orig_name = f"{stem}_original.png"
            prob_name = f"{stem}_probability_map.png"
            sem_name = f"{stem}_semantic_mask.png"
            bound_name = f"{stem}_boundary_mask.png"
            dist_name = f"{stem}_distance_map.png"
            inst_name = f"{stem}_instance_segmentation"  # Extension added by plotting utilities
            overlay_name = f"{stem}_overlay"
            features_file = f"{stem}_morphology_features.csv"
            summary_file = f"{stem}_morphology_summary.csv"
        else:
            orig_name = "original.png"
            prob_name = "probability_map.png"
            sem_name = "semantic_mask.png"
            bound_name = "boundary_mask.png"
            dist_name = "distance_map.png"
            inst_name = "instance_segmentation"
            overlay_name = "overlay"
            features_file = "morphology_features.csv"
            summary_file = "morphology_summary.csv"

        # 6. Save raw image and prediction mask maps to disk
        cv2.imwrite(str(output_pred_dir / orig_name), (image * 255.0).astype(np.uint8) if image.max() <= 1.01 else image)
        cv2.imwrite(str(output_pred_dir / prob_name), (semantic_prob * 255.0).astype(np.uint8))
        cv2.imwrite(str(output_pred_dir / sem_name), (results["semantic_mask"] * 255).astype(np.uint8))
        cv2.imwrite(str(output_pred_dir / bound_name), (results["boundary_mask"] * 255).astype(np.uint8))

        # Colorize distance map for visualization
        dist_scaled = (distance_map * 255.0).astype(np.uint8)
        dist_colorized = cv2.applyColorMap(dist_scaled, cv2.COLORMAP_JET)
        cv2.imwrite(str(output_pred_dir / dist_name), dist_colorized)

        # 7. Generate and save overlay and boundary figures (both PNG and PDF formats)
        plot_instances_and_boundaries(image, instance_mask, output_pred_dir / inst_name)
        plot_morphology_overlays(image, df, output_pred_dir / overlay_name)

        # 8. Export CSV measurements
        # Custom save structure to accommodate prefix names
        output_report_dir.mkdir(parents=True, exist_ok=True)
        try:
            df.to_csv(output_report_dir / features_file, index=False)
        except PermissionError:
            import time
            suffix = int(time.time())
            fallback_features_file = f"{Path(features_file).stem}_{suffix}.csv"
            logger.warning(
                f"Permission denied when writing to {features_file} (likely locked by another process). "
                f"Saving to fallback location: {fallback_features_file}"
            )
            df.to_csv(output_report_dir / fallback_features_file, index=False)

        try:
            summary_df = pd.DataFrame([summary])
            summary_df.to_csv(output_report_dir / summary_file, index=False)
        except PermissionError:
            import time
            suffix = int(time.time())
            fallback_summary_file = f"{Path(summary_file).stem}_{suffix}.csv"
            logger.warning(
                f"Permission denied when writing to {summary_file} (likely locked by another process). "
                f"Saving to fallback location: {fallback_summary_file}"
            )
            summary_df.to_csv(output_report_dir / fallback_summary_file, index=False)

        # 9. Print formatted summary to console
        print(f"\nImage Name : {image_path.name}")
        print(f"Inference Time : {inference_time_ms:.2f} ms")
        print(f"Number of Cells : {num_cells}")
        print(f"Average Area : {summary['mean_area']:.2f} px")
        print(f"Average Circularity : {summary['mean_circularity']:.3f}")

    except Exception as e:
        logger.error(f"Inference pipeline crashed for sample {image_path.name}: {str(e)}")
        raise InferenceError(f"Prediction pipeline failed for {image_path.name}: {str(e)}") from e


def main() -> None:
    """Entry point for running command-line inference pipelines."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end inference and morphological analysis on cell microscopy images."
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to a single microscopy image file.",
    )
    parser.add_argument(
        "--folder",
        type=str,
        default=None,
        help="Path to a directory containing multiple microscopy images.",
    )

    args = parser.parse_args()

    # Verify input options
    if args.image is None and args.folder is None:
        parser.print_help()
        print("\nError: You must specify either --image or --folder parameter.")
        return

    # Load configurations
    settings = load_settings()

    # Standardize output locations
    output_pred_dir = settings.paths.outputs_dir / "predictions"
    output_report_dir = settings.paths.outputs_dir / "reports"
    output_pred_dir.mkdir(parents=True, exist_ok=True)
    output_report_dir.mkdir(parents=True, exist_ok=True)

    # Initialize predictor (automatically loads best_model.ckpt)
    # The default constructor of CellPredictor automatically checks settings.paths.checkpoint_dir / "best_model.ckpt"
    # We override checkpoint_dir in settings to outputs/checkpoints to match train.py logic
    settings.paths.checkpoint_dir = settings.paths.outputs_dir / "checkpoints"
    predictor = CellPredictor(settings=settings)

    if args.image:
        image_path = Path(args.image)
        process_single_prediction(
            image_path=image_path,
            predictor=predictor,
            settings=settings,
            output_pred_dir=output_pred_dir,
            output_report_dir=output_report_dir,
            prefix_mode=False,
        )

    if args.folder:
        folder_path = Path(args.folder)
        if not folder_path.exists() or not folder_path.is_dir():
            print(f"Error: Specified folder does not exist: {folder_path}")
            return

        # Supported formats filter
        from src.utils.constants import SUPPORTED_IMAGE_EXTENSIONS
        discovered_images = [
            p for p in folder_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]

        if not discovered_images:
            print(f"No valid image files found in {folder_path}. Supported: {SUPPORTED_IMAGE_EXTENSIONS}")
            return

        print(f"Discovered {len(discovered_images)} images. Running batch inference...")
        for img_path in discovered_images:
            try:
                process_single_prediction(
                    image_path=img_path,
                    predictor=predictor,
                    settings=settings,
                    output_pred_dir=output_pred_dir,
                    output_report_dir=output_report_dir,
                    prefix_mode=True,  # Enable prefixes to prevent overwrites in batch runs
                )
            except Exception as e:
                print(f"Skipping image {img_path.name} due to execution failure.")
                logger.warning(f"Batch prediction skipped image {img_path.name}: {str(e)}")


if __name__ == "__main__":
    main()
