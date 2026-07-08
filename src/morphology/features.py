"""Morphological feature extraction for cell instance segmentation masks.

Computes shape profiles (area, perimeter, circularity, solidity, eccentricity) for each
individual cell instance, along with dataset-level metrics using scikit-image.
"""

import numpy as np
import pandas as pd
from skimage.measure import regionprops
from typing import Dict, Any, Tuple

# Import logger and exceptions
from src.utils.logger import get_logger
from src.utils.exceptions import MorphologyError, MeasurementError

logger = get_logger(__name__)


def extract_morphological_features(
    instance_mask: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Extracts physical and shape properties for each cell instance in the mask.

    Computes location, area, perimeter, and standard circularity shape indexes for
    each labeled cell, compiling a pandas DataFrame along with summary stats.

    Args:
        instance_mask: Labeled integer array of shape [H, W], where positive values
            represent unique cell instance IDs and 0 represents the background.

    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]:
            - DataFrame containing one row per cell with physical dimensions.
            - Dict containing dataset-level summary statistics.

    Raises:
        MorphologyError: If the mask format is invalid.
        MeasurementError: If feature extraction encounters mathematical crashes.
    """
    # 1. Validation checks
    if not isinstance(instance_mask, np.ndarray):
        raise MorphologyError("Instance mask must be a NumPy array.")
    if len(instance_mask.shape) != 2:
        raise MorphologyError(
            f"Instance mask must be a 2D array, received shape: {instance_mask.shape}"
        )
    if not np.issubdtype(instance_mask.dtype, np.integer):
        raise MorphologyError(
            f"Instance mask must contain integer labels, received dtype: {instance_mask.dtype}"
        )

    logger.info("Extracting cell shape properties from instance mask...")

    try:
        # Extract regions properties
        props = regionprops(instance_mask)
        cell_data = []

        for prop in props:
            cell_id = prop.label
            area = prop.area
            perimeter = prop.perimeter

            # Compute standard circularity index: 4 * pi * Area / Perimeter^2
            # Bounded to 1.0 to prevent pixelation artifacts from generating circularity > 1
            if perimeter > 0:
                circularity = (4.0 * np.pi * area) / (perimeter ** 2)
                circularity = min(circularity, 1.0)
            else:
                circularity = 0.0

            centroid_y, centroid_x = prop.centroid
            min_row, min_col, max_row, max_col = prop.bbox

            cell_data.append(
                {
                    "cell_id": int(cell_id),
                    "area": float(area),
                    "perimeter": float(perimeter),
                    "centroid_y": float(centroid_y),
                    "centroid_x": float(centroid_x),
                    "bbox_min_row": int(min_row),
                    "bbox_min_col": int(min_col),
                    "bbox_max_row": int(max_row),
                    "bbox_max_col": int(max_col),
                    "circularity": float(circularity),
                    "solidity": float(prop.solidity),
                    "eccentricity": float(prop.eccentricity),
                    "major_axis_length": float(prop.major_axis_length),
                    "minor_axis_length": float(prop.minor_axis_length),
                    "orientation": float(prop.orientation),
                    "equivalent_diameter": float(prop.equivalent_diameter),
                }
            )

        # 2. Build pandas DataFrame
        if not cell_data:
            logger.warning("No cell instances detected in the mask. Returning empty results.")
            df = pd.DataFrame(
                columns=[
                    "cell_id", "area", "perimeter", "centroid_y", "centroid_x",
                    "bbox_min_row", "bbox_min_col", "bbox_max_row", "bbox_max_col",
                    "circularity", "solidity", "eccentricity", "major_axis_length",
                    "minor_axis_length", "orientation", "equivalent_diameter"
                ]
            )
            summary = {
                "total_cell_count": 0,
                "mean_area": 0.0,
                "median_area": 0.0,
                "mean_circularity": 0.0,
                "std_area": 0.0,
            }
            return df, summary

        df = pd.DataFrame(cell_data)

        # 3. Calculate dataset-level summary statistics
        summary = {
            "total_cell_count": len(df),
            "mean_area": float(df["area"].mean()),
            "median_area": float(df["area"].median()),
            "mean_circularity": float(df["circularity"].mean()),
            "std_area": float(df["area"].std()) if len(df) > 1 else 0.0,
        }

        logger.info(
            f"Morphological extraction completed. Cells: {summary['total_cell_count']}, "
            f"Mean Area: {summary['mean_area']:.2f} px, Mean Circularity: {summary['mean_circularity']:.3f}"
        )
        return df, summary

    except Exception as e:
        logger.error(f"Morphological extraction failed: {str(e)}")
        raise MeasurementError(f"Measurement profiling failed: {str(e)}") from e
