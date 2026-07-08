"""Post-processing pipeline using marker-controlled watershed instance segmentation.

Processes raw U-Net multi-task output maps (semantic probability, boundary contour,
and distance map) to separate touching cells, fill holes, remove noise, and extract
calibrated cell instance labels.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed, clear_border
from skimage.morphology import remove_small_objects
from typing import Tuple, Optional

# Import settings, logging, and exceptions
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger
from src.utils.exceptions import WatershedError

logger = get_logger(__name__)


def segment_instances_watershed(
    semantic_prob: np.ndarray,
    boundary_prob: np.ndarray,
    distance_map: np.ndarray,
    settings: Optional[AppSettings] = None,
    clear_border_cells: bool = False,
    min_cell_area_pixels: int = 15,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Applies marker-controlled watershed to segment touching cell instances.

    Steps:
      1. Thresholds semantic mask and subtracts boundary contour maps.
      2. Fills internal cell holes.
      3. Identifies local peak maxima on the distance transform map inside cell masks.
      4. Generates unique labels for local peaks to act as watershed seeds.
      5. Runs watershed topography propagation to split touching borders.
      6. Filters out noise smaller than min_cell_area_pixels.
      7. Cleans up edge-touching boundaries (optional).

    Args:
        semantic_prob: Predicted semantic probability map [H, W].
        boundary_prob: Predicted boundary contour probability map [H, W].
        distance_map: Predicted centroid distance transform map [H, W].
        settings: Optional AppSettings instance.
        clear_border_cells: If True, removes cells touching the image borders.
        min_cell_area_pixels: Minimum pixel area size to keep cell instances.

    Returns:
        Tuple[np.ndarray, np.ndarray, int]: Containing:
            - binary_mask: Boolean map [H, W] of segmented cell pixels.
            - instance_mask: Integer label map [H, W] (0=bg, 1, 2... = individual cells).
            - num_cells: Total integer count of segmented cell instances.

    Raises:
        WatershedError: If computation fail due to invalid dimensions or array types.
    """
    settings = settings or load_settings()

    # Input validation checks
    if semantic_prob.shape != boundary_prob.shape or semantic_prob.shape != distance_map.shape:
        raise WatershedError(
            f"Shape mismatch in postprocessing: semantic={semantic_prob.shape}, "
            f"boundary={boundary_prob.shape}, distance={distance_map.shape}"
        )

    try:
        # Load thresholds from configurations
        sem_thresh = settings.inference.semantic_threshold
        bound_thresh = settings.inference.boundary_threshold
        dist_thresh = settings.inference.distance_threshold

        # 1. Binary Thresholding: get raw foreground and boundaries
        foreground = (semantic_prob >= sem_thresh).astype(np.uint8)
        boundary = (boundary_prob >= bound_thresh).astype(np.uint8)

        # Subtract boundary channels from cell body to pre-isolate touching instances
        cell_regions = np.clip(foreground - boundary, 0, 1).astype(bool)

        # 2. Hole Filling: fill interior vacuoles in binary cells
        cell_regions = ndi.binary_fill_holes(cell_regions)

        # 3. Peak Maxima Detection: detect seed points on distance transform surface
        # Mask the distance map using clean cell regions
        masked_distance = distance_map * cell_regions

        # Extract local peaks coordinates
        # min_distance limits overlapping center seeds (set to 3 pixels)
        local_max_coords = peak_local_max(
            masked_distance,
            min_distance=3,
            threshold_abs=dist_thresh,
            labels=cell_regions,
        )

        if len(local_max_coords) == 0:
            # No nuclei detected, return blank arrays
            logger.warning("No local peak markers detected in distance map. Returning empty masks.")
            return np.zeros_like(semantic_prob, dtype=bool), np.zeros_like(semantic_prob, dtype=np.int32), 0

        # 4. Marker Generation: label each peak coordinate uniquely
        peaks_mask = np.zeros_like(cell_regions, dtype=bool)
        peaks_mask[tuple(local_max_coords.T)] = True
        markers, _ = ndi.label(peaks_mask)

        # 5. Marker-controlled Watershed
        # Negate distance map: peaks become valleys (local basins of attraction)
        instance_labels = watershed(-masked_distance, markers, mask=cell_regions)

        # 6. Small Object Removal: filter out noisy pixel clusters
        instance_labels = remove_small_objects(
            instance_labels, min_size=min_cell_area_pixels
        )

        # 7. Border Cleanup: remove cells sliced by borders if requested
        if clear_border_cells:
            instance_labels = clear_border(instance_labels)

        # Renumber instance labels consecutively [0, 1, 2, ... N]
        unique_labels = np.unique(instance_labels)
        unique_labels = unique_labels[unique_labels > 0]  # Exclude background

        final_instance_mask = np.zeros_like(instance_labels, dtype=np.int32)
        for new_idx, old_label in enumerate(unique_labels, start=1):
            final_instance_mask[instance_labels == old_label] = new_idx

        num_cells = len(unique_labels)
        binary_mask = final_instance_mask > 0

        logger.debug(f"Watershed segmentation complete. Segmented instances: {num_cells}")
        return binary_mask, final_instance_mask, num_cells

    except Exception as e:
        logger.error(f"Post-processing watershed algorithm failed: {str(e)}")
        raise WatershedError(f"Watershed pipeline error: {str(e)}") from e
