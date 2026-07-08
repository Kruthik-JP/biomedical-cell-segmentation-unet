"""Centralized constants configuration for the Biomedical Cell Segmentation project.

This module houses all compile-time invariants, default hyperparameter fallbacks,
allowed format sets, visual configurations, evaluation names, and error templates.
No business logic or mutable global states should exist in this file.
"""

from typing import Final, Tuple

# ==========================================
# 1. Project Information
# ==========================================
PROJECT_NAME: Final[str] = "cell-segmentation-unet"
PROJECT_VERSION: Final[str] = "1.0.0"
PROJECT_DESCRIPTION: Final[str] = (
    "AI-Based Cell Segmentation and Morphological Analysis using multi-task U-Net"
)

# ==========================================
# 2. Supported Formats and Dataset Names
# ==========================================
SUPPORTED_IMAGE_EXTENSIONS: Final[Tuple[str, ...]] = (
    ".png",
    ".tiff",
    ".tif",
    ".jpg",
    ".jpeg",
    ".bmp",
)
SUPPORTED_MASK_EXTENSIONS: Final[Tuple[str, ...]] = (".png", ".tiff", ".tif")
DATASET_NAME_DSB2018: Final[str] = "dsb2018"

# ==========================================
# 3. Preprocessing and Normalization Defaults
# ==========================================
DEFAULT_IMAGE_HEIGHT: Final[int] = 256
DEFAULT_IMAGE_WIDTH: Final[int] = 256
DEFAULT_NUM_CHANNELS: Final[int] = 1

# Min-Max normalization range
NORM_MIN_VAL: Final[float] = 0.0
NORM_MAX_VAL: Final[float] = 1.0

# CLAHE preprocessing parameter defaults
CLAHE_CLIP_LIMIT: Final[float] = 2.0
CLAHE_TILE_GRID_SIZE: Final[Tuple[int, int]] = (8, 8)

# ==========================================
# 4. Model Architectures
# ==========================================
MODEL_NAME_UNET_RESNET34: Final[str] = "unet_resnet34"
MODEL_NAME_VANILLA_UNET: Final[str] = "vanilla_unet"
DEFAULT_NUM_CLASSES: Final[int] = 3  # Semantic mask, boundary contour, object center distance

# ==========================================
# 5. Training Defaults
# ==========================================
DEFAULT_BATCH_SIZE: Final[int] = 16
DEFAULT_LEARNING_RATE: Final[float] = 1e-4
DEFAULT_WEIGHT_DECAY: Final[float] = 1e-5
DEFAULT_MAX_EPOCHS: Final[int] = 100
DEFAULT_EARLY_STOPPING_PATIENCE: Final[int] = 10
DEFAULT_NUM_WORKERS: Final[int] = 4
DEFAULT_RANDOM_SEED: Final[int] = 42

# Loss weights for multi-task heads: [Semantic Loss, Boundary Loss, Distance Loss]
DEFAULT_LOSS_WEIGHTS: Final[Tuple[float, float, float]] = (1.0, 1.0, 0.5)

# ==========================================
# 6. Inference and Post-Processing Defaults
# ==========================================
DEFAULT_TILE_SIZE: Final[int] = 256
DEFAULT_TILE_OVERLAP: Final[int] = 64
DEFAULT_SEMANTIC_THRESHOLD: Final[float] = 0.5
DEFAULT_BOUNDARY_THRESHOLD: Final[float] = 0.5
DEFAULT_DISTANCE_THRESHOLD: Final[float] = 0.3

# ONNX execution targets
ONNX_PROVIDER_CPU: Final[str] = "CPUExecutionProvider"
ONNX_PROVIDER_CUDA: Final[str] = "CUDAExecutionProvider"

# ==========================================
# 7. Logging Config Invariants
# ==========================================
DEFAULT_LOG_LEVEL: Final[str] = "INFO"
DEFAULT_LOG_FORMAT: Final[str] = (
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
LOG_FILE_NAME: Final[str] = "app.log"

# ==========================================
# 8. Standard Output Directory Names
# ==========================================
DIR_NAME_RAW: Final[str] = "raw"
DIR_NAME_PROCESSED: Final[str] = "processed"
DIR_NAME_PREDICTIONS: Final[str] = "predictions"
DIR_NAME_EVALUATION: Final[str] = "evaluation"
DIR_NAME_LOGS: Final[str] = "logs"
DIR_NAME_EXPERIMENTS: Final[str] = "experiments"

# ==========================================
# 9. Standard File Names for Artifacts
# ==========================================
FILE_NAME_METRICS: Final[str] = "metrics.json"
FILE_NAME_CONFIG: Final[str] = "config.yaml"
FILE_NAME_MODEL_ONNX: Final[str] = "model.onnx"
FILE_NAME_BEST_CHECKPOINT: Final[str] = "best_model.ckpt"

# ==========================================
# 10. Evaluation Metric Names
# ==========================================
METRIC_DICE: Final[str] = "dice_similarity_coefficient"
METRIC_IOU: Final[str] = "jaccard_index_iou"
METRIC_MAP: Final[str] = "mean_average_precision_map"
METRIC_MAP_50: Final[str] = "map_at_iou_0.5"
METRIC_MAP_75: Final[str] = "map_at_iou_0.75"

# ==========================================
# 11. Visualization Overlay Colors (RGB Formats)
# ==========================================
COLOR_SEMANTIC_NUCLEUS_RGB: Final[Tuple[int, int, int]] = (0, 255, 0)  # Green
COLOR_BOUNDARY_CONTOUR_RGB: Final[Tuple[int, int, int]] = (255, 0, 0)  # Red
COLOR_OBJECT_CENTER_RGB: Final[Tuple[int, int, int]] = (0, 0, 255)     # Blue

# ==========================================
# 12. Standard System Error Messages
# ==========================================
ERR_FILE_NOT_FOUND: Final[str] = "The specified file could not be found: {}"
ERR_DIR_NOT_FOUND: Final[str] = "The specified directory could not be found: {}"
ERR_DIMENSION_MISMATCH: Final[str] = (
    "Input dimension mismatch. Expected {}, but received target shape {}"
)
ERR_CUDA_OUT_OF_MEMORY: Final[str] = (
    "CUDA out-of-memory detected during execution. Consider decreasing batch_size"
)
ERR_PREPROCESSING_FAILED: Final[str] = "Failed to preprocess raw image: {}"

# ==========================================
# 13. System Environment Variable Names
# ==========================================
ENV_MLFLOW_TRACKING_URI: Final[str] = "MLFLOW_TRACKING_URI"
ENV_CUDA_VISIBLE_DEVICES: Final[str] = "CUDA_VISIBLE_DEVICES"
ENV_LOG_LEVEL: Final[str] = "LOG_LEVEL"
