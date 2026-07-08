"""Production-quality custom exception hierarchy for the Biomedical Cell Segmentation project.

Defines decoupled, domain-specific exception classes to enable robust error handling,
exception chaining, and detailed stack tracing across data preprocessing, training,
inference, morphological analysis, and deployment phases.
"""

from typing import Optional


# ==========================================
# 1. General Base Exception
# ==========================================

class BiomedicalAIError(Exception):
    """Base exception class for all errors in the Biomedical AI system.

    Provides support for a default message that can be overridden with specific
    runtime details.
    """
    default_message = "An error occurred in the Biomedical AI system."

    def __init__(self, message: Optional[str] = None):
        super().__init__(message or self.default_message)


# ==========================================
# 2. Configuration exceptions
# ==========================================

class ConfigurationError(BiomedicalAIError):
    """Raised when there is an error in loading, parsing, or validating configurations."""
    default_message = "Configuration settings are invalid or could not be loaded."


# ==========================================
# 3. Filesystem Exceptions
# ==========================================

class FileValidationError(BiomedicalAIError):
    """Raised when a required file is missing, corrupted, or has invalid permissions."""
    default_message = "File validation failed."


class DirectoryValidationError(BiomedicalAIError):
    """Raised when a directory is missing, cannot be created, or lacks write access."""
    default_message = "Directory validation failed."


# ==========================================
# 4. Dataset Exceptions
# ==========================================

class DatasetError(BiomedicalAIError):
    """Base class for all dataset-related issues."""
    default_message = "An error occurred while handling the dataset."


class DatasetNotFoundError(DatasetError):
    """Raised when the raw or processed dataset cannot be located on disk (e.g. DVC pull missing)."""
    default_message = "Dataset directory or files could not be found."


class DatasetValidationError(DatasetError):
    """Raised when dataset integrity checks fail (e.g. mismatched image-mask counts)."""
    default_message = "Dataset validation failed."


class AnnotationError(DatasetError):
    """Raised when target labels or annotations are corrupted, empty, or format-incompatible."""
    default_message = "Annotation handling or parsing failed."


# ==========================================
# 5. Image Processing Exceptions
# ==========================================

class ImageLoadingError(BiomedicalAIError):
    """Raised when an image fails to load from disk."""
    default_message = "Failed to load image from storage."


class ImageFormatError(BiomedicalAIError):
    """Raised when the image format (e.g. bit-depth, compression) is unsupported."""
    default_message = "Image format is unsupported or invalid."


class ImageDimensionError(BiomedicalAIError):
    """Raised when image dimensions are mismatched, non-divisible, or violate aspect bounds."""
    default_message = "Image dimension constraint violated."


class ImageNormalizationError(BiomedicalAIError):
    """Raised when min-max normalization or histogram equalization (CLAHE) fails."""
    default_message = "Failed to normalize image pixels."


# ==========================================
# 6. Model Exceptions
# ==========================================

class ModelError(BiomedicalAIError):
    """Base class for model-related errors."""
    default_message = "An error occurred in the neural network model."


class ModelInitializationError(ModelError):
    """Raised when model weights, layers, or architecture parameters fail to instantiate."""
    default_message = "Failed to initialize model architecture or weights."


class ModelCheckpointError(ModelError):
    """Raised when a model checkpoint cannot be loaded, saved, or is corrupted."""
    default_message = "Failed to process model checkpoint file."


# ==========================================
# 7. Training Exceptions
# ==========================================

class TrainingError(BiomedicalAIError):
    """Base class for training loop failures."""
    default_message = "An error occurred during model training."


class LossFunctionError(TrainingError):
    """Raised when the loss calculation fails or yields mathematical anomalies (NaN, Inf)."""
    default_message = "Loss calculation failed or returned invalid gradients."


class OptimizerError(TrainingError):
    """Raised when the optimizer setup or learning rate scheduler updates fail."""
    default_message = "Optimizer initialization or step execution failed."


# ==========================================
# 8. Inference Exceptions
# ==========================================

class InferenceError(BiomedicalAIError):
    """Base class for model inference failures."""
    default_message = "An error occurred during model inference."


class PredictionError(InferenceError):
    """Raised when the neural network outputs invalid, shape-mismatched, or empty prediction maps."""
    default_message = "Model prediction failed."


# ==========================================
# 9. Post-Processing Exceptions
# ==========================================

class PostProcessingError(BiomedicalAIError):
    """Base class for post-prediction mask analysis and processing failures."""
    default_message = "Post-processing of predictions failed."


class WatershedError(PostProcessingError):
    """Raised when marker-controlled watershed segmentation fails to separate touching objects."""
    default_message = "Watershed segmentation failed."


# ==========================================
# 10. Morphological Analysis Exceptions
# ==========================================

class MorphologyError(BiomedicalAIError):
    """Base class for physical morphometric profiling errors."""
    default_message = "An error occurred during morphological profiling."


class CellCountingError(MorphologyError):
    """Raised when cell segmentation results indicate invalid or empty counts."""
    default_message = "Failed to count segmented cell instances."


class MeasurementError(MorphologyError):
    """Raised when cell statistics (Area, Circularity) are negative, NaN, or uncalibrated."""
    default_message = "Failed to measure morphometric dimensions."


# ==========================================
# 11. Evaluation Exceptions
# ==========================================

class EvaluationError(BiomedicalAIError):
    """Base class for validation and test metric evaluation errors."""
    default_message = "An error occurred during evaluation."


class MetricCalculationError(EvaluationError):
    """Raised when calculating accuracy metrics (Dice, Jaccard, mAP) yields calculation errors."""
    default_message = "Failed to compute evaluation metrics."


# ==========================================
# 12. Visualization Exceptions
# ==========================================

class VisualizationError(BiomedicalAIError):
    """Raised when rendering overlay graphics or dashboard plots fails."""
    default_message = "Failed to generate overlay or plot visualizations."


# ==========================================
# 13. Deployment Exceptions
# ==========================================

class DeploymentError(BiomedicalAIError):
    """Raised when setting up runtime APIs, serving checkpoints, or compiling to ONNX fails."""
    default_message = "Application deployment initialization failed."
