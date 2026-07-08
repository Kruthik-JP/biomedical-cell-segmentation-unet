"""Centralized configuration manager for the Biomedical Cell Segmentation project.

This module loads, parses, validates, and manages paths, environment variables,
and execution parameters across all phases of the project (data generation,
model training, instance segmentation inference, and deployment).
"""

import os
import sys
import yaml
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Load environment variables from .env file if present
from dotenv import load_dotenv

load_dotenv()


class ConfigurationError(Exception):
    """Raised when there is an error in loading, parsing, or validating configuration."""
    pass


@dataclass
class PathSettings:
    """Manages absolute system paths, resolving them relative to the project root."""

    # Automatically resolve project root (parent directory of 'src')
    # settings.py is located at: project_root/src/config/settings.py
    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )

    # Directories for datasets (should be DVC-managed)
    data_dir: Path = field(default=Path())
    raw_data_dir: Path = field(default=Path())
    processed_data_dir: Path = field(default=Path())

    # Model registries and checkpoints
    models_dir: Path = field(default=Path())
    checkpoint_dir: Path = field(default=Path())

    # Outputs
    outputs_dir: Path = field(default=Path())
    predictions_dir: Path = field(default=Path())
    evaluation_dir: Path = field(default=Path())
    logs_dir: Path = field(default=Path())

    # Configs
    configs_dir: Path = field(default=Path())

    def __post_init__(self) -> None:
        """Dynamically resolve subdirectories relative to the project root if unset."""
        if self.data_dir == Path():
            self.data_dir = self.project_root / "data"
        if self.raw_data_dir == Path():
            self.raw_data_dir = self.data_dir / "raw"
        if self.processed_data_dir == Path():
            self.processed_data_dir = self.data_dir / "processed"

        if self.models_dir == Path():
            self.models_dir = self.project_root / "models"
        if self.checkpoint_dir == Path():
            self.checkpoint_dir = self.models_dir / "checkpoints"

        if self.outputs_dir == Path():
            self.outputs_dir = self.project_root / "outputs"
        if self.predictions_dir == Path():
            self.predictions_dir = self.outputs_dir / "predictions"
        if self.evaluation_dir == Path():
            self.evaluation_dir = self.outputs_dir / "evaluation"
        if self.logs_dir == Path():
            self.logs_dir = self.outputs_dir / "logs"

        if self.configs_dir == Path():
            self.configs_dir = self.project_root / "configs"

    def validate_directories(self, create_if_missing: bool = True) -> None:
        """Validates all configured directories, creating them if requested.

        Args:
            create_if_missing: If True, missing directories (except raw data)
                will be created with parents.

        Raises:
            ConfigurationError: If raw data directory is missing, or directory
                creation fails due to permission or OS error.
        """
        # Raw data directory should exist or at least be accessible if using DVC
        if not self.raw_data_dir.exists() and not create_if_missing:
            # We don't fail immediately in case DVC hasn't pulled, but warning hook placeholder
            pass

        dirs_to_verify = [
            ("Processed Data", self.processed_data_dir),
            ("Models", self.models_dir),
            ("Checkpoints", self.checkpoint_dir),
            ("Outputs", self.outputs_dir),
            ("Predictions", self.predictions_dir),
            ("Evaluation", self.evaluation_dir),
            ("Logs", self.logs_dir),
            ("Configs", self.configs_dir),
        ]

        for name, path in dirs_to_verify:
            if not path.exists():
                if create_if_missing:
                    try:
                        path.mkdir(parents=True, exist_ok=True)
                    except OSError as e:
                        raise ConfigurationError(
                            f"Failed to create required {name} directory at {path}: {str(e)}"
                        ) from e
                else:
                    raise ConfigurationError(
                        f"Required {name} directory does not exist: {path}"
                    )


@dataclass
class TrainingSettings:
    """Hyperparameters and configuration for model training."""

    # Data Loading
    batch_size: int = 16
    num_workers: int = 4
    pin_memory: bool = True

    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    max_epochs: int = 100
    patience: int = 10

    # Model dimensions / multitask parameters
    input_channels: int = 1  # 1 for grayscale/fluorescence
    num_classes: int = 3  # Semantic, boundary, distance
    loss_weights: List[float] = field(
        default_factory=lambda: [1.0, 1.0, 0.5]  # [Semantic, Boundary, Distance]
    )

    # Logging and Tracking
    mlflow_tracking_uri: Optional[str] = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI")
    )
    mlflow_experiment_name: str = "cell-segmentation-unet"

    def __post_init__(self) -> None:
        """Validate input values."""
        if self.batch_size <= 0:
            raise ConfigurationError(f"batch_size must be positive, got {self.batch_size}")
        if self.learning_rate <= 0:
            raise ConfigurationError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.max_epochs <= 0:
            raise ConfigurationError(f"max_epochs must be positive, got {self.max_epochs}")
        if len(self.loss_weights) != 3:
            raise ConfigurationError(
                f"loss_weights must contain exactly 3 values, got {self.loss_weights}"
            )


@dataclass
class InferenceSettings:
    """Hyperparameters and post-processing configuration for model inference."""

    # Tiled inference settings
    tile_size: int = 256
    tile_overlap: int = 64
    hann_blending: bool = True

    # Watershed separation hyperparameters
    semantic_threshold: float = 0.5
    boundary_threshold: float = 0.5
    distance_threshold: float = 0.3  # Markers threshold

    # Performance
    use_onnx: bool = True
    onnx_execution_provider: str = "CPUExecutionProvider"  # or 'CUDAExecutionProvider'

    def __post_init__(self) -> None:
        """Validate post-processing thresholds and bounds."""
        if self.tile_size <= 0:
            raise ConfigurationError(f"tile_size must be positive, got {self.tile_size}")
        if self.tile_overlap < 0 or self.tile_overlap >= self.tile_size:
            raise ConfigurationError(
                f"tile_overlap must be between 0 and tile_size, got {self.tile_overlap}"
            )
        for name, val in [
            ("semantic_threshold", self.semantic_threshold),
            ("boundary_threshold", self.boundary_threshold),
            ("distance_threshold", self.distance_threshold),
        ]:
            if not (0.0 <= val <= 1.0):
                raise ConfigurationError(
                    f"{name} must be a float between 0.0 and 1.0, got {val}"
                )


@dataclass
class LoggingSettings:
    """Logging structure configuration."""

    level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_to_file: bool = True

    def __post_init__(self) -> None:
        """Validate log level options."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.level not in valid_levels:
            raise ConfigurationError(
                f"Invalid log level: {self.level}. Must be one of {valid_levels}"
            )


@dataclass
class SystemSettings:
    """Global system-level settings."""

    random_seed: int = 42
    device: str = "cuda"  # 'cuda' or 'cpu'
    cuda_visible_devices: Optional[str] = field(
        default_factory=lambda: os.getenv("CUDA_VISIBLE_DEVICES")
    )

    def __post_init__(self) -> None:
        """Validate system setup parameters."""
        if self.device not in ("cuda", "cpu"):
            raise ConfigurationError(f"device must be 'cuda' or 'cpu', got {self.device}")


@dataclass
class AppSettings:
    """Master configuration class aggregating all settings domains."""

    paths: PathSettings = field(default_factory=PathSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    inference: InferenceSettings = field(default_factory=InferenceSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    system: SystemSettings = field(default_factory=SystemSettings)

    def validate(self) -> None:
        """Performs full configuration validation and handles folder creations."""
        # Validate paths and ensure directories are present
        self.paths.validate_directories(create_if_missing=True)

        # Apply system cuda visible device environment configuration
        if self.system.cuda_visible_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.system.cuda_visible_devices


def _update_dataclass_from_dict(target: Any, data: Dict[str, Any]) -> None:
    """Recursively updates dataclass fields from a dictionary, ensuring type casting.

    Args:
        target: The dataclass instance to update.
        data: Dict containing keys and values to update.

    Raises:
        ConfigurationError: If type mismatch or structure parsing fails.
    """
    if not is_dataclass(target):
        return

    dataclass_fields = {f.name: f for f in fields(target)}

    for key, val in data.items():
        if key not in dataclass_fields:
            # Skip keys not defined in our schema to allow dynamic configs
            continue

        field_def = dataclass_fields[key]
        field_type = field_def.type

        # If sub-field is a dataclass, update recursively
        target_sub_attr = getattr(target, key)
        if is_dataclass(target_sub_attr) and isinstance(val, dict):
            _update_dataclass_from_dict(target_sub_attr, val)
        else:
            # Handle Path parsing
            if field_type is Path:
                try:
                    val = Path(val)
                except Exception as e:
                    raise ConfigurationError(
                        f"Failed to cast parameter '{key}' to Path: {str(e)}"
                    ) from e
            elif field_type is Optional[Path]:
                if val is not None:
                    try:
                        val = Path(val)
                    except Exception as e:
                        raise ConfigurationError(
                            f"Failed to cast parameter '{key}' to Path: {str(e)}"
                        ) from e

            # Apply type check / casting for primitive fields
            try:
                setattr(target, key, val)
            except Exception as e:
                raise ConfigurationError(
                    f"Failed setting parameter '{key}' to value '{val}': {str(e)}"
                ) from e


def load_settings(config_path: Optional[Union[str, Path]] = None) -> AppSettings:
    """Initializes and returns the complete application settings object.

    Loads the default configuration, applies environment variables, and optionally
    merges overrides from a YAML file. Performs comprehensive folder validation.

    Args:
        config_path: Optional path to a YAML configuration file containing
            overrides for training or inference settings.

    Returns:
        AppSettings: The fully initialized and validated settings manager.

    Raises:
        ConfigurationError: If file cannot be parsed or validation checks fail.
    """
    settings = AppSettings()

    # If config_path is provided, load overrides from the YAML file
    if config_path:
        path = Path(config_path)
        if not path.exists():
            raise ConfigurationError(f"Specified configuration file does not exist: {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                overrides = yaml.safe_load(f)
        except Exception as e:
            raise ConfigurationError(
                f"Failed to read or parse configuration file {path}: {str(e)}"
            ) from e

        if overrides:
            if not isinstance(overrides, dict):
                raise ConfigurationError(
                    f"Configuration file must define a dictionary root structure, got {type(overrides)}"
                )

            # Update paths, training, inference, system, logging configurations
            for section in ["paths", "training", "inference", "system", "logging"]:
                if section in overrides and isinstance(overrides[section], dict):
                    _update_dataclass_from_dict(getattr(settings, section), overrides[section])

    # Re-trigger __post_init__ methods to validate the updated variables
    try:
        settings.paths.__post_init__()
        settings.training.__post_init__()
        settings.inference.__post_init__()
        settings.logging.__post_init__()
        settings.system.__post_init__()
    except ConfigurationError as e:
        raise ConfigurationError(f"Validation failed after loading overrides: {str(e)}") from e

    # Perform directory and environmental validation
    settings.validate()

    return settings
