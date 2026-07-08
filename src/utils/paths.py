"""Centralized path management utility for the Biomedical Cell Segmentation project.

Provides helper functions for resolving system-independent file paths, validating paths,
and generating timestamped directories for experiments and inference runs. Integrates
with AppSettings to resolve root paths.
"""

from datetime import datetime
import os
from pathlib import Path
from typing import Optional, Union

# Import settings and logger configurations
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_paths(settings: Optional[AppSettings] = None) -> AppSettings:
    """Helper to retrieve the configured app settings wrapper.

    Args:
        settings: Optional pre-loaded AppSettings instance.

    Returns:
        AppSettings: The loaded settings container.
    """
    if settings is None:
        return load_settings()
    return settings


def get_raw_data_dir(settings: Optional[AppSettings] = None) -> Path:
    """Retrieves the absolute path to the raw dataset directory.

    Args:
        settings: Optional pre-loaded AppSettings instance.

    Returns:
        Path: Path to the raw data folder.
    """
    return get_paths(settings).paths.raw_data_dir


def get_processed_data_dir(settings: Optional[AppSettings] = None) -> Path:
    """Retrieves the absolute path to the processed targets directory.

    Args:
        settings: Optional pre-loaded AppSettings instance.

    Returns:
        Path: Path to the processed data folder.
    """
    return get_paths(settings).paths.processed_data_dir


def get_checkpoint_dir(settings: Optional[AppSettings] = None) -> Path:
    """Retrieves the absolute path to the model checkpoints directory.

    Args:
        settings: Optional pre-loaded AppSettings instance.

    Returns:
        Path: Path to the checkpoint folder.
    """
    return get_paths(settings).paths.checkpoint_dir


def get_outputs_dir(settings: Optional[AppSettings] = None) -> Path:
    """Retrieves the absolute path to the outputs directory.

    Args:
        settings: Optional pre-loaded AppSettings instance.

    Returns:
        Path: Path to the outputs folder.
    """
    return get_paths(settings).paths.outputs_dir


def get_predictions_dir(settings: Optional[AppSettings] = None) -> Path:
    """Retrieves the absolute path to the inference predictions directory.

    Args:
        settings: Optional pre-loaded AppSettings instance.

    Returns:
        Path: Path to the predictions folder.
    """
    return get_paths(settings).paths.predictions_dir


def get_evaluation_dir(settings: Optional[AppSettings] = None) -> Path:
    """Retrieves the absolute path to the evaluation metrics directory.

    Args:
        settings: Optional pre-loaded AppSettings instance.

    Returns:
        Path: Path to the evaluation folder.
    """
    return get_paths(settings).paths.evaluation_dir


def get_logs_dir(settings: Optional[AppSettings] = None) -> Path:
    """Retrieves the absolute path to the runtime logs directory.

    Args:
        settings: Optional pre-loaded AppSettings instance.

    Returns:
        Path: Path to the logs folder.
    """
    return get_paths(settings).paths.logs_dir


def generate_run_id() -> str:
    """Generates a unique, timestamped run ID string.

    Returns:
        str: Timestamped identifier, formatted as YYYYMMDD_HHMMSS.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_experiment_folder(
    experiment_name: str = "default_exp",
    settings: Optional[AppSettings] = None
) -> Path:
    """Creates a new unique, timestamped experiment folder under outputs.

    Organizes experimental runs by creating structured folders to store configurations,
    checkpoints, and generated metric evaluations.

    Args:
        experiment_name: A short name/descriptor of the run.
        settings: Optional AppSettings instance.

    Returns:
        Path: The absolute path of the created experiment directory.

    Raises:
        OSError: If folders cannot be created due to write permissions.
    """
    outputs_root = get_outputs_dir(settings)
    run_id = generate_run_id()
    folder_name = f"{run_id}_{experiment_name}"
    exp_dir = outputs_root / "experiments" / folder_name

    try:
        exp_dir.mkdir(parents=True, exist_ok=True)
        # Create subfolders inside the experiment folder for organization
        (exp_dir / "checkpoints").mkdir(exist_ok=True)
        (exp_dir / "predictions").mkdir(exist_ok=True)
        (exp_dir / "metrics").mkdir(exist_ok=True)

        logger.info(f"Initialized experiment directory: {exp_dir}")
        return exp_dir
    except OSError as e:
        logger.error(f"Failed to create experiment directory at {exp_dir}: {str(e)}")
        raise


def validate_file(path: Union[str, Path]) -> Path:
    """Validates that a file path exists and is an actual file.

    Args:
        path: Path string or Path object to validate.

    Returns:
        Path: The validated absolute Path object.

    Raises:
        FileNotFoundError: If the target does not exist.
        IsADirectoryError: If the target exists but is a directory.
    """
    resolved_path = Path(path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"File not found: {resolved_path}")
    if not resolved_path.is_file():
        raise IsADirectoryError(f"Target path is a directory, not a file: {resolved_path}")
    return resolved_path


def validate_directory(
    path: Union[str, Path],
    create_if_missing: bool = False
) -> Path:
    """Validates that a directory exists, with option to create it.

    Args:
        path: Path string or Path object to validate.
        create_if_missing: If True, recursively creates directory if it is missing.

    Returns:
        Path: The validated absolute Path object.

    Raises:
        NotADirectoryError: If target path exists but is a file.
        FileNotFoundError: If target does not exist and create_if_missing is False.
    """
    resolved_path = Path(path).resolve()
    if resolved_path.exists():
        if not resolved_path.is_dir():
            raise NotADirectoryError(f"Target path is a file, not a directory: {resolved_path}")
    else:
        if create_if_missing:
            resolved_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created missing directory: {resolved_path}")
        else:
            raise FileNotFoundError(f"Directory not found: {resolved_path}")
    return resolved_path
