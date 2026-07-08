"""Centralized logging utility for the Biomedical Cell Segmentation project.

Provides a unified interface for configuring console and file-based rotating loggers.
Integrates with AppSettings to read directory paths and levels, ensuring thread-safe
logger initialization for all modules in the project.
"""

import logging
import logging.handlers
from pathlib import Path
from threading import Lock
from typing import Optional

# Import the configuration loader
from src.config.settings import load_settings, AppSettings

# Thread-safety lock for configuring logging handlers
_logging_lock = Lock()
_is_configured = False


def setup_logging(settings: Optional[AppSettings] = None) -> None:
    """Configures the root logging handler with console and rotating file channels.

    Ensures that logging handlers are registered only once in a thread-safe manner.

    Args:
        settings: Optional AppSettings instance. If not provided, loads the
            default settings automatically.

    Raises:
        OSError: If log files cannot be created due to system/permission issues.
    """
    global _is_configured

    with _logging_lock:
        if _is_configured:
            return

        if settings is None:
            try:
                settings = load_settings()
            except Exception as e:
                # If settings fail to load (e.g. project root issues), fall back
                # to a minimal bootstrap settings instance to avoid failing logging
                settings = AppSettings()

        # Get root logger
        root_logger = logging.getLogger()
        
        # Clear existing handlers to prevent duplicate logs in some environments
        if root_logger.hasHandlers():
            root_logger.handlers.clear()

        # Set root log level
        log_level_name = settings.logging.level
        log_level = getattr(logging, log_level_name, logging.INFO)
        root_logger.setLevel(log_level)

        # Create formatter
        formatter = logging.Formatter(settings.logging.log_format)

        # 1. Console Handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        # 2. Rotating File Handler (optional, based on settings)
        if settings.logging.log_to_file:
            logs_dir = settings.paths.logs_dir
            logs_dir.mkdir(parents=True, exist_ok=True)
            log_file_path = logs_dir / "app.log"

            # Rotate logs when they reach 10 MB, keep 5 backups
            file_handler = logging.handlers.RotatingFileHandler(
                filename=log_file_path,
                maxBytes=10 * 1024 * 1024,  # 10 MB
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setLevel(log_level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)

        _is_configured = True


def get_logger(name: str) -> logging.Logger:
    """Retrieves a named logger, configuring logging automatically if not already done.

    This should be used by modules as:
        logger = get_logger(__name__)

    Args:
        name: Name of the module requesting the logger (typically __name__).

    Returns:
        logging.Logger: The configured Logger instance.
    """
    if not _is_configured:
        setup_logging()
    return logging.getLogger(name)
