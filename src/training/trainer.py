"""PyTorch training engine for the Biomedical Cell Segmentation project.

Implements a robust training loop with mixed precision (AMP), learning rate scheduling,
early stopping, checkpoint saving, metric tracking, and diagnostic logging hooks.
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from typing import Dict, List, Any, Optional

# Import configurations, logger, and exceptions
from src.config.settings import load_settings, AppSettings
from src.utils.logger import get_logger
from src.utils.exceptions import TrainingError

logger = get_logger(__name__)


class Trainer:
    """Production-grade PyTorch model training controller.

    Orchestrates training and validation epochs, tracks metrics, applies mixed
    precision scaling, handles early stopping constraints, and saves checkpoints.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        settings: Optional[AppSettings] = None,
    ):
        """Initializes the training engine.

        Args:
            model: PyTorch neural network module (e.g., U-Net).
            train_loader: DataLoader for the training set.
            val_loader: DataLoader for the validation set.
            criterion: Loss function module.
            optimizer: PyTorch optimization module.
            scheduler: Optional learning rate scheduler.
            settings: Optional AppSettings instance.
        """
        self.settings = settings or load_settings()
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler

        # Configure hardware execution targets
        device_type = self.settings.system.device
        if device_type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA device was requested but is unavailable. Falling back to CPU.")
            device_type = "cpu"
        self.device = torch.device(device_type)
        self.model.to(self.device)

        # Mixed Precision (AMP) configurations
        # Enable AMP only if CUDA is active
        self.use_amp = (self.device.type == "cuda")
        self.scaler = GradScaler(enabled=self.use_amp)

        # Early stopping configurations
        self.patience = self.settings.training.patience
        self.max_epochs = self.settings.training.max_epochs
        self.checkpoint_dir = self.settings.paths.checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Diagnostic states
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "learning_rates": [],
        }

        logger.info(
            f"Trainer initialized on device '{self.device}'. "
            f"AMP enabled: {self.use_amp}, Patience: {self.patience}, Max Epochs: {self.max_epochs}"
        )

    def train(self) -> Dict[str, List[float]]:
        """Executes the complete multi-epoch training loop.

        Runs training and validation cycles, updates learning rates, evaluates early
        stopping constraints, and returns historical logging metrics.

        Returns:
            Dict[str, List[float]]: Log history containing loss tracks.

        Raises:
            TrainingError: If training fails due to hardware crash or gradient issues.
        """
        logger.info("Starting model training pipeline...")

        for epoch in range(1, self.max_epochs + 1):
            logger.info(f"--- Epoch {epoch}/{self.max_epochs} ---")

            # 1. Training and validation epochs
            try:
                train_loss = self._train_epoch(epoch)
                val_loss = self._val_epoch(epoch)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.critical("CUDA out of memory error triggered during training.")
                    # Clear cache to allow system recovery
                    torch.cuda.empty_cache()
                raise TrainingError(f"Training failed during epoch {epoch}: {str(e)}") from e
            except Exception as e:
                raise TrainingError(f"Unexpected error during epoch {epoch}: {str(e)}") from e

            # Record metrics history
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["learning_rates"].append(current_lr)

            logger.info(
                f"Epoch {epoch} finished. "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr:.6f}"
            )

            # 2. Learning rate scheduler step
            if self.scheduler is not None:
                # Handle ReduceLROnPlateau schedulers which require validation metric
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # 3. MLflow and TensorBoard logging hooks placeholders
            self._log_metrics_to_tracking_tools(epoch, train_loss, val_loss, current_lr)

            # 4. Checkpoint saving and early stopping validation
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self._save_checkpoint(epoch, is_best=True)
            else:
                self.epochs_without_improvement += 1
                logger.info(
                    f"Validation loss did not improve. "
                    f"Count: {self.epochs_without_improvement}/{self.patience}"
                )

            # Save regular epoch checkpoint periodically
            if epoch % 5 == 0:
                self._save_checkpoint(epoch, is_best=False)

            # Early stopping check
            if self.epochs_without_improvement >= self.patience:
                logger.info(f"Early stopping triggered at epoch {epoch} due to no validation improvement.")
                break

        # Save final training history mapping
        history_path = self.settings.paths.outputs_dir / "training_history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=4)

        logger.info(f"Training completed successfully. History saved to {history_path}")
        return self.history

    def _train_epoch(self, epoch: int) -> float:
        """Executes a single training epoch over all dataloader batches."""
        self.model.train()
        running_loss = 0.0

        # Progress bar setup
        progress_bar = tqdm(
            self.train_loader, desc=f"Train Epoch {epoch}", leave=False, unit="batch"
        )

        for batch_idx, batch in enumerate(progress_bar):
            # Move inputs to target device
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["mask"].to(self.device, non_blocking=True)

            # Forward pass wrapped in Mixed Precision context
            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)

            # Zero gradients, backpropagation, and step
            self.optimizer.zero_grad(set_to_none=True)
            
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        return running_loss / len(self.train_loader)

    def _val_epoch(self, epoch: int) -> float:
        """Executes a single validation epoch over all validation dataloader batches."""
        self.model.eval()
        running_loss = 0.0

        progress_bar = tqdm(
            self.val_loader, desc=f"Val Epoch {epoch}", leave=False, unit="batch"
        )

        with torch.no_grad():
            for batch in progress_bar:
                images = batch["image"].to(self.device, non_blocking=True)
                targets = batch["mask"].to(self.device, non_blocking=True)

                with autocast(enabled=self.use_amp):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)

                running_loss += loss.item()
                progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        return running_loss / len(self.val_loader)

    def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
        """Serializes and saves a model training checkpoint to disk.

        Args:
            epoch: Current execution epoch index.
            is_best: If True, saves as the best weight checkpoint.
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history,
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        if is_best:
            path = self.checkpoint_dir / "best_model.ckpt"
        else:
            path = self.checkpoint_dir / f"model_epoch_{epoch}.ckpt"

        try:
            torch.save(checkpoint, path)
            logger.info(f"Saved checkpoint to: {path}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint at {path}: {str(e)}")

    def _log_metrics_to_tracking_tools(
        self, epoch: int, train_loss: float, val_loss: float, lr: float
    ) -> None:
        """Placeholder hooks for logging progress to MLflow and TensorBoard.

        Allows logging parameters dynamically during runs without coupling tracking
        libraries directly into trainer execution.
        """
        # TensorBoard / MLflow logic can hook here in the future
        # e.g., if self.tb_writer is not None:
        #           self.tb_writer.add_scalar("Loss/Train", train_loss, epoch)
        # e.g., if mlflow.active_run() is not None:
        #           mlflow.log_metric("train_loss", train_loss, step=epoch)
        pass
