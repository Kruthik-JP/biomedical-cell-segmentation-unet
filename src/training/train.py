"""End-to-end training pipeline for the Biomedical Cell Segmentation project.

Loads processed datasets, partitions them into train/val/test splits, instantiates
the multi-task U-Net, configures losses/optimization/scheduling, runs the trainer,
plots evaluation curves, and serializes metrics.
"""

import json
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# Import matplotlib to generate individual figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import project modules
from src.config.settings import load_settings, AppSettings
from src.data.dataset import CellSegmentationDataset
from src.data.dataloader import create_dataloaders_from_split
from src.preprocessing.augmentations import (
    get_training_augmentations,
    get_validation_augmentations,
)
from src.models.unet import UNet
from src.models.losses import MultiTaskLoss
from src.training.trainer import Trainer
from src.evaluation.metrics import evaluate_predictions
from src.visualization.plots import plot_training_history
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CustomTrainer(Trainer):
    """Custom Trainer subclass to dynamically log validation Dice and IoU metrics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Initialize validation metric trackers in the history dict
        self.history["val_dice"] = []
        self.history["val_iou"] = []

    def _val_epoch(self, epoch: int) -> float:
        """Runs validation and evaluates Dice/IoU metrics on the val split."""
        # 1. Compute loss using the base validation method
        val_loss = super()._val_epoch(epoch)

        # 2. Compute Dice and IoU
        self.model.eval()
        total_dice = 0.0
        total_iou = 0.0
        count = 0

        with torch.no_grad():
            for batch in self.val_loader:
                images = batch["image"].to(self.device, non_blocking=True)
                targets = batch["mask"].to(self.device, non_blocking=True)

                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    outputs = self.model(images)

                metrics = evaluate_predictions(outputs, targets, self.settings)
                total_dice += metrics["mean_dice"]
                total_iou += metrics["mean_iou"]
                count += 1

        avg_dice = total_dice / count if count > 0 else 0.0
        avg_iou = total_iou / count if count > 0 else 0.0

        # Append to custom history lists
        self.history["val_dice"].append(avg_dice)
        self.history["val_iou"].append(avg_iou)

        # Print formatted values in console
        print(f"Dice: {avg_dice:.4f} | IoU: {avg_iou:.4f}")
        logger.info(f"Epoch {epoch} Metrics: Dice={avg_dice:.4f}, IoU={avg_iou:.4f}")

        return val_loss


def set_random_seed(seed: int) -> None:
    """Sets random seeds for reproducibility across CPU and CUDA operations.

    Args:
        seed: The integer seed value.
    """
    random.seed(seed)
    np_seed = seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to: {seed}")


def create_dataloaders(
    settings: AppSettings,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Instantiates the processed dataset and returns train, val, and test loaders.

    Args:
        settings: The loaded AppSettings instance.

    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: The data loaders.
    """
    logger.info("Loading processed dataset...")
    # Load dataset with training augmentations
    train_transform = get_training_augmentations(settings)
    
    # We load the base dataset first
    dataset = CellSegmentationDataset(
        settings=settings, transform=train_transform, validate_integrity=True
    )
    # Slice the dataset pairs to 10 for rapid CPU-based pipeline validation
    dataset.pairs = dataset.pairs[:10]
    print(f"Dataset Size: {len(dataset)}")

    # Split using seeded helper
    print("Creating DataLoaders...")
    train_loader, val_loader, test_loader = create_dataloaders_from_split(
        dataset=dataset, settings=settings
    )
    
    # Apply validation augmentations to validation and test datasets by modifying the subsets
    val_transform = get_validation_augmentations(settings)
    val_loader.dataset.dataset.transform = val_transform
    test_loader.dataset.dataset.transform = val_transform

    print(f"Train: {len(train_loader.dataset)}")
    print(f"Validation: {len(val_loader.dataset)}")
    print(f"Test: {len(test_loader.dataset)}")

    return train_loader, val_loader, test_loader


def create_model(settings: AppSettings) -> nn.Module:
    """Creates the U-Net model.

    Args:
        settings: The loaded AppSettings instance.

    Returns:
        nn.Module: Instantiated U-Net model.
    """
    print("Initializing U-Net...")
    model = UNet(
        in_channels=settings.training.input_channels,
        out_channels=settings.training.num_classes,
        bilinear=True,
    )
    return model


def create_loss(settings: AppSettings) -> nn.Module:
    """Creates the multi-task loss module.

    Args:
        settings: The loaded AppSettings.

    Returns:
        nn.Module: Instantiated loss module.
    """
    return MultiTaskLoss(loss_weights=settings.training.loss_weights)


def create_optimizer(model: nn.Module, settings: AppSettings) -> torch.optim.Optimizer:
    """Creates the AdamW optimizer.

    Args:
        model: U-Net model containing parameters.
        settings: The loaded AppSettings.

    Returns:
        torch.optim.Optimizer: Configured optimizer.
    """
    return torch.optim.AdamW(
        model.parameters(),
        lr=settings.training.learning_rate,
        weight_decay=settings.training.weight_decay,
    )


def create_scheduler(optimizer: torch.optim.Optimizer) -> Any:
    """Creates the ReduceLROnPlateau learning-rate scheduler.

    Args:
        optimizer: Configured optimizer.

    Returns:
        ReduceLROnPlateau: LR scheduler instance.
    """
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    settings: AppSettings,
) -> Dict[str, List[float]]:
    """Runs the training and validation loops using CustomTrainer.

    Args:
        model: The U-Net model.
        train_loader: Train loader.
        val_loader: Validation loader.
        criterion: Multi-task loss criterion.
        optimizer: AdamW optimizer.
        scheduler: ReduceLROnPlateau scheduler.
        settings: AppSettings.

    Returns:
        Dict[str, List[float]]: Logged metrics history.
    """
    # Detect GPU availability
    device_name = "CUDA" if torch.cuda.is_available() and settings.system.device == "cuda" else "CPU"
    print(f"Using Device: {device_name}")

    trainer = CustomTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        settings=settings,
    )

    print("Starting Training...")
    return trainer.train()


def save_test_metrics(
    model: nn.Module,
    test_loader: DataLoader,
    settings: AppSettings,
) -> None:
    """Evaluates the best model on test loaders and exports final metrics.

    Args:
        model: The trained U-Net model loaded with best weights.
        test_loader: Test set loader.
        settings: AppSettings.
    """
    logger.info("Evaluating best model on test set splits...")
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() and settings.system.device == "cuda" else "cpu")
    model.to(device)

    total_metrics: Dict[str, float] = {}
    count = 0

    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            targets = batch["mask"].to(device)

            outputs = model(images)
            metrics = evaluate_predictions(outputs, targets, settings)

            for k, v in metrics.items():
                total_metrics[k] = total_metrics.get(k, 0.0) + v
            count += 1

    # Compute averages
    avg_metrics = {k: v / count for k, v in total_metrics.items()} if count > 0 else {}

    metrics_dir = settings.paths.outputs_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_json_path = metrics_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(avg_metrics, f, indent=4)

    logger.info(f"Test evaluation metrics saved to: {metrics_json_path}")


def generate_individual_plots(
    history: Dict[str, List[float]],
    figures_dir: Path,
) -> None:
    """Generates and saves the individual metric plots requested by the user.

    Args:
        history: Metric history dictionary.
        figures_dir: Output folder directory.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training Loss Curve
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Training Loss", color="royalblue", linewidth=2)
    plt.title("U-Net Training Loss Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.savefig(figures_dir / "training_loss.png", dpi=300)
    plt.close()

    # 2. Validation Loss Curve
    plt.figure()
    plt.plot(epochs, history["val_loss"], label="Validation Loss", color="tomato", linewidth=2)
    plt.title("U-Net Validation Loss Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.savefig(figures_dir / "validation_loss.png", dpi=300)
    plt.close()

    # 3. Dice Curve
    if "val_dice" in history:
        plt.figure()
        plt.plot(epochs, history["val_dice"], label="Validation Dice", color="mediumseagreen", linewidth=2)
        plt.title("Validation Dice (F1) Metric Curve", fontsize=12, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.ylim(0, 1.05)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.savefig(figures_dir / "dice_curve.png", dpi=300)
        plt.close()

    # 4. IoU Curve
    if "val_iou" in history:
        plt.figure()
        plt.plot(epochs, history["val_iou"], label="Validation IoU", color="darkorchid", linewidth=2)
        plt.title("Validation IoU (Jaccard) Metric Curve", fontsize=12, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.ylim(0, 1.05)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.savefig(figures_dir / "iou_curve.png", dpi=300)
        plt.close()


def main() -> None:
    """Executable pipeline runner."""
    print("Loading settings...")
    settings = load_settings()

    # Override checkpoint directory to output checkpoints folder as requested
    settings.paths.checkpoint_dir = settings.paths.outputs_dir / "checkpoints"
    settings.paths.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Limit max_epochs to 2 for quick validation and test runs
    settings.training.max_epochs = 2
    # Set num_workers to 0 to bypass slow Windows process spawning overhead
    settings.training.num_workers = 0

    # 1. Reproducibility
    set_random_seed(settings.system.random_seed)

    # 2. Data Loaders
    train_loader, val_loader, test_loader = create_dataloaders(settings)

    # 3. Model
    model = create_model(settings)

    # 4. Loss, Optimizer, and Scheduler
    criterion = create_loss(settings)
    optimizer = create_optimizer(model, settings)
    scheduler = create_scheduler(optimizer)

    # 5. Execute Training Loop
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        settings=settings,
    )
    print("Training Complete.")

    # 6. Save Last Model Checkpoint Copy
    last_ckpt_path = settings.paths.checkpoint_dir / "last_model.ckpt"
    torch.save(
        {
            "epoch": len(history["train_loss"]),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
        },
        last_ckpt_path,
    )
    logger.info(f"Saved last model checkpoint copy to: {last_ckpt_path}")

    # 7. Load Best Checkpoint to run Test Evaluation
    best_ckpt_path = settings.paths.checkpoint_dir / "best_model.ckpt"
    if best_ckpt_path.exists():
        try:
            best_ckpt = torch.load(best_ckpt_path, map_location="cpu")
            model.load_state_dict(best_ckpt["model_state_dict"])
            logger.info("Loaded best model state dict for testing evaluation.")
        except Exception as e:
            logger.error(f"Failed to load best checkpoint for testing evaluation: {str(e)}")

    # 8. Evaluate on test set and write final metrics.json
    save_test_metrics(model, test_loader, settings)

    # 9. Save history logs as outputs/metrics/history.json
    metrics_dir = settings.paths.outputs_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    history_json_path = metrics_dir / "history.json"
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
    logger.info(f"Saved full training history log to: {history_json_path}")

    # 10. Generate Figures
    figures_dir = settings.paths.outputs_dir / "figures"
    generate_individual_plots(history, figures_dir)
    
    # Save combined report history plot (saves both PNG and PDF)
    plot_training_history(history, figures_dir / "training_history_report")


if __name__ == "__main__":
    main()
