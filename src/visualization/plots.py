"""Visualization, plotting, and data exporting utilities for biomedical cell segmentation.

Generates high-resolution publication-quality figures (PNG/PDF) for training history,
distributions, comparison panels, overlays, and counts, and exports CSV results.
"""

import os
import matplotlib
# Configure matplotlib to use the non-interactive Agg backend for headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Union, Optional, Any

# Import logger and exceptions
from src.utils.logger import get_logger
from src.utils.exceptions import VisualizationError

logger = get_logger(__name__)


def _save_dual_format(fig: plt.Figure, base_path: Union[str, Path], dpi: int = 300) -> None:
    """Helper to save a matplotlib figure in both PNG and PDF formats.

    Args:
        fig: The Matplotlib Figure instance.
        base_path: Destination path (with or without extension).
        dpi: Dots-per-inch resolution for the PNG export.
    """
    path = Path(base_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Strip existing extensions to construct clean base
    if path.suffix.lower() in [".png", ".pdf"]:
        base_str = str(path.with_suffix(""))
    else:
        base_str = str(path)

    png_path = Path(base_str + ".png")
    pdf_path = Path(base_str + ".pdf")

    try:
        # Save high-resolution PNG for presentations/web
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
        # Save vector PDF for publications
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        logger.info(f"Saved figure to: {png_path} and {pdf_path}")
    except Exception as e:
        logger.error(f"Failed to save figure at {base_str}: {str(e)}")
        raise VisualizationError(f"File writing failed: {str(e)}") from e


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Union[str, Path],
) -> None:
    """Plots training/validation loss curves and Dice/IoU metrics over training epochs.

    Saves high-resolution plots as both PNG and PDF.

    Args:
        history: Dict containing keys: "train_loss", "val_loss", "val_dice", "val_iou".
        save_path: Base path to save the historical figures.

    Raises:
        VisualizationError: If data is invalid or plotting fails.
    """
    logger.info(f"Generating training history curves at: {save_path}")
    
    if not history:
        raise VisualizationError("Cannot plot empty training history.")

    try:
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 1. Training and Validation Loss Curves
        axes[0].plot(epochs, history["train_loss"], label="Training Loss", color="royalblue", linewidth=2.5)
        if "val_loss" in history:
            axes[0].plot(epochs, history["val_loss"], label="Validation Loss", color="tomato", linewidth=2.5, linestyle="--")
        axes[0].set_title("U-Net Multi-Task Loss History", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("Epoch", fontsize=12)
        axes[0].set_ylabel("Loss Value", fontsize=12)
        axes[0].grid(True, linestyle=":", alpha=0.6)
        axes[0].legend(fontsize=11)

        # 2. Dice (F1) and IoU (Jaccard) Accuracy Curves
        has_metrics = False
        if "val_dice" in history:
            axes[1].plot(epochs, history["val_dice"], label="Validation Dice (F1)", color="mediumseagreen", linewidth=2.5)
            has_metrics = True
        if "val_iou" in history:
            axes[1].plot(epochs, history["val_iou"], label="Validation IoU (Jaccard)", color="darkorchid", linewidth=2.5, linestyle="-.")
            has_metrics = True
            
        if not has_metrics and "learning_rates" in history:
            # Fallback to learning rates if validation metrics are absent
            axes[1].plot(epochs, history["learning_rates"], label="Learning Rate", color="darkorange", linewidth=2.5)
            axes[1].set_yscale("log")
            axes[1].set_title("Learning Rate Decay Schedule", fontsize=14, fontweight="bold")
            axes[1].set_ylabel("LR Value (log scale)", fontsize=12)
        else:
            axes[1].set_title("Validation Accuracy Performance", fontsize=14, fontweight="bold")
            axes[1].set_ylabel("Metric Score", fontsize=12)
            axes[1].set_ylim(0.0, 1.05)

        axes[1].set_xlabel("Epoch", fontsize=12)
        axes[1].grid(True, linestyle=":", alpha=0.6)
        axes[1].legend(fontsize=11)

        plt.tight_layout()
        _save_dual_format(fig, save_path)
        plt.close(fig)

    except Exception as e:
        raise VisualizationError(f"Failed to plot training history: {str(e)}") from e


def plot_morphology_distributions(
    df: pd.DataFrame,
    save_path: Union[str, Path],
) -> None:
    """Generates distribution histograms for cell area and circularity.

    Args:
        df: pandas DataFrame containing 'area' and 'circularity' columns.
        save_path: Base path to save the generated histograms.

    Raises:
        VisualizationError: If required data columns are missing.
    """
    logger.info(f"Generating cell morphology distributions at: {save_path}")

    if df.empty:
        logger.warning("Morphology DataFrame is empty. Skipping distribution plots.")
        return

    for col in ["area", "circularity"]:
        if col not in df.columns:
            raise VisualizationError(f"Missing required morphology column for plotting: {col}")

    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 1. Area Histogram
        axes[0].hist(df["area"], bins=30, color="teal", edgecolor="black", alpha=0.7)
        axes[0].set_title("Cell Area Distribution Profile", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Area (pixels)", fontsize=11)
        axes[0].set_ylabel("Frequency Count", fontsize=11)
        axes[0].grid(True, linestyle=":", alpha=0.5)

        # 2. Circularity Histogram
        axes[1].hist(df["circularity"], bins=30, color="crimson", edgecolor="black", alpha=0.7)
        axes[1].set_title("Cell Circularity Distribution Profile", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Circularity (1.0 = perfect circle)", fontsize=11)
        axes[1].set_ylabel("Frequency Count", fontsize=11)
        axes[1].grid(True, linestyle=":", alpha=0.5)

        plt.tight_layout()
        _save_dual_format(fig, save_path)
        plt.close(fig)

    except Exception as e:
        raise VisualizationError(f"Failed to plot morphology distributions: {str(e)}") from e


def plot_cell_count_summary(
    gt_count: int,
    pred_count: int,
    save_path: Union[str, Path],
) -> None:
    """Generates a comparison bar chart between ground truth and predicted cell counts.

    Args:
        gt_count: Total ground-truth cell instances.
        pred_count: Total predicted cell instances.
        save_path: Destination path for saving the bar chart.
    """
    logger.info(f"Generating cell count summary chart at: {save_path}")

    try:
        fig, ax = plt.subplots(figsize=(6, 5))
        categories = ["Ground Truth", "Predicted Target"]
        counts = [gt_count, pred_count]

        # Draw bars
        bars = ax.bar(categories, counts, color=["darkcyan", "tomato"], edgecolor="black", width=0.6)
        ax.set_title("Cell Instance Counting Comparison", fontsize=13, fontweight="bold")
        ax.set_ylabel("Total Cell Count", fontsize=11)
        ax.set_ylim(0, max(counts) * 1.25)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

        # Print value tags on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

        plt.tight_layout()
        _save_dual_format(fig, save_path)
        plt.close(fig)

    except Exception as e:
        raise VisualizationError(f"Failed to plot cell count summary: {str(e)}") from e


def plot_segmentation_comparison(
    image: np.ndarray,
    target_mask: np.ndarray,
    pred_mask: np.ndarray,
    save_path: Union[str, Path],
) -> None:
    """Plots a 1x4 comparison panel: original, ground truth, prediction, and binary overlay.

    Args:
        image: Original grayscale/RGB image [H, W, C] or [H, W].
        target_mask: Ground truth mask [H, W].
        pred_mask: Predicted binary mask [H, W].
        save_path: Base path to save the comparison plot.
    """
    logger.info(f"Generating segmentation comparison panel at: {save_path}")

    # Remove extra singleton channels
    if len(image.shape) == 3 and image.shape[-1] == 1:
        image = image.squeeze(-1)
    if len(target_mask.shape) == 3 and target_mask.shape[-1] == 1:
        target_mask = target_mask.squeeze(-1)
    if len(pred_mask.shape) == 3 and pred_mask.shape[-1] == 1:
        pred_mask = pred_mask.squeeze(-1)

    try:
        # Generate color overlay: Green for ground truth overlay, Red for prediction
        overlay = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
        overlay[target_mask > 0] = [0, 255, 0]  # Green GT
        overlay[pred_mask > 0] = [255, 0, 0]    # Red Pred

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # 1. Original Image
        axes[0].imshow(image, cmap="gray" if len(image.shape) == 2 else None)
        axes[0].set_title("Original microscopy image", fontsize=12, fontweight="bold")
        axes[0].axis("off")

        # 2. Ground Truth Mask
        axes[1].imshow(target_mask, cmap="gray")
        axes[1].set_title("Ground Truth Mask", fontsize=12, fontweight="bold")
        axes[1].axis("off")

        # 3. Predicted Mask
        axes[2].imshow(pred_mask, cmap="gray")
        axes[2].set_title("Predicted Mask", fontsize=12, fontweight="bold")
        axes[2].axis("off")

        # 4. Overlap Overlay (Yellow shows overlap of Green & Red)
        axes[3].imshow(overlay)
        axes[3].set_title("GT (Green) vs. Pred (Red) Overlay", fontsize=12, fontweight="bold")
        axes[3].axis("off")

        plt.tight_layout()
        _save_dual_format(fig, save_path)
        plt.close(fig)

    except Exception as e:
        raise VisualizationError(f"Failed to plot segmentation comparison: {str(e)}") from e


def plot_instances_and_boundaries(
    image: np.ndarray,
    instance_mask: np.ndarray,
    save_path: Union[str, Path],
) -> None:
    """Generates instance segmentation visualization with colorized labels and boundary lines.

    Args:
        image: Original microscopy image.
        instance_mask: Labeled instance mask [H, W].
        save_path: Base path to save the overlay image.
    """
    logger.info(f"Generating instance and boundary overlay at: {save_path}")

    if len(image.shape) == 3 and image.shape[-1] == 1:
        image = image.squeeze(-1)
    
    if image.dtype != np.uint8:
        image = (image * 255.0).astype(np.uint8) if image.max() <= 1.01 else image.astype(np.uint8)

    if len(image.shape) == 2:
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        overlay = image.copy()

    try:
        unique_labels = np.unique(instance_mask)
        unique_labels = unique_labels[unique_labels > 0]
        color_mask = np.zeros_like(overlay)

        np.random.seed(42)
        for label in unique_labels:
            color = np.random.randint(0, 255, size=3).tolist()
            color_mask[instance_mask == label] = color

            # Extract contour boundaries
            cell_binary = (instance_mask == label).astype(np.uint8)
            contours, _ = cv2.findContours(cell_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Draw contours as bright borders
            cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)

        # Alpha blend the random instances colors with the boundary borders image
        alpha = 0.45
        blended = cv2.addWeighted(color_mask, alpha, overlay, 1 - alpha, 0)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(blended)
        ax.set_title("Segmented Instances & Boundary Outlines", fontsize=14, fontweight="bold")
        ax.axis("off")

        _save_dual_format(fig, save_path)
        plt.close(fig)

    except Exception as e:
        raise VisualizationError(f"Failed to plot instances and boundaries: {str(e)}") from e


def plot_morphology_overlays(
    image: np.ndarray,
    df: pd.DataFrame,
    save_path: Union[str, Path],
) -> None:
    """Plots cell centroids and text annotations directly over raw microscopy images.

    Args:
        image: Original microscopy image.
        df: pandas DataFrame containing cell centroids and metrics data.
        save_path: Base path to save the overlay image.
    """
    logger.info(f"Generating cell morphology overlays at: {save_path}")

    if len(image.shape) == 3 and image.shape[-1] == 1:
        image = image.squeeze(-1)

    try:
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(image, cmap="gray" if len(image.shape) == 2 else None)

        for _, row in df.iterrows():
            cy, cx = row["centroid_y"], row["centroid_x"]
            cell_id = int(row["cell_id"])
            circ = row["circularity"]

            # Plot red dot at cell center
            ax.plot(cx, cy, "ro", markersize=3)
            
            # Print label slightly offset
            ax.text(
                cx + 2,
                cy - 2,
                f"ID:{cell_id}\nCirc:{circ:.2f}",
                color="yellow",
                fontsize=7,
                fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"),
            )

        ax.set_title("Quantified Cell Centroids & Circularity", fontsize=14, fontweight="bold")
        ax.axis("off")

        _save_dual_format(fig, save_path)
        plt.close(fig)

    except Exception as e:
        raise VisualizationError(f"Failed to plot morphology overlays: {str(e)}") from e


def save_csv_summary(
    df: pd.DataFrame,
    summary_dict: Dict[str, Any],
    output_dir: Union[str, Path],
) -> None:
    """Exports morphology measurements and dataset-level statistics to CSV files.

    Saves morphology data as 'morphology_features.csv' and summary statistics
    as 'morphology_summary.csv' under the output directory.

    Args:
        df: pandas DataFrame containing one row per cell instance.
        summary_dict: Dict of dataset-level statistics.
        output_dir: Directory path where CSV files will be written.

    Raises:
        VisualizationError: If file writing fails.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    features_path = out_dir / "morphology_features.csv"
    summary_path = out_dir / "morphology_summary.csv"

    try:
        # Save individual cell features
        df.to_csv(features_path, index=False)
        logger.info(f"Saved morphology features to: {features_path}")

        # Save summary dictionary as a small metadata CSV table
        summary_df = pd.DataFrame([summary_dict])
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"Saved morphology summary to: {summary_path}")

    except Exception as e:
        logger.error(f"Failed to write morphology CSV summaries: {str(e)}")
        raise VisualizationError(f"CSV summary save failed: {str(e)}") from e


def save_training_history_csv(
    history: Dict[str, List[float]],
    output_dir: Union[str, Path],
) -> None:
    """Exports training logs history dictionary to a CSV file.

    Saves training history logs as 'training_history.csv' under the output directory.

    Args:
        history: Dict containing metrics lists.
        output_dir: Target directory path.

    Raises:
        VisualizationError: If file writing fails.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_csv_path = out_dir / "training_history.csv"

    try:
        history_df = pd.DataFrame(history)
        history_df.to_csv(history_csv_path, index_label="epoch")
        logger.info(f"Saved training history CSV to: {history_csv_path}")
    except Exception as e:
        logger.error(f"Failed to save training history CSV: {str(e)}")
        raise VisualizationError(f"CSV history save failed: {str(e)}") from e
