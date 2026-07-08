"""Inference engine implementation for the Biomedical Cell Segmentation project.

Provides class-based predictors to load checkpoint weights, run forward passes
on single or batched images, apply threshold decisions, and measure execution durations.
"""

import time
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any

# Import configurations, model, transforms, logger, and exceptions
from src.config.settings import load_settings, AppSettings
from src.models.unet import UNet
from src.preprocessing.transforms import NormalizeTransform, ToTensorTransform
from src.utils.logger import get_logger
from src.utils.exceptions import InferenceError, ModelCheckpointError

logger = get_logger(__name__)


class CellPredictor:
    """Inference engine to run multi-task cell segmentation predictions."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        settings: Optional[AppSettings] = None,
    ):
        """Initializes the predictor, loading model weights onto active hardware.

        Args:
            checkpoint_path: Optional path to a trained checkpoint file. If None,
                attempts to load the default model from the checkpoints directory.
            settings: Optional AppSettings instance.

        Raises:
            ModelCheckpointError: If checkpoint file is corrupted or unreadable.
        """
        self.settings = settings or load_settings()

        # Set up execution hardware
        device_type = self.settings.system.device
        if device_type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Defaulting to CPU.")
            device_type = "cpu"
        self.device = torch.device(device_type)

        # Initialize network model structure
        self.model = UNet(
            in_channels=self.settings.training.input_channels,
            out_channels=self.settings.training.num_classes,
            bilinear=self.model_bilinear_type(),
        )
        self.model.to(self.device)

        # Preprocessing transforms helpers
        self.normalizer = NormalizeTransform()
        self.to_tensor = ToTensorTransform()

        # Resolve and load checkpoint
        self.checkpoint_path = checkpoint_path
        self._load_checkpoint_weights()

        # Switch model to evaluation state
        self.model.eval()

    def model_bilinear_type(self) -> bool:
        """Determines if the default model configurations use bilinear upsampling."""
        # Standard default configuration is bilinear upsampling (based on init)
        return True

    def _load_checkpoint_weights(self) -> None:
        """Loads serialized model state dict weights from the checkpoint path."""
        path = self.checkpoint_path

        # If no path is provided, try loading the default best model
        if path is None:
            default_path = self.settings.paths.checkpoint_dir / "best_model.ckpt"
            if default_path.exists():
                path = default_path
            else:
                logger.warning(
                    f"No checkpoint provided and default best model not found at {default_path}. "
                    f"Running predictor with randomly initialized weights (testing mode)."
                )
                return

        path = Path(path).resolve()
        if not path.exists():
            raise ModelCheckpointError(f"Checkpoint file does not exist: {path}")

        try:
            logger.info(f"Loading checkpoint weights from: {path} onto {self.device}")
            checkpoint = torch.load(path, map_location=self.device)
            
            # Extract state dict
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            else:
                state_dict = checkpoint

            # Sanitize keys (remove potential Lightning "model." or DDP "module." prefixes)
            sanitized_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith("model."):
                    sanitized_state_dict[k[6:]] = v
                elif k.startswith("module."):
                    sanitized_state_dict[k[7:]] = v
                else:
                    sanitized_state_dict[k] = v

            self.model.load_state_dict(sanitized_state_dict)
            logger.info("Successfully loaded state dict weights.")
        except Exception as e:
            raise ModelCheckpointError(
                f"Failed to parse and load checkpoint weights from {path}: {str(e)}"
            ) from e

    @torch.no_grad()
    def predict_image(self, image: np.ndarray) -> Dict[str, Any]:
        """Runs segmentation and distance map inference on a single image.

        Args:
            image: NumPy array of shape [H, W, 1] or [H, W].

        Returns:
            Dict containing:
                - "semantic_prob": 2D probability map [H, W]
                - "semantic_mask": 2D binary mask [H, W] (0 or 1 values)
                - "boundary_prob": 2D probability map [H, W]
                - "boundary_mask": 2D binary mask [H, W]
                - "distance_map": 2D regressed distance mapping [H, W]
                - "inference_time_ms": Float elapsed duration in ms

        Raises:
            InferenceError: If forward pass execution fails.
        """
        start_time = time.perf_counter()

        try:
            # 1. Image checks & channel expand
            if len(image.shape) == 2:
                image = np.expand_dims(image, axis=-1)

            # 2. Preprocess: Normalize and convert to PyTorch Tensor
            norm_img = self.normalizer(image)
            img_tensor, _ = self.to_tensor(norm_img)  # Outputs shape [C, H, W]
            
            # Add batch dimension: [1, C, H, W]
            img_tensor = img_tensor.unsqueeze(0).to(self.device)

            # 3. Model execution
            logits = self.model(img_tensor)
            probs = torch.sigmoid(logits)  # Map raw outputs to probabilities

            # Move prediction back to CPU NumPy
            preds = probs.squeeze(0).cpu().numpy()  # Outputs shape [C_out, H, W]

        except Exception as e:
            logger.error(f"Inference execution failed: {str(e)}")
            raise InferenceError(f"Prediction step failed: {str(e)}") from e

        # Extract channels and compute binary outputs using threshold settings
        h_threshold = self.settings.inference.semantic_threshold
        b_threshold = self.settings.inference.boundary_threshold

        semantic_prob = preds[0]
        boundary_prob = preds[1]
        distance_map = preds[2]

        semantic_mask = (semantic_prob >= h_threshold).astype(np.uint8)
        boundary_mask = (boundary_prob >= b_threshold).astype(np.uint8)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        logger.debug(f"Single image inference completed in {elapsed_ms:.2f} ms.")

        return {
            "semantic_prob": semantic_prob,
            "semantic_mask": semantic_mask,
            "boundary_prob": boundary_prob,
            "boundary_mask": boundary_mask,
            "distance_map": distance_map,
            "inference_time_ms": elapsed_ms,
        }

    @torch.no_grad()
    def predict_batch(self, images: List[np.ndarray]) -> List[Dict[str, Any]]:
        """Runs batched segmentation inference on a list of images.

        Args:
            images: List of NumPy arrays of shape [H, W, 1] or [H, W].

        Returns:
            List[Dict]: List of prediction output dictionaries (one per image).

        Raises:
            InferenceError: If batch processing or forward pass fails.
        """
        if not images:
            return []

        start_time = time.perf_counter()
        batch_tensors: List[torch.Tensor] = []

        try:
            # 1. Preprocess each image and stack them
            for idx, img in enumerate(images):
                if len(img.shape) == 2:
                    img = np.expand_dims(img, axis=-1)
                
                norm_img = self.normalizer(img)
                img_tensor, _ = self.to_tensor(norm_img)
                batch_tensors.append(img_tensor)

            # Stack into shape [B, C, H, W]
            input_batch = torch.stack(batch_tensors, dim=0).to(self.device)

            # 2. Batch forward pass
            logits = self.model(input_batch)
            probs = torch.sigmoid(logits)

            # Extract batch to CPU NumPy array
            batch_preds = probs.cpu().numpy()  # Outputs shape [B, C_out, H, W]

        except Exception as e:
            logger.error(f"Batched inference execution failed: {str(e)}")
            raise InferenceError(f"Batched prediction step failed: {str(e)}") from e

        h_threshold = self.settings.inference.semantic_threshold
        b_threshold = self.settings.inference.boundary_threshold
        elapsed_total_ms = (time.perf_counter() - start_time) * 1000.0
        per_image_ms = elapsed_total_ms / len(images)

        # 3. Unpack batch predictions
        resultsList: List[Dict[str, Any]] = []
        for idx in range(len(images)):
            preds = batch_preds[idx]
            
            semantic_prob = preds[0]
            boundary_prob = preds[1]
            distance_map = preds[2]

            semantic_mask = (semantic_prob >= h_threshold).astype(np.uint8)
            boundary_mask = (boundary_prob >= b_threshold).astype(np.uint8)

            resultsList.append(
                {
                    "semantic_prob": semantic_prob,
                    "semantic_mask": semantic_mask,
                    "boundary_prob": boundary_prob,
                    "boundary_mask": boundary_mask,
                    "distance_map": distance_map,
                    "inference_time_ms": per_image_ms,
                }
            )

        logger.info(
            f"Batched inference completed. Processed {len(images)} images in {elapsed_total_ms:.2f} ms "
            f"({per_image_ms:.2f} ms per image)."
        )
        return resultsList
