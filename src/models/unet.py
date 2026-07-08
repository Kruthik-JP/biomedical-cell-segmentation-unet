"""Multi-task U-Net architecture implementation for biomedical cell segmentation.

Integrates reusable convolution blocks, downsamplers, and upsamplers to construct
the contracting and expanding paths. Supports Xavier/He weight initialization,
forward-pass shape validation, and parameter analysis.
"""

import torch
import torch.nn as nn
from typing import Any, Dict, Optional

# Import blocks, logger, and exceptions
from src.models.blocks import DoubleConv, Down, Up, OutConv
from src.utils.logger import get_logger
from src.utils.exceptions import ModelInitializationError, ImageDimensionError

logger = get_logger(__name__)


class UNet(nn.Module):
    """Production-quality Multi-task U-Net architecture.

    Features a deep contracting encoder path, a bottleneck layer, and an expanding
    decoder path with skip-connections. Can compile to standard or multi-task heads.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 3,
        bilinear: bool = True,
    ):
        """Initializes the multi-task U-Net model and initialises weights.

        Args:
            in_channels: Number of input channels (default 1 for grayscale).
            out_channels: Number of output channels (default 3 for semantic,
                boundary, and distance targets).
            bilinear: If True, uses bilinear interpolation for upsampling.
                If False, uses learned Transposed Convolution.

        Raises:
            ModelInitializationError: If channels configurations are invalid.
        """
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ModelInitializationError(
                f"Invalid channel counts: in={in_channels}, out={out_channels}. Must be positive."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        logger.info(
            f"Initializing U-Net: in_channels={in_channels}, out_channels={out_channels}, bilinear={bilinear}"
        )

        # 1. Contracting Encoder Path
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        # Bilinear upsampling halves the channels during decoding in blocks.py
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # 2. Expanding Decoder Path
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        # 3. Output Projection Layer
        self.outc = OutConv(64, out_channels)

        # 4. Weight Initialization (He/Kaiming for ReLU activations)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Applies Kaiming/He normal initialization to all convolution weights."""
        logger.debug("Applying He/Kaiming weight initialization...")
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                # Use He normal for conv layers followed by ReLU
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                # Scale weight to 1 and bias to 0 for BN
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs the forward propagation path.

        Validates the input tensor shape, executes encoding down to the bottleneck,
        routes skip-connection tensors to the decoder path, and projects final maps.

        Args:
            x: Input image tensor of shape [B, C_in, H, W].

        Returns:
            torch.Tensor: Predicted maps of shape [B, C_out, H, W].

        Raises:
            ImageDimensionError: If input tensor dimensions are invalid or do not
                match configured input channels.
        """
        # Shape validations
        if len(x.shape) != 4:
            raise ImageDimensionError(
                f"U-Net expects 4D input tensor [B, C, H, W], received shape: {list(x.shape)}"
            )
        if x.shape[1] != self.in_channels:
            raise ImageDimensionError(
                f"Input tensor channel size ({x.shape[1]}) does not match U-Net in_channels ({self.in_channels})."
            )

        # 1. Encoding Path (save skip values)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)  # Bottleneck layer

        # 2. Decoding Path (pass skip connections)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # 3. Final Channel Projection
        logits = self.outc(x)

        return logits

    def count_parameters(self) -> int:
        """Returns the total number of trainable parameters in this model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_summary(self) -> str:
        """Generates a text summary detailing model configuration and weight counts.

        Returns:
            str: Multi-line description of the architecture.
        """
        total_params = self.count_parameters()
        summary = (
            f"==================================================\n"
            f"               U-Net Model Summary                \n"
            f"==================================================\n"
            f"Input Channels   : {self.in_channels}\n"
            f"Output Channels  : {self.out_channels}\n"
            f"Upsampling Type  : {'Bilinear Interpolation' if self.bilinear else 'ConvTranspose2d'}\n"
            f"Trainable Params : {total_params:,}\n"
            f"=================================================="
        )
        return summary
