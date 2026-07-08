"""Reusable building blocks for U-Net, U-Net++, and Attention U-Net architectures.

Implements double convolutions, downsampling, upsampling with dynamic skip-connection
padding, and 1x1 output projections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

# Import logger and exceptions
from src.utils.logger import get_logger
from src.utils.exceptions import ModelInitializationError

logger = get_logger(__name__)


class DoubleConv(nn.Module):
    """A block containing two sequences of Conv2d -> BatchNorm2d -> ReLU.

    Maintains spatial dimensions using padded 3x3 convolutions by default.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: Optional[int] = None,
        kernel_size: int = 3,
        padding: int = 1,
    ):
        """Initializes the DoubleConv block.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            mid_channels: Optional intermediate feature channels (defaults to out_channels).
            kernel_size: Size of the convolving kernel.
            padding: Zero-padding added to both sides of the input.

        Raises:
            ModelInitializationError: If channel values are non-positive.
        """
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ModelInitializationError(
                f"DoubleConv channels must be positive. In: {in_channels}, Out: {out_channels}"
            )

        mid_ch = mid_channels if mid_channels is not None else out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                mid_ch,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                mid_ch,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies double convolutions to the input tensor.

        Args:
            x: Input tensor of shape [B, C_in, H, W].

        Returns:
            torch.Tensor: Convolved output feature maps of shape [B, C_out, H, W].
        """
        return self.double_conv(x)


class Down(nn.Module):
    """Downsampling block that applies MaxPool2d(2x2) followed by a DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        """Initializes the Down block.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
        """
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies max pooling and double convolutions to the input tensor.

        Args:
            x: Input tensor of shape [B, C_in, H, W].

        Returns:
            torch.Tensor: Downsampled output of shape [B, C_out, H/2, W/2].
        """
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling block that scales feature maps and merges skip connections.

    Supports both bilinear upsampling and learned Transposed Convolutions. Pads
    the upscaled tensor dynamically to match the skip connection size if rounding
    mismatches occur.
    """

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        """Initializes the Up block.

        Args:
            in_channels: Number of input channels (before concatenation).
            out_channels: Number of output feature channels.
            bilinear: If True, uses bilinear interpolation upsampling.
                If False, uses ConvTranspose2d upsampling.
        """
        super().__init__()

        # If using bilinear, the input channels are halved by the interpolation step,
        # but the actual channels remain identical until concatenation.
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            # After concat, channels are in_channels + (in_channels // 2)
            # e.g., if upsampling 1024 channels, we get 512 upsampled + 512 skip = 1024 channels.
            # DoubleConv maps in_channels (e.g. 1024) -> out_channels (e.g. 512).
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            # After TransposeConv, channels are (in_channels // 2) + skip_channels
            # DoubleConv maps in_channels (upsampled half + skip half) -> out_channels.
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Performs upsampling, dynamic padding alignment, merging, and convolution.

        Args:
            x1: Low-resolution tensor from the expanding path [B, C1, H1, W1].
            x2: High-resolution skip-connection tensor from the contracting path [B, C2, H2, W2].

        Returns:
            torch.Tensor: Convolved merged output of shape [B, C_out, H2, W2].
        """
        # 1. Upsample the low-res feature map
        x1 = self.up(x1)

        # 2. Compute spatial dimension differences and pad x1 to match x2 exactly
        # This handles input dimension sizes that are not powers of two.
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        if diff_y > 0 or diff_x > 0:
            # F.pad expects padding as (left, right, top, bottom)
            x1 = F.pad(
                x1,
                [
                    diff_x // 2,
                    diff_x - diff_x // 2,
                    diff_y // 2,
                    diff_y - diff_y // 2,
                ],
            )

        # 3. Concatenate along the channel axis (dim 1)
        x = torch.cat([x2, x1], dim=1)

        # 4. Apply double convolution
        return self.conv(x)


class OutConv(nn.Module):
    """1x1 Convolution block to project feature maps to target output channels."""

    def __init__(self, in_channels: int, out_channels: int):
        """Initializes the OutConv block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of target prediction channels (classes).
        """
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies 1x1 convolution mapping.

        Args:
            x: Input tensor of shape [B, C_in, H, W].

        Returns:
            torch.Tensor: Projected tensor of shape [B, C_out, H, W].
        """
        return self.conv(x)
