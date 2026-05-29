"""Temporal Convolutional Network (TCN) Encoder.

Captures local multi-scale temporal patterns via dilated causal convolutions
with exponentially increasing receptive fields.

Key design decisions:
- Manual causal padding (NOT PyTorch's built-in) to guarantee causality
- Weight normalization (NOT BatchNorm — unstable on financial non-stationary data)
- GELU activation (better gradient flow than ReLU)
- Residual connections
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.utils.parametrizations as parametrize


class CausalConv1d(nn.Module):
    """1D convolution with manual left-side causal padding.

    For dilation d and kernel K, pads (K-1)*d zeros on the LEFT only.
    This ensures output at position t depends only on inputs at positions ≤ t.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        # CRITICAL: padding=0 — we handle it manually for causality
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, T) → (batch, out_channels, T)"""
        # Pad left only — guarantees causality
        x_padded = nn.functional.pad(x, (self.padding, 0))
        return self.conv(x_padded)


class TCNBlock(nn.Module):
    """Single TCN residual block.

    Architecture:
        CausalConv1d → WeightNorm → GELU → Dropout
        → CausalConv1d → WeightNorm → GELU → Dropout
        + residual
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.conv1 = CausalConv1d(d_model, d_model, kernel_size, dilation)
        self.conv2 = CausalConv1d(d_model, d_model, kernel_size, dilation)

        # Apply weight normalization (not BatchNorm — unstable on financial data)
        parametrize.weight_norm(self.conv1.conv)
        parametrize.weight_norm(self.conv2.conv)

        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, d_model, T) → (batch, d_model, T)"""
        residual = x

        out = self.dropout(self.gelu(self.conv1(x)))
        out = self.dropout(self.gelu(self.conv2(out)))

        return out + residual


class TCNEncoder(nn.Module):
    """Stack of TCN blocks with exponentially increasing dilation.

    Input:  (batch, T, d_model) — channels-last
    Output: (batch, T, d_model) — channels-last

    Hyperparameters:
        d_model: 128, kernel_size: 3, n_layers: 4, dropout: 0.2
        Receptive field = 2^4 * (3-1) + 1 = 33 timesteps
    """

    def __init__(
        self,
        d_model: int = 128,
        kernel_size: int = 3,
        n_layers: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            TCNBlock(d_model, kernel_size, dilation=2**i, dropout=dropout)
            for i in range(n_layers)
        ])

        # Receptive field for reference
        self.receptive_field = (
            sum(2 * (kernel_size - 1) * (2**i) for i in range(n_layers)) + 1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, T, d_model) → (batch, T, d_model)"""
        # Conv1d expects (batch, channels, T)
        out = x.transpose(1, 2)

        for block in self.blocks:
            out = block(out)

        # Back to channels-last
        return out.transpose(1, 2)