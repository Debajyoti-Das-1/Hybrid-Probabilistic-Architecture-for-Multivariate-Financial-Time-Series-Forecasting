"""Bidirectional LSTM Encoder.

Captures ordered sequential dependencies with explicit memory cells.
Bidirectional is valid here — we're looking WITHIN the lookback window,
not beyond it. All data is historical relative to the forecast horizon.

Input:  (batch, T, d_model)
Output: (batch, T, d_model)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMEncoder(nn.Module):
    """Bidirectional LSTM returning per-timestep representations.

    Architecture:
        nn.LSTM(d_model, hidden_size=d_model//2, num_layers=2,
                bidirectional=True, dropout=0.2, batch_first=True)

    Output: (batch, T, d_model)  — d_model//2 × 2 directions = d_model

    Hyperparameters:
        d_model: 128, n_layers: 2, dropout: 0.2
    """

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.d_model = d_model

        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,  # Each direction → d_model//2
            num_layers=n_layers,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )

        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, T, d_model) → (batch, T, d_model)"""
        output, _ = self.lstm(x)  # (batch, T, 2 * hidden_size)
        return self.ln(output)