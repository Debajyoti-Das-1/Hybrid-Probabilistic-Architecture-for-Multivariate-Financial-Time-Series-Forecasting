"""Direct Multi-Step Point Forecast Head.

Takes the LAST timestep's fused representation and predicts all k future
steps in a single forward pass. No autoregressive decoding — error
accumulation is catastrophic on financial data.

Input:  H_fused[:, -1, :] → (batch, d_model)
Output: (batch, k, n_feat_out)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PointForecastHead(nn.Module):
    """Direct multi-step forecast from the last hidden state.

    Linear(d_model, d_model//2) → GELU → Dropout(0.1)
    → Linear(d_model//2, k × n_feat_out) → Reshape to (batch, k, n_feat_out)
    """

    def __init__(
        self,
        d_model: int = 128,
        k: int = 5,
        n_feat_out: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.k = k
        self.n_feat_out = n_feat_out

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, k * n_feat_out),
        )

    def forward(self, h_fused_last: torch.Tensor) -> torch.Tensor:
        """h_fused_last: (batch, d_model) → (batch, k, n_feat_out)"""
        out = self.head(h_fused_last)
        return out.view(-1, self.k, self.n_feat_out)