"""Auxiliary Regime Classification Head.

Classifies current market regime (bull / bear / sideways) from the
mean-pooled fused representation. Provides market-state awareness.

Input:  H_fused → (batch, T, d_model)
Output: (batch, 3) — raw logits (softmax applied in loss, not here)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RegimeHead(nn.Module):
    """Regime classification MLP.

    1. Global pooling: h_global = H_fused.mean(dim=1)
    2. MLP: Linear → ReLU → Dropout → Linear(→3)
    3. Returns raw logits (softmax in loss function)
    """

    def __init__(self, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 3),
        )

    def forward(self, h_fused: torch.Tensor) -> torch.Tensor:
        """h_fused: (batch, T, d_model) → (batch, 3) raw logits"""
        h_global = h_fused.mean(dim=1)  # (batch, d_model)
        return self.head(h_global)