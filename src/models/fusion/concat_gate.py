"""Concat + Learned Gating Fusion — Tier 1 baseline.

Simple but effective: concatenate encoder outputs, compute a softmax gate
per-timestep that decides how much to weigh each encoder.

Input:  Three tensors each (batch, T, d_model)
Output: h_fused (batch, T, d_model), gate_weights (batch, T, 3)

U2 UPDATE (Regime-Conditioned Fusion):
    Mirrors the same regime_probs interface added to CrossEncoderAttention
    so that Tier 1 ablations remain comparable to Tier 1.5 when U2 is
    enabled. Pass regime_probs=None (default) for original behaviour.

    IMPORTANT: ConcatGateFusion does NOT instantiate its own regime_gate.
    It receives the regime_gate from the outside (hybrid_model.py passes
    it in, or you can use the CrossEncoderAttention's gate directly).
    This avoids duplicating the early_head MLP and keeps ablations clean.
    See hybrid_model.py for how this is wired.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConcatGateFusion(nn.Module):
    """Learnable gating over concatenated encoder outputs.

    1. Concatenate: H_cat = [H_tcn; H_attn; H_lstm] → (batch, T, 3*d_model)
    2. Gate logits: g_raw = Linear(3*d, 3)(H_cat)   → (batch, T, 3)
    3. [U2] Regime modulation: g_raw *= regime_scale  (if regime_probs given)
    4. Gate weights: g = softmax(g_raw)              → (batch, T, 3)
    5. Fuse: H = g₀·H_tcn + g₁·H_attn + g₂·H_lstm  → (batch, T, d_model)

    Returns (h_fused, gate_weights, regime_scale).
    regime_scale is None when regime_probs is not passed (backward-compatible).
    """

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.d_model = d_model
        self.gate_proj = nn.Linear(3 * d_model, 3)
        # regime_gate is NOT instantiated here — injected from outside
        # (see hybrid_model.py) to avoid parameter duplication in ablations
        self.regime_gate: Optional[nn.Module] = None

    def forward(
        self,
        h_tcn: torch.Tensor,
        h_attn: torch.Tensor,
        h_lstm: torch.Tensor,
        regime_probs: Optional[torch.Tensor] = None,    # U2: (B, 3) or None
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Each input: (batch, T, d_model).

        Returns:
            h_fused      : (B, T, d_model)
            gate_weights : (B, T, 3)       — sums to 1 per timestep
            regime_scale : (B, 3) or None
        """
        h_cat = torch.cat([h_tcn, h_attn, h_lstm], dim=-1)  # (B, T, 3*d)
        gate_logits = self.gate_proj(h_cat)                  # (B, T, 3)

        # U2: regime modulation (only if regime_gate injected and probs given)
        regime_scale: Optional[torch.Tensor] = None
        if regime_probs is not None and self.regime_gate is not None:
            gate_logits, regime_scale = self.regime_gate(gate_logits, regime_probs)

        gate_weights = torch.softmax(gate_logits, dim=-1)    # (B, T, 3)

        h_fused = (
            gate_weights[:, :, 0:1] * h_tcn
            + gate_weights[:, :, 1:2] * h_attn
            + gate_weights[:, :, 2:3] * h_lstm
        )

        return h_fused, gate_weights, regime_scale