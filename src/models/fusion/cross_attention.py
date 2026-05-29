"""Cross-Encoder Attention Fusion — Tier 1.5 (PRIMARY NOVELTY).

Pairwise cross-attention between three heterogeneous encoder outputs.
Each encoder attends to the other two, then gated combination produces
the final fused representation.

CRITICAL: Alpha parameters initialized to 0.0 — the model starts as
identity (no cross-attention effect), then gradually learns to
incorporate cross-encoder information. This prevents training instability.

6 directional pairs: A→B, A→C, B→A, B→C, C→A, C→B
Each has separate W_Q, W_K, W_V projections.

U2 UPDATE (Regime-Conditioned Fusion):
    The gate_proj logits are now optionally modulated by regime_probs
    before softmax. Pass regime_probs=(B,3) to enable; pass None to
    fall back to the original unmodulated behaviour (backward-compatible).
    The RegimeConditionedGate is instantiated here and also exposes
    get_early_regime_probs() for hybrid_model.py to call before fusion.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from src.models.fusion.regime_gate import RegimeConditionedGate, RegimeGateConfig


class PairwiseCrossAttention(nn.Module):
    """Cross-attention from encoder i to encoder j.

    CrossAttn(H_i, H_j) = softmax(Q_i @ K_j^T / √d_k) @ V_j
    """

    def __init__(self, d_model: int, n_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.scale = math.sqrt(self.d_k)

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self, h_query: torch.Tensor, h_key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        h_query: (B, T, d) — the encoder that attends
        h_key:   (B, T, d) — the encoder being attended to

        Returns: (output, attn_weights)
        """
        B, T, _ = h_query.shape

        Q = self.W_Q(h_query).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(h_key).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(h_key).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attn_weights = self.attn_dropout(torch.softmax(attn_scores, dim=-1))

        context = torch.matmul(attn_weights, V)          # (B, H, T, d_k)
        context = context.transpose(1, 2).contiguous().view(B, T, -1)

        return self.out_proj(context), attn_weights


class CrossEncoderAttention(nn.Module):
    """Pairwise cross-attention between three heterogeneous encoders.

    For encoders A (TCN), B (Attention), C (BiLSTM):
        H_i' = H_i + α_i · mean(CrossAttn(H_i, H_j), CrossAttn(H_i, H_k))

    CRITICAL: α initialized to 0.0 — identity at start.

    After cross-attention enrichment → regime-conditioned gated combination.
    Exposes gate_weights and regime_scale for interpretability / XAI.

    U2 change summary (all backward-compatible):
        - __init__: instantiates self.regime_gate (RegimeConditionedGate)
        - forward:  accepts optional regime_probs; applies modulation before
                    softmax if provided; returns regime_scale in output dict
        - NEW method: get_early_regime_probs() — delegates to regime_gate,
                    called by hybrid_model.py BEFORE fusion to break the
                    circular dependency (fusion needs regime probs; regime
                    head needs fused repr)
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # --- 6 directional cross-attention pairs (unchanged) ---
        self.cross_attn_ab = PairwiseCrossAttention(d_model, n_heads, dropout)
        self.cross_attn_ac = PairwiseCrossAttention(d_model, n_heads, dropout)
        self.cross_attn_ba = PairwiseCrossAttention(d_model, n_heads, dropout)
        self.cross_attn_bc = PairwiseCrossAttention(d_model, n_heads, dropout)
        self.cross_attn_ca = PairwiseCrossAttention(d_model, n_heads, dropout)
        self.cross_attn_cb = PairwiseCrossAttention(d_model, n_heads, dropout)

        # CRITICAL: initialized to 0.0 — model starts as identity (unchanged)
        self.alpha_a = nn.Parameter(torch.tensor(0.0))
        self.alpha_b = nn.Parameter(torch.tensor(0.0))
        self.alpha_c = nn.Parameter(torch.tensor(0.0))

        # Gate projection (unchanged)
        self.gate_proj = nn.Linear(3 * d_model, 3)

        # --- U2: Regime-conditioned gate ---
        # Instantiated here so it lives inside the fusion module.
        # hybrid_model.py accesses it via self.fusion.regime_gate
        self.regime_gate = RegimeConditionedGate(RegimeGateConfig(
            n_encoders=3,
            n_regimes=3,
            d_model=d_model,
            early_head_hidden=32,
            temperature=1.0,
            dropout=dropout,
        ))

    # ------------------------------------------------------------------
    # U2 helper — called by hybrid_model.py BEFORE fusion
    # ------------------------------------------------------------------
    def get_early_regime_probs(
        self,
        h_tcn: torch.Tensor,
        h_attn: torch.Tensor,
        h_lstm: torch.Tensor,
    ) -> torch.Tensor:
        """Early regime estimate from raw (pre-fusion) encoder outputs.

        Delegates to self.regime_gate.get_early_regime_probs().
        Output is detached — no gradients flow into the encoders through
        this path (prevents circular dependency).

        Returns: regime_probs (B, 3), detached, sums to 1.
        """
        return self.regime_gate.get_early_regime_probs(h_tcn, h_attn, h_lstm)

    # ------------------------------------------------------------------
    # Main forward
    # ------------------------------------------------------------------
    def forward(
        self,
        h_tcn: torch.Tensor,
        h_attn: torch.Tensor,
        h_lstm: torch.Tensor,
        regime_probs: Optional[torch.Tensor] = None,    # U2: (B, 3) or None
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Inputs (all unchanged from Tier 1.5):
            h_tcn, h_attn, h_lstm : (B, T, d_model)

        U2 new argument:
            regime_probs : (B, 3) softmax probs, or None for original behaviour

        Returns:
            h_fused       : (B, T, d_model)
            gate_weights  : (B, T, 3)       — softmax-normalised, sums to 1
            regime_scale  : (B, 3) or None  — per-encoder scale factors (XAI)
        """
        # --- Cross-attention updates (unchanged) ---
        ca_ab, _ = self.cross_attn_ab(h_tcn, h_attn)
        ca_ac, _ = self.cross_attn_ac(h_tcn, h_lstm)
        h_tcn_prime = h_tcn + self.alpha_a * (ca_ab + ca_ac) / 2.0

        ca_ba, _ = self.cross_attn_ba(h_attn, h_tcn)
        ca_bc, _ = self.cross_attn_bc(h_attn, h_lstm)
        h_attn_prime = h_attn + self.alpha_b * (ca_ba + ca_bc) / 2.0

        ca_ca, _ = self.cross_attn_ca(h_lstm, h_tcn)
        ca_cb, _ = self.cross_attn_cb(h_lstm, h_attn)
        h_lstm_prime = h_lstm + self.alpha_c * (ca_ca + ca_cb) / 2.0

        # --- Gate logits (unchanged computation) ---
        h_cat = torch.cat([h_tcn_prime, h_attn_prime, h_lstm_prime], dim=-1)
        gate_logits = self.gate_proj(h_cat)              # (B, T, 3)

        # --- U2: Regime modulation (applied before softmax) ---
        regime_scale: Optional[torch.Tensor] = None
        if regime_probs is not None:
            gate_logits, regime_scale = self.regime_gate(gate_logits, regime_probs)
            # gate_logits : (B, T, 3) — modulated
            # regime_scale: (B, 3)   — for XAI logging

        # Softmax — applied AFTER optional regime modulation
        gate_weights = torch.softmax(gate_logits, dim=-1)   # (B, T, 3)

        # --- Weighted combination (unchanged) ---
        h_fused = (
            gate_weights[:, :, 0:1] * h_tcn_prime
            + gate_weights[:, :, 1:2] * h_attn_prime
            + gate_weights[:, :, 2:3] * h_lstm_prime
        )

        return h_fused, gate_weights, regime_scale