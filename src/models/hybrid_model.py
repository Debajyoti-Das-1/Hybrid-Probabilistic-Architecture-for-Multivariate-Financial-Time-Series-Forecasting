"""Hybrid Probabilistic Forecast Model — Main Assembly.

Assembles all components into a single nn.Module:
- Tier 1:   TCN + Attn + BiLSTM → ConcatGate → PointHead
- Tier 1.5: Replace ConcatGate with CrossEncoderAttention
- Tier 2:   Add DistributionalHead + RegimeHead

Fully serializable with torch.save / torch.load.
ModelConfig is saved as part of the checkpoint dict.

U1 UPDATE (Gated Volatility Memory):
    VolatilityMemory is instantiated when config.volatility_memory=True.
    forward() accepts an optional h_sigma (GRU hidden state) and returns
    h_sigma_new so callers can thread it across sequential inference steps.
    During training on independent windows, pass h_sigma=None each call.

U2 UPDATE (Regime-Conditioned Fusion):
    forward() now runs a TWO-PASS approach to break the circular dependency
    between fusion (needs regime probs) and the regime head (needs fused repr):

    Pass 1 — Early regime estimate (before fusion):
        Pool raw encoder outputs → lightweight MLP → p_regime_early (detached)

    Pass 2 — Full forward (regime-conditioned):
        fusion(H_tcn, H_attn, H_lstm, regime_probs=p_regime_early)
        Full regime head still runs on H_fused for the CE loss.

    The early MLP lives inside CrossEncoderAttention.regime_gate (or is
    injected into ConcatGateFusion.regime_gate for Tier 1 ablations).

U3 UPDATE (Feature Dependency GNN):
    FeatureGNN is instantiated when config.feature_graph=True and is inserted
    as the very first operation in forward() — BEFORE Time2Vec and input_proj.

    Input:  x (B, T, n_feat_in) — raw feature tensor
    Output: x (B, T, n_feat_in) — enriched features (same shape)

    The GCN learns a feature adjacency matrix (warm-started with domain edges)
    and enriches each feature by aggregating information from its structurally
    related neighbours before the features are projected to d_model.

    Backward compatibility: if config.feature_graph=False the GNN is not
    instantiated and the pipeline is identical to the pre-U3 version.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoders.tcn import TCNEncoder
from src.models.encoders.attention import AttentionEncoder
from src.models.encoders.bilstm import BiLSTMEncoder
from src.models.encoders.feature_graph import FeatureGNN, FeatureGraphConfig
from src.models.fusion.concat_gate import ConcatGateFusion
from src.models.fusion.cross_attention import CrossEncoderAttention
from src.models.heads.point_head import PointForecastHead
from src.models.heads.distributional_head import DistributionalHead
from src.models.heads.regime_head import RegimeHead
from src.models.heads.volatility_memory import VolatilityMemory, VolatilityMemoryConfig
from src.utils.config import ModelConfig


class Time2Vec(nn.Module):
    """Learnable temporal encoding (differentiable, trains with the model).

    Component 0:       ω₀·τ + φ₀              (linear trend)
    Components 1..d_t: sin(ωᵢ·τ + φᵢ)          (periodic)

    Initialize ω and φ from N(0, 0.01).
    Concatenated with features before projection to d_model.
    """

    def __init__(self, d_t: int = 16):
        super().__init__()
        self.d_t = d_t
        self.omega_linear   = nn.Parameter(torch.randn(1) * 0.01)
        self.phi_linear     = nn.Parameter(torch.randn(1) * 0.01)
        self.omega_periodic = nn.Parameter(torch.randn(d_t - 1) * 0.01)
        self.phi_periodic   = nn.Parameter(torch.randn(d_t - 1) * 0.01)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        """
        tau: (batch, T) — time indices normalized to [0, 1]
        Returns: (batch, T, d_t)
        """
        tau = tau.unsqueeze(-1)                                    # (B, T, 1)
        linear   = self.omega_linear * tau + self.phi_linear       # (B, T, 1)
        periodic = torch.sin(
            self.omega_periodic * tau + self.phi_periodic
        )                                                          # (B, T, d_t-1)
        return torch.cat([linear, periodic], dim=-1)               # (B, T, d_t)


class HybridForecastModel(nn.Module):
    """Full hybrid model. Tier controlled by config flags.

    Forward signature:
        x      : (batch, T, n_feat_in)
        tau    : (batch, T)            — time indices for Time2Vec
        h_sigma: (1, batch, vol_hidden) or None   — U1: GRU hidden state

    Returns dict:
        'point_pred'   : (batch, k, 4)
        'mu'           : (batch, k, 4) or None
        'sigma'        : (batch, k, 4) or None   — volatility-memory corrected
        'nu'           : (batch, k, 4) or None
        'regime_logits': (batch, 3)   or None
        'gate_weights' : (batch, T, 3)
        'regime_scale' : (batch, 3)   or None    — U2: per-encoder regime scale
        'h_sigma_new'  : (1, batch, vol_hidden) or None  — U1: updated GRU state
        'fused'        : (batch, T, d_model)     — exposed for XAI / IG
        'attn_weights' : list of attention weight tensors
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.d_model

        # --- U3: Feature Dependency GNN (BEFORE input projection) ---
        # Enriches the raw n_feat_in features by aggregating structurally
        # related neighbours via a learned GCN adjacency matrix.
        # Near-identity at init (W=0): output = x for the first forward pass.
        # Set config.feature_graph=False to bypass and reproduce pre-U3 results.
        self.feature_gnn: Optional[FeatureGNN] = None
        if config.feature_graph:
            self.feature_gnn = FeatureGNN(FeatureGraphConfig(
                n_feat=config.n_feat_in,
                dropout=config.feature_graph_dropout,
            ))

        # --- Time2Vec (unchanged) ---
        self.time2vec = Time2Vec(config.d_t)

        # --- Input projection (unchanged) ---
        self.input_proj = nn.Linear(config.n_feat_in + config.d_t, d)

        # --- Three parallel encoders (unchanged) ---
        self.tcn_encoder = TCNEncoder(
            d_model=d,
            kernel_size=config.tcn.kernel_size,
            n_layers=config.tcn.layers,
            dropout=config.tcn.dropout,
        )
        self.attn_encoder = AttentionEncoder(
            d_model=d,
            n_heads=config.attention.heads,
            n_layers=config.attention.layers,
            dropout=config.attention.dropout,
        )
        self.bilstm_encoder = BiLSTMEncoder(
            d_model=d,
            n_layers=config.bilstm.layers,
            dropout=config.bilstm.dropout,
        )

        # --- Fusion mechanism ---
        # CrossEncoderAttention already instantiates regime_gate internally (U2).
        # ConcatGateFusion gets the same regime_gate injected from here so that
        # Tier 1 ablations share the same gate module and parameter count.
        if config.fusion == "cross_attention":
            self.fusion = CrossEncoderAttention(
                d_model=d,
                n_heads=config.cross_attention_heads,
                dropout=0.1,
            )
        else:
            self.fusion = ConcatGateFusion(d_model=d)
            # U2: inject regime_gate into concat fusion so ablations are fair.
            # We borrow the gate from a temporarily-created CrossEncoderAttention
            # (only the regime_gate sub-module, not the cross-attention pairs).
            if config.regime_conditioned_fusion:
                from src.models.fusion.regime_gate import (
                    RegimeConditionedGate, RegimeGateConfig,
                )
                self.fusion.regime_gate = RegimeConditionedGate(RegimeGateConfig(
                    n_encoders=3,
                    n_regimes=3,
                    d_model=d,
                    early_head_hidden=32,
                    temperature=config.regime_gate_temperature,
                    dropout=0.1,
                ))

        # --- Point forecast head (always active, unchanged) ---
        self.point_head = PointForecastHead(
            d_model=d, k=config.k, n_feat_out=config.n_feat_out,
        )

        # --- Optional Tier 2 heads (unchanged interface) ---
        self.distributional_head: Optional[DistributionalHead] = None
        self.regime_head: Optional[RegimeHead] = None

        # --- U1: Gated volatility memory ---
        self.vol_memory: Optional[VolatilityMemory] = None
        if config.volatility_memory:
            self.vol_memory = VolatilityMemory(VolatilityMemoryConfig(
                k=config.k,
                n_feat=config.n_feat_out,
                hidden_size=config.vol_memory_hidden,
                dropout=0.1,
                residual=True,
            ))

    # ------------------------------------------------------------------
    # Tier 2 activation helpers (unchanged interface)
    # ------------------------------------------------------------------
    def enable_distributional_head(self) -> None:
        """Enable Student-t distributional head (Tier 2)."""
        self.distributional_head = DistributionalHead(
            d_model=self.config.d_model,
            k=self.config.k,
            n_feat_out=self.config.n_feat_out,
        )

    def enable_regime_head(self) -> None:
        """Enable auxiliary regime classification head (Tier 2)."""
        self.regime_head = RegimeHead(d_model=self.config.d_model)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        tau: torch.Tensor,
        h_sigma: Optional[torch.Tensor] = None,   # U1: GRU hidden state
    ) -> Dict[str, Optional[torch.Tensor]]:
        """
        x      : (batch, T, n_feat_in)
        tau    : (batch, T)
        h_sigma: (1, batch, vol_hidden) or None — pass None to auto-init zeros
        """

        # ----------------------------------------------------------------
        # STAGE 0 (U3): Feature Dependency GNN — enriches raw features
        #
        # Applied BEFORE Time2Vec and input_proj so that the encoders
        # receive GCN-enriched features rather than independent flat channels.
        #
        # Shape invariant: (B, T, n_feat_in) → (B, T, n_feat_in)
        # Near-identity at init: output ≈ x (residual + zero-init W).
        # Skipped entirely when config.feature_graph=False.
        # ----------------------------------------------------------------
        if self.feature_gnn is not None:
            x = self.feature_gnn(x)                      # (B, T, n_feat_in)

        # ----------------------------------------------------------------
        # STAGE 1: Input projection (unchanged)
        # ----------------------------------------------------------------
        t2v   = self.time2vec(tau)                       # (B, T, d_t)
        x_cat = torch.cat([x, t2v], dim=-1)              # (B, T, n_feat_in + d_t)
        h     = self.input_proj(x_cat)                   # (B, T, d_model)

        # ----------------------------------------------------------------
        # STAGE 2: Three parallel encoders (unchanged)
        # ----------------------------------------------------------------
        h_tcn              = self.tcn_encoder(h)
        h_attn, attn_weights = self.attn_encoder(h)
        h_lstm             = self.bilstm_encoder(h)

        # ----------------------------------------------------------------
        # STAGE 3 (U2): Early regime estimate — BEFORE fusion
        #
        # Purpose: get regime_probs to condition the fusion gate, without
        # needing the fused repr (which doesn't exist yet).
        #
        # Two-call design (single MLP run via _pool_and_run_early_head):
        #   get_early_regime_logits() → undetached logits kept in graph.
        #       loss.py applies auxiliary CE(regime_logits_early, labels)
        #       which gives early_regime_head a direct gradient signal.
        #   F.softmax(logits.detach()) → detached probs for gate conditioning.
        #       .detach() here prevents the circular path:
        #       loss → gate → early_head → encoders → loss
        # ----------------------------------------------------------------
        regime_probs_early:  Optional[torch.Tensor] = None
        regime_logits_early: Optional[torch.Tensor] = None

        if self.config.regime_conditioned_fusion:
            if self.config.fusion == "cross_attention":
                _gate = self.fusion.regime_gate
            elif hasattr(self.fusion, "regime_gate") and self.fusion.regime_gate is not None:
                _gate = self.fusion.regime_gate
            else:
                _gate = None

            if _gate is not None:
                # Single MLP run — undetached logits for loss, detached probs for gate
                regime_logits_early = _gate.get_early_regime_logits(h_tcn, h_attn, h_lstm)
                regime_probs_early  = F.softmax(regime_logits_early.detach(), dim=-1)

        # ----------------------------------------------------------------
        # STAGE 4: Fusion — regime-conditioned if regime_probs_early given
        #
        # Both CrossEncoderAttention and ConcatGateFusion now return a
        # 3-tuple: (h_fused, gate_weights, regime_scale).
        # regime_scale is None when regime_probs is None.
        # ----------------------------------------------------------------
        h_fused, gate_weights, regime_scale = self.fusion(
            h_tcn, h_attn, h_lstm,
            regime_probs=regime_probs_early,
        )
        # h_fused     : (B, T, d_model)
        # gate_weights: (B, T, 3)
        # regime_scale: (B, 3) or None

        # ----------------------------------------------------------------
        # STAGE 5: Point forecast head (unchanged)
        # ----------------------------------------------------------------
        h_last     = h_fused[:, -1, :]           # (B, d_model) — last timestep
        point_pred = self.point_head(h_last)      # (B, k, n_feat_out)

        # ----------------------------------------------------------------
        # STAGE 6: Distributional head + U1 Volatility Memory
        # ----------------------------------------------------------------
        mu, sigma, nu = None, None, None
        h_sigma_new: Optional[torch.Tensor] = None

        if self.distributional_head is not None:
            mu, sigma_raw, nu = self.distributional_head(h_last)
            # mu, sigma_raw, nu : each (B, k, n_feat_out)

            if self.vol_memory is not None:
                # U1: thread volatility memory — sigma_raw goes in, corrected sigma comes out
                # h_sigma=None → auto-initialised to zeros inside vol_memory
                sigma, h_sigma_new = self.vol_memory(sigma_raw, h_sigma)
            else:
                sigma      = sigma_raw
                h_sigma_new = None

        # ----------------------------------------------------------------
        # STAGE 7: Full regime head — on fused representation
        #
        # This is the head whose logits enter the CE regime loss.
        # Deliberately separate from the early estimate used in Stage 3.
        # Running it on H_fused (not raw encoder pool) means the full head
        # still benefits from the richer regime-conditioned representation.
        # ----------------------------------------------------------------
        regime_logits: Optional[torch.Tensor] = None
        if self.regime_head is not None:
            regime_logits = self.regime_head(h_fused)   # (B, 3)

        return {
            "point_pred":          point_pred,          # (B, k, 4)
            "mu":                  mu,                  # (B, k, 4) or None
            "sigma":               sigma,               # (B, k, 4) or None — vol-memory corrected
            "nu":                  nu,                  # (B, k, 4) or None
            "regime_logits":       regime_logits,       # (B, 3) or None — full head, for CE loss
            "regime_logits_early": regime_logits_early, # (B, 3) or None — early head, for aux CE loss
            "gate_weights":        gate_weights,        # (B, T, 3) — for XAI
            "regime_scale":        regime_scale,        # (B, 3) or None — U2 XAI
            "h_sigma_new":         h_sigma_new,         # (1,B,32) or None — U1 threading
            "fused":               h_fused,             # (B, T, d_model)  — for IG
            "attn_weights":        attn_weights,        # list of attn tensors
        }