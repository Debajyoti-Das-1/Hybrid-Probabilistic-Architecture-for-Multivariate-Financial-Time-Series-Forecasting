"""
regime_gate.py
--------------
Regime-Conditioned Fusion Gate for the Hybrid Probabilistic Forecasting Architecture.

Motivation
----------
The current fusion gate (cross_attention.py, Tier 1.5) computes encoder mixture
weights g = softmax(W_g * H_cat). These weights are input-dependent but NOT
explicitly regime-aware. Your ablation (Finding 1, Table 10) already showed:
    - MSE-only training:        TCN=95%,  Attention=3%,  BiLSTM=2%
    - Full Tier-2 training:     TCN=0.7%, Attention=22%, BiLSTM=76%

The gate weights shift dramatically with the loss objective — but at inference
time they are fixed to whatever the training loss induced. They cannot respond
to the *current market regime* dynamically.

This module fixes that. By multiplying the gate logits by a learned regime
embedding, the fusion weights become structurally regime-conditioned:
    - Bull market  → may amplify Attention (trend-following, long-range)
    - Bear market  → may amplify BiLSTM   (regime memory, crash patterns)
    - Sideways     → may amplify TCN       (local mean-reversion patterns)

The model learns which encoder to trust per regime from data — we do not
hard-code these assignments. The embeddings are initialized to ones (identity)
so the module starts as a no-op and the optimizer discovers regime-encoder
associations from scratch.

Architecture
------------
    regime_probs (B, 3)              <- softmax output of regime head
         |
    RegimeEmbedding(3 -> 3)          <- learned 3x3 matrix E_r
         |
    regime_scale (B, 3)              <- one scale factor per encoder
         |
    gate_logits (B, T, 3)            <- raw logits from fusion module
         |
    gate_logits * regime_scale[:,None,:]  <- modulate logits (broadcast over T)
         |
    softmax(-1)                      <- normalized gate weights
         |
    gate_weights (B, T, 3)           <- regime-conditioned encoder weights

The modulation is multiplicative (not additive) so a regime scale of 0 can
completely suppress an encoder, and a scale > 1 amplifies it. Scales are
constrained positive via softplus to prevent sign-flipping the logits.

Ordering fix in hybrid_model.py
---------------------------------
This module introduces a dependency: fusion needs regime_probs, but regime_probs
are currently computed from the fused representation. To break the cycle, we use
a two-pass approach:

    Pass 1 (early regime estimate):
        h_pool = mean(H_tcn, H_attn, H_lstm).mean(dim=1)   <- pool raw encoders
        regime_logits_early = self.regime_head_early(h_pool) <- lightweight MLP
        p_regime_early = softmax(regime_logits_early)        <- detached from graph

    Pass 2 (full forward):
        H_fused = fusion(H_tcn, H_attn, H_lstm, p_regime=p_regime_early)
        regime_logits_full = self.regime_head(H_fused.mean(dim=1))  <- full head

    Loss uses regime_logits_full (not early). The early estimate is only for
    conditioning the gate — it does not contribute to regime loss.

    regime_head_early is a 2-layer MLP: Linear(d_model,32) -> ReLU -> Linear(32,3)
    It is cheap (~4K params) and trained implicitly through the gate gradients.

Unit test target
----------------
tests/test_fusion.py :: test_regime_gate_shifts_weights()
    - Create bull probs [0.9, 0.05, 0.05] and bear probs [0.05, 0.9, 0.05]
    - Pass same gate_logits with each regime
    - Assert gate_weights differ between bull and bear
    - Assert gate_weights.sum(dim=-1) == 1.0 (softmax property)
    - Assert (regime_scale > 0).all() (softplus guarantee)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Tuple


@dataclass
class RegimeGateConfig:
    """Configuration for the RegimeConditionedGate module.

    Attributes
    ----------
    n_encoders : int
        Number of parallel encoders (3: TCN, Attention, BiLSTM).
    n_regimes : int
        Number of regime classes (3: bull, bear, sideways).
    d_model : int
        Encoder hidden dimension — used for the early regime head.
    early_head_hidden : int
        Hidden size of the early (pre-fusion) regime MLP. Keep small.
    temperature : float
        Softmax temperature for regime_scale. Lower = sharper regime
        specialization. 1.0 is neutral; try 0.5 for harder routing.
    dropout : float
        Dropout on regime embedding output.
    """
    n_encoders: int = 3
    n_regimes: int = 3
    d_model: int = 128
    early_head_hidden: int = 32
    temperature: float = 1.0
    dropout: float = 0.1


class RegimeConditionedGate(nn.Module):
    """Modulates fusion gate logits based on current market regime probabilities.

    Takes the raw gate logits from the fusion module and scales them
    element-wise using a learned regime-to-encoder affinity matrix.
    The result is a gate that is both input-dependent (from the fusion
    module's own logits) and regime-dependent (from this module).

    Parameters
    ----------
    config : RegimeGateConfig

    Forward inputs
    --------------
    gate_logits : Tensor (B, T, n_encoders)
        Raw pre-softmax gate logits from ConcatGateFusion or
        CrossEncoderAttention. This module scales them; the caller
        applies softmax after.
    regime_probs : Tensor (B, n_regimes)
        Softmax probabilities over regime classes. Typically the
        early regime estimate (see hybrid_model.py ordering fix).

    Forward outputs
    ---------------
    gate_logits_conditioned : Tensor (B, T, n_encoders)
        Regime-modulated gate logits. Apply softmax to get weights.
    regime_scale : Tensor (B, n_encoders)
        The per-encoder scale factors (diagnostic / for XAI logging).

    Example
    -------
    >>> cfg = RegimeGateConfig(n_encoders=3, n_regimes=3, d_model=128)
    >>> gate = RegimeConditionedGate(cfg)
    >>> logits = torch.randn(8, 128, 3)          # (B, T, n_encoders)
    >>> probs  = F.softmax(torch.randn(8, 3), dim=-1)   # (B, n_regimes)
    >>> logits_out, scale = gate(logits, probs)
    >>> logits_out.shape
    torch.Size([8, 128, 3])
    >>> (scale > 0).all()
    tensor(True)
    """

    def __init__(self, config: RegimeGateConfig):
        super().__init__()
        self.config = config
        self.n_encoders = config.n_encoders
        self.n_regimes = config.n_regimes
        self.temperature = config.temperature

        # Regime-to-encoder affinity: E_r maps regime probs to encoder scales
        # Shape: (n_regimes, n_encoders) — each row is one regime's encoder preference
        # Initialized to ones so at init: regime_scale ≈ uniform (no preference)
        self.regime_embedding = nn.Linear(
            config.n_regimes,
            config.n_encoders,
            bias=True,
        )
        self.dropout = nn.Dropout(config.dropout)

        # Early regime head — lightweight MLP on mean-pooled raw encoder outputs
        # Used in hybrid_model.py Pass 1 to get regime_probs before fusion
        # Input: mean-pooled concatenation of 3 encoder outputs = (B, d_model)
        self.early_regime_head = nn.Sequential(
            nn.Linear(config.d_model, config.early_head_hidden),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.early_head_hidden, config.n_regimes),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize regime embedding to near-identity (no initial preference).

        At init, all encoders should have equal regime scale ≈ 1.0.
        We achieve this by initializing weights near zero and bias to
        a value that makes softplus(bias) ≈ 1.0.
        softplus(x) = 1.0 when x ≈ 0.541, so set bias to 0.541.
        This means at init: regime_scale = softplus(0 * regime_probs + 0.541) ≈ 1.0
        and the gate behaves identically to the ungated version.
        """
        nn.init.zeros_(self.regime_embedding.weight)
        nn.init.constant_(self.regime_embedding.bias, 0.541)

        # Early head: standard Xavier init
        for layer in self.early_regime_head:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(
        self,
        gate_logits: torch.Tensor,
        regime_probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        gate_logits : Tensor (B, T, n_encoders)
        regime_probs : Tensor (B, n_regimes) — must sum to 1 along dim=-1

        Returns
        -------
        gate_logits_conditioned : Tensor (B, T, n_encoders)
        regime_scale : Tensor (B, n_encoders)   for logging/XAI
        """
        B, T, E = gate_logits.shape
        assert E == self.n_encoders, (
            f"Expected {self.n_encoders} encoders, got {E}"
        )
        assert regime_probs.shape == (B, self.n_regimes), (
            f"regime_probs shape mismatch: expected ({B}, {self.n_regimes}), "
            f"got {tuple(regime_probs.shape)}"
        )
        assert torch.allclose(regime_probs.sum(dim=-1), torch.ones(B, device=regime_probs.device), atol=1e-4), (
            "regime_probs must sum to 1 — apply softmax upstream"
        )

        # Map regime probabilities → per-encoder scale factors
        # (B, n_regimes) @ (n_regimes, n_encoders)^T → (B, n_encoders)
        raw_scale = self.regime_embedding(regime_probs)     # (B, n_encoders)
        raw_scale = self.dropout(raw_scale)

        # softplus ensures scale > 0 (scale of 0 would kill an encoder entirely)
        regime_scale = F.softplus(raw_scale / self.temperature)  # (B, n_encoders)

        # Modulate gate logits: broadcast regime_scale over T dimension
        # (B, T, n_encoders) * (B, 1, n_encoders) → (B, T, n_encoders)
        gate_logits_conditioned = gate_logits * regime_scale.unsqueeze(1)

        return gate_logits_conditioned, regime_scale

    def get_early_regime_probs(
        self,
        H_tcn: torch.Tensor,
        H_attn: torch.Tensor,
        H_lstm: torch.Tensor,
    ) -> torch.Tensor:
        """Compute early regime estimate from raw (pre-fusion) encoder outputs.

        Call this in hybrid_model.py BEFORE the fusion step to get
        regime_probs for conditioning the gate — breaking the circular
        dependency (fusion needs regime; regime needs fusion).

        The returned probs are DETACHED — no gradient flows into the encoders
        through this path. The early_regime_head trains via its own auxiliary
        CE loss (L_early_regime), computed in loss.py using the undetached
        logits returned by get_early_regime_logits().

        Parameters
        ----------
        H_tcn, H_attn, H_lstm : Tensor (B, T, d_model)

        Returns
        -------
        regime_probs : Tensor (B, n_regimes) — detached, sums to 1
        """
        logits_early = self._pool_and_run_early_head(H_tcn, H_attn, H_lstm)
        return F.softmax(logits_early.detach(), dim=-1)

    def get_early_regime_logits(
        self,
        H_tcn: torch.Tensor,
        H_attn: torch.Tensor,
        H_lstm: torch.Tensor,
    ) -> torch.Tensor:
        """Return UNDETACHED early regime logits for auxiliary loss computation.

        Call this in hybrid_model.py alongside get_early_regime_probs() and
        include the result in the forward() output dict as 'regime_logits_early'.
        loss.py adds:  lambda_early * CE(regime_logits_early, regime_labels)

        This gives early_regime_head a direct gradient signal — the four
        parameters (2 Linear layers) that were previously grad-dead now train.

        Parameters
        ----------
        H_tcn, H_attn, H_lstm : Tensor (B, T, d_model)

        Returns
        -------
        logits_early : Tensor (B, n_regimes) — NOT detached, in computation graph
        """
        return self._pool_and_run_early_head(H_tcn, H_attn, H_lstm)

    def _pool_and_run_early_head(
        self,
        H_tcn: torch.Tensor,
        H_attn: torch.Tensor,
        H_lstm: torch.Tensor,
    ) -> torch.Tensor:
        """Shared computation: mean-pool encoders → early_regime_head logits.

        Called by both get_early_regime_probs() (detaches output) and
        get_early_regime_logits() (keeps output in graph).
        Runs the MLP only once per forward pass when both are needed —
        hybrid_model.py calls get_early_regime_logits() and derives
        the detached probs from it directly (see hybrid_model.py Stage 3).
        """
        h_pool = (
            H_tcn.mean(dim=1) +
            H_attn.mean(dim=1) +
            H_lstm.mean(dim=1)
        ) / 3.0                                          # (B, d_model)
        return self.early_regime_head(h_pool)            # (B, n_regimes)

    def extra_repr(self) -> str:
        return (
            f"n_encoders={self.n_encoders}, n_regimes={self.n_regimes}, "
            f"temperature={self.temperature}, "
            f"params={sum(p.numel() for p in self.parameters()):,}"
        )