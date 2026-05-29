"""Feature Dependency Graph Neural Network (FeatureGNN) — U3 upgrade.

Motivation
----------
The 12 input features are NOT statistically independent channels. They encode
strong structural dependencies rooted in financial mathematics:

  OHLC constraints:   High ≥ max(Open, Close), Low ≤ min(Open, Close)
  MACD derivation:    MACD = EMA12(C) - EMA26(C)
                      Signal = EMA9(MACD) → Histogram = MACD - Signal
  ATR derivation:     ATR_t = EWM(max(H-L, |H-C_{t-1}|, |L-C_{t-1}|))
  OBV derivation:     OBV_t = OBV_{t-1} + sign(ΔClose) * Volume
  RSI derivation:     RSI = 100 - 100/(1 + RS), RS = avg_gain/avg_loss (Close)

When these 12 features are projected as independent flat channels (as in the
pre-U3 pipeline), the model must learn these structural relationships from
scratch during gradient descent — a wasted capacity budget. A Graph
Convolutional Network (GCN) over features makes these relationships explicit
and learnable from a warm, domain-informed starting point.

Architecture
------------
The module is a single GCN layer with a LEARNED adjacency matrix A_raw:

  1. Symmetrisation:    A = (A_raw + A_raw^T) / 2
                        — ensures undirected edges; A_raw is (n_feat, n_feat)
  2. Diagonal zeroing:  A = A ⊙ (1 − I)
                        — no self-loops; information flows only between features
  3. Degree normalise:  A_norm = D^{−1/2} A D^{−1/2}
                        — standard spectral GCN normalisation (Kipf & Welling 2017)
                        — prevents high-degree nodes from dominating
  4. Aggregation:       H_agg = X @ A_norm        (B, T, F) @ (F, F) → (B, T, F)
                        — row-vector form: H_agg[b,t,i] = Σ_j X[b,t,j] * A_norm[j,i]
                        — with symmetric A_norm this equals A_norm[i,j] aggregation
  5. Transform:         H = W(H_agg)              via Linear(F, F)
  6. Activation:        H = ReLU(H)
  7. Residual:          output = H + X             identity shortcut

Why row-vector convention? PyTorch matmul broadcasts (B, T, F) @ (F, F) → (B,
T, F) natively, allowing the entire (B, T, F) tensor to be processed in a
single BLAS call without any transpose or reshape. For symmetric A_norm the
row and column conventions are equivalent.

Residual connection (identity shortcut)
---------------------------------------
Critical for two reasons:
  1. At initialisation: W.weight=0, W.bias=0 → W(anything) = 0 → ReLU(0) = 0
     → output = 0 + X = X.  The module is a strict no-op at init regardless
     of A_raw values.  The rest of the pipeline trains as normal for early epochs
     before the GCN learns to contribute.
  2. Training stability: even if A_norm contains numerical noise, the gradient
     path through the residual ensures X always flows to the next layer.

Domain-knowledge initialisation
---------------------------------
A_raw is initialised to 0 everywhere EXCEPT known-related pairs, which are set
to 0.5. This is large enough for the model to inherit domain structure on the
first forward pass, but small enough not to dominate the learned signal.

The model is free to overwrite these initialisations during training via normal
gradient descent. There is no hard constraint that keeps domain edges stronger
than learned edges — the initialisation is a warm start, not a hard prior.

Known edges (symmetric, both directions set in A_raw before symmetrisation):
  OHLC group   : (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)  — H≥max(O,C), L≤min(O,C)
  MACD group   : (6,7),(6,8),(7,8)                     — Signal,Hist derived from MACD
  Volume/OBV   : (4,11)                                 — OBV = f(ΔClose, Volume)
  ATR–OHLC     : (10,1),(10,2),(10,3)                  — ATR = f(H,L,C)
  RSI–Close    : (5,3)                                  — RSI = f(Close returns)

Feature index map
-----------------
  0: Open_logret    1: High_logret   2: Low_logret    3: Close_logret
  4: Volume_log     5: rsi_14        6: macd          7: macd_signal
  8: macd_hist      9: bb_pct        10: atr_14       11: obv

Reference
---------
Kipf, T. N. & Welling, M. (2017). Semi-Supervised Classification with Graph
Convolutional Networks. ICLR 2017.  arXiv:1609.02907
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Domain-knowledge edge list
# ---------------------------------------------------------------------------
# Each entry (i, j) means feature i and feature j are structurally related.
# Indices follow the canonical 12-feature ordering (see module docstring).
# These initialise A_raw[i, j] = A_raw[j, i] = 0.5 before training.
# All other pairs start at 0.0.

_DOMAIN_EDGES: List[Tuple[int, int]] = [
    # OHLC group: Hard constraint H ≥ max(O,C), L ≤ min(O,C).
    # All six pairwise edges capture the complete inter-dependence.
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3),
    (2, 3),
    # MACD group: Signal = EMA9(MACD), Hist = MACD − Signal.
    # macd_signal and macd_hist are both derived from macd (feature 6).
    (6, 7), (6, 8), (7, 8),
    # Volume / OBV: OBV_t = OBV_{t-1} + sign(ΔClose) * Volume.
    (4, 11),
    # ATR–OHLC: ATR = EWM(true range); true range = f(H, L, C).
    (10, 1), (10, 2), (10, 3),
    # RSI–Close: RSI computed entirely from Close return series.
    (5, 3),
]

# Maximum feature index referenced in _DOMAIN_EDGES.
# Used to warn if n_feat < 12 (some domain edges would be out of range).
_DOMAIN_MAX_INDEX: int = max(max(i, j) for i, j in _DOMAIN_EDGES)


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------

@dataclass
class FeatureGraphConfig:
    """Configuration for the FeatureGNN module.

    Attributes
    ----------
    n_feat : int
        Number of input features (= ModelConfig.n_feat_in).  Domain edges are
        only applied for feature indices ≤ 11; extra features (if n_feat > 12)
        participate in the GCN but start with no domain-knowledge edges.
    dropout : float
        Dropout rate applied to the GCN output H before the residual add.
        0.1 is a conservative default; set to 0.0 for deterministic tests.
    """
    n_feat: int = 12
    dropout: float = 0.1


# ---------------------------------------------------------------------------
# FeatureGNN module
# ---------------------------------------------------------------------------

class FeatureGNN(nn.Module):
    """Single-layer GCN over the feature dependency graph.

    Treats the n_feat input features as nodes in an undirected graph and
    learns to enrich each feature's representation by aggregating information
    from its structurally related neighbours.

    Input / output shapes are identical: (B, T, n_feat).  The rest of the
    pipeline (input_proj, encoders, fusion, heads) is unchanged.

    Parameters
    ----------
    config : FeatureGraphConfig

    Key attributes
    --------------
    A_raw : nn.Parameter  (n_feat, n_feat)
        Learnable raw adjacency weights.  Symmetrised and diagonal-zeroed
        before every forward pass to ensure a valid undirected graph.
        Initialised with 0.5 on domain-knowledge edges, 0.0 elsewhere.
    W : nn.Linear(n_feat, n_feat)
        Feature transformation matrix.  Zero-initialised so the module is a
        strict no-op at the start of training (residual guarantee).
    _no_self_loop_mask : buffer  (n_feat, n_feat)
        Fixed mask = 1 − I.  Applied after symmetrisation to enforce
        no self-loops.  Registered as a buffer so it moves to the correct
        device automatically with .to(device).

    Example
    -------
    >>> cfg = FeatureGraphConfig(n_feat=12, dropout=0.0)
    >>> gnn = FeatureGNN(cfg)
    >>> x = torch.randn(8, 128, 12)     # (B=8, T=128, F=12)
    >>> out = gnn(x)
    >>> out.shape
    torch.Size([8, 128, 12])
    >>> torch.allclose(out, x, atol=1e-5)   # near-identity at init
    True
    """

    def __init__(self, config: FeatureGraphConfig):
        super().__init__()
        self.config = config
        self.n_feat = config.n_feat

        if self.n_feat <= _DOMAIN_MAX_INDEX:
            import warnings
            warnings.warn(
                f"FeatureGNN: n_feat={self.n_feat} but domain edges reference "
                f"feature index {_DOMAIN_MAX_INDEX}. Domain edges for out-of-range "
                f"indices will be silently ignored.",
                UserWarning,
                stacklevel=2,
            )

        # --- Learnable adjacency matrix ---
        # A_raw: (n_feat, n_feat) — unconstrained; symmetrised + diagonal-zeroed
        # in _get_normalized_adj() before every forward pass.
        # We keep the full matrix (not just upper-triangular) because:
        #   (a) gradient flow is symmetric after A = (A_raw + A_raw^T)/2
        #   (b) the optimiser can independently move A_raw[i,j] and A_raw[j,i]
        #       before they are averaged, which gives more expressive gradients
        #       than constraining to upper-triangular.
        self.A_raw = nn.Parameter(torch.zeros(config.n_feat, config.n_feat))

        # Fixed mask applied after symmetrisation to zero the diagonal.
        # Registered as a buffer: moves to the correct device automatically.
        self.register_buffer(
            '_no_self_loop_mask',
            torch.ones(config.n_feat, config.n_feat)
            - torch.eye(config.n_feat),
        )

        # --- Feature transformation W ---
        # Linear(n_feat, n_feat): same in/out dimension.
        # Zero-init: W(anything) = 0 at init → ReLU(0) = 0 → output = 0 + X = X.
        self.W = nn.Linear(config.n_feat, config.n_feat, bias=True)

        # --- Dropout on GCN branch before residual add ---
        self.dropout = nn.Dropout(config.dropout)

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        """Warm-start A_raw with domain knowledge; zero-init W for no-op start.

        Design rationale:
        - Setting domain-related pairs in A_raw to 0.5 gives the GCN a head start:
          on the very first forward pass it already aggregates financially
          meaningful neighbours.  The learned signal is thus a refinement of
          domain structure, not a search from scratch.
        - 0.5 (not 1.0) because after symmetrisation and degree normalisation
          the effective weight per edge is substantially smaller.  0.5 is large
          enough to be non-trivial but not so large that it overwhelms
          unrelated-feature pairs (which start at 0.0).
        - W is zero-initialised so the module is a strict identity at init
          (regardless of A_raw), following the same philosophy as the
          alpha=0 initialisation in CrossEncoderAttention and the proj=0
          initialisation in VolatilityMemory.
        """
        with torch.no_grad():
            for i, j in _DOMAIN_EDGES:
                if i < self.n_feat and j < self.n_feat:
                    self.A_raw[i, j] = 0.5
                    self.A_raw[j, i] = 0.5   # explicit symmetry at init

        nn.init.zeros_(self.W.weight)
        nn.init.zeros_(self.W.bias)

    # ------------------------------------------------------------------
    # Adjacency normalisation
    # ------------------------------------------------------------------

    def _get_normalized_adj(self) -> torch.Tensor:
        """Compute the symmetric, zero-diagonal, degree-normalised adjacency.

        Steps:
          1. Symmetrise:    A = (A_raw + A_raw^T) / 2
          2. Zero diagonal: A = A ⊙ mask        where mask = 1 − I
          3. Degree:        D[i,i] = Σ_j A[i,j]
          4. Normalise:     A_norm = D^{−1/2} A D^{−1/2}

        Degree normalisation (Kipf & Welling 2017) prevents high-degree nodes
        from dominating the aggregation.  Without it, Close_logret (connected
        to Open, High, Low, RSI, ATR, OBV) would have outsized influence.

        Isolated nodes (degree=0 after zeroing) receive a normaliser of 0
        (not inf) — they contribute nothing to neighbours' aggregations but
        still receive identity treatment via the residual connection.

        Returns
        -------
        A_norm : Tensor (n_feat, n_feat)  — symmetric, zero diagonal
        """
        # Step 1: symmetrize
        A = (self.A_raw + self.A_raw.t()) / 2.0             # (F, F)

        # Step 2: zero diagonal (no self-loops)
        A = A * self._no_self_loop_mask                      # (F, F)

        # Step 3: degree vector
        deg = A.sum(dim=1)                                   # (F,)

        # Step 4: degree-normalise — handle isolated nodes (deg=0) safely.
        #
        # WHY NOT torch.where(deg > 0, deg.pow(-0.5), zeros)?
        # torch.where computes gradients for BOTH branches (even the masked-out
        # one) before selecting, so for any isolated node i where deg[i]=0:
        #   d(deg.pow(-0.5)[i])/d(deg[i]) = -0.5 * 0^{-1.5} = -inf
        #   grad_out[i] for the where = 0  (masked by condition)
        #   combined: 0 * (-inf) = NaN  (IEEE 754)
        # On CUDA this NaN propagates; on MPS it is silently flushed to 0,
        # making the *entire* A_raw.grad tensor zero — the adjacency cannot
        # learn. To fix this cleanly:
        #   1. clamp deg to ≥ 1e-8 so pow(-0.5) has finite gradient everywhere
        #   2. zero out isolated-node entries with a DETACHED boolean mask,
        #      stopping gradient flow through the condition itself.
        # For connected nodes: gradient is -0.5*(deg+eps)^{-1.5} ≈ -0.5*deg^{-1.5}
        # (eps=1e-8 is negligible for any realistic edge weight).
        # For isolated nodes: grad is zeroed by the detached mask — no NaN path.
        connected = (deg > 0).to(A.dtype).detach()          # 1 if connected, 0 if isolated
        deg_safe   = deg.clamp(min=1e-8)                     # finite pow(-0.5) for all i
        deg_inv_sqrt = deg_safe.pow(-0.5) * connected        # (F,)

        # D^{−1/2} A D^{−1/2} via diagonal broadcasting
        # (F, F) = (F,1) * (F, F) * (1, F)
        A_norm = deg_inv_sqrt.unsqueeze(1) * A * deg_inv_sqrt.unsqueeze(0)

        return A_norm                                        # (F, F)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one GCN layer with residual connection.

        GCN formula (row-vector convention):
            H_agg  = X @ A_norm        (B, T, F) @ (F, F) → (B, T, F)
            H      = ReLU(W(H_agg))    W is Linear(F, F)
            output = dropout(H) + X    residual shortcut

        Row-vector choice:  PyTorch broadcasts (B, T, F) @ (F, F) natively
        in a single BLAS call.  For symmetric A_norm the row and column forms
        are equivalent:  X @ A_norm = (A_norm @ X^T)^T.

        Parameters
        ----------
        x : Tensor (B, T, n_feat)

        Returns
        -------
        Tensor (B, T, n_feat)   — enriched feature representation
        """
        # Get normalised adjacency (recomputed from A_raw each call so that
        # gradients flow through A_raw correctly)
        A_norm = self._get_normalized_adj()                  # (F, F)

        # Aggregate neighbour information
        # (B, T, F) @ (F, F) → (B, T, F)
        h_agg = x @ A_norm

        # Linear transform + non-linearity
        h = F.relu(self.W(h_agg))                            # (B, T, F)

        # Dropout on the GCN branch
        h = self.dropout(h)

        # Residual: at init W=0 → h=0 → output = x  (strict identity)
        return h + x

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_adjacency(self) -> torch.Tensor:
        """Return the current symmetric, zero-diagonal adjacency matrix.

        Useful for XAI / visualisation of learned feature relationships.
        Returns a detached copy so downstream code cannot accidentally
        modify the parameter.

        Returns
        -------
        A : Tensor (n_feat, n_feat)
        """
        with torch.no_grad():
            A = (self.A_raw + self.A_raw.t()) / 2.0
            A = A * self._no_self_loop_mask
        return A.detach().clone()

    def extra_repr(self) -> str:
        n_domain = sum(
            1 for i, j in _DOMAIN_EDGES
            if i < self.n_feat and j < self.n_feat
        )
        return (
            f"n_feat={self.n_feat}, "
            f"domain_edges={n_domain}, "
            f"dropout={self.config.dropout}, "
            f"params={sum(p.numel() for p in self.parameters()):,}"
        )
