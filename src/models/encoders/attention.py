"""Multi-Head Self-Attention Encoder with Multi-Scale Temporal Patching (U4).

U4 UPGRADE — PatchTST-style temporal patching for the Attention Encoder
=========================================================================
Problem (G5): Per-timestep tokenisation treats each of the T=128 daily
log-returns as a single attention unit.  A single daily return is almost
entirely noise; it carries no meaningful local distributional information
on its own.  Additionally O(T²) = O(16 384) attention complexity is
wasteful: most timestep-pair attention weights are near-zero.

Solution: PatchEmbedding partitions the T-length input into n = T // P
non-overlapping patches of P consecutive timesteps, linearly projects
each patch to a single d_model token, and passes n tokens (instead of T)
through the Transformer.  Complexity drops to O(n²): 64 for P=16 (8×).

Reference: Nie et al., "A Time Series is Worth 64 Words: Long-term
Forecasting with Transformers", ICLR 2023 (PatchTST).

──────────────────────────────────────────────────────────────────────────
Design decisions
──────────────────────────────────────────────────────────────────────────

1. PATCH UPSAMPLING VIA repeat_interleave(P, dim=1)   ← key decision
   The Transformer outputs (B, n_patches, d_model).  The fusion layer
   downstream requires (B, T, d_model) — a non-negotiable contract shared
   with TCNEncoder and BiLSTMEncoder.

   We restore the T-length sequence by repeating each patch token P times
   with repeat_interleave(P, dim=1), so every timestep within a patch
   receives the same patch-level context vector.

   Rationale: Within a P=16 day window the dominant signal is the local
   volatility regime, momentum structure, and distributional shape — all
   shared across the patch.  Fine-grained per-day differences within the
   patch are captured by the TCN (dilated convolutions) and BiLSTM
   (sequential state), so there is no net information loss at the system
   level.  A learned upsampling (e.g. transposed convolution) would add
   parameters and break the interpretability guarantee (each patch ≡ one
   attention unit).  Linear interpolation or zero-insertion would
   introduce artefacts.  repeat_interleave is the simplest, most
   transparent choice that preserves the "one patch = one attention unit"
   semantics while honouring the shape contract.

2. PATCH POSITIONAL ENCODING (learnable, N(0, 0.02))
   A separate nn.Parameter of shape (max_n_patches, d_model) is ADDED to
   the projected patch tokens before the Transformer.  This encodes
   patch-level position within the lookback window.  It is DISTINCT from
   Time2Vec: Time2Vec encodes absolute calendar time on raw timesteps
   (runs in hybrid_model.py before input_proj); patch PE encodes which
   patch slot within the window we are in.  The two encodings are
   complementary and non-redundant.  N(0, 0.02) init follows the
   convention in BERT / PatchTST and keeps the PE small relative to the
   projected token norm at initialisation.

3. CAUSAL MASKING AT PATCH LEVEL
   When patching is active the causal mask is (n_patches × n_patches)
   rather than (T × T).  Patch i cannot attend to patch j > i.  This is
   the correct causal granularity: a 16-day window should not see future
   16-day windows.  Within a patch, causality is maintained by the TCN
   and BiLSTM branches; the Attention encoder provides cross-patch
   (cross-window) context only.

4. BACKWARD COMPATIBILITY
   use_patch_attention=False reproduces the exact pre-U4 per-timestep
   behaviour byte-for-byte.  The PatchEmbedding submodule is not even
   instantiated in this branch.  Set use_patch_attention=False and re-use
   pre-U4 checkpoints without any weight conversion.

5. XAI NOTE
   When patching is active, each layer's attention weights have shape
   (B, n_patches, n_patches) instead of the pre-U4 (B, T, T).  The
   attention_viz.py heatmap code is shape-agnostic (it indexes [sample,
   :, :]) and will display patch-level maps transparently.  Axis labels
   should be updated to "Patch index" rather than "Timestep" when
   attn_w.shape[-1] < T; this is documented for a future viz update.

──────────────────────────────────────────────────────────────────────────
Unchanged from pre-U4
──────────────────────────────────────────────────────────────────────────
- Pre-LayerNorm in AttentionEncoderLayer (more stable than post-LN)
- GELU FFN  (d_model → 4*d_model → d_model)
- Causal lower-triangular mask
- Input / output shape contract  (B, T, d_model) → (B, T, d_model)
- Return value: (output_tensor, list_of_attn_weight_tensors)
"""
from __future__ import annotations

import torch
import torch.nn as nn


# ──────────────────────────────────────────────────────────────────────────
# PatchEmbedding
# ──────────────────────────────────────────────────────────────────────────

class PatchEmbedding(nn.Module):
    """Partition a (B, T, d_model) sequence into non-overlapping patches.

    Each patch of P consecutive timesteps is flattened to a (P * d_model)
    vector and linearly projected to d_model, producing one token per
    patch.  Learnable positional encodings (one per patch slot) are added
    after projection.

    Parameters
    ----------
    d_model     : Embedding dimension (must match AttentionEncoder d_model).
    patch_size  : Number of timesteps per patch (P).  Must divide max_seq_len.
    max_seq_len : Maximum sequence length this module will be called with.
                  Determines the number of positional encoding slots.
                  forward() may be called with T ≤ max_seq_len (pos_enc sliced).

    Forward
    -------
    Input:  (B, T, d_model)   — T must divide evenly by patch_size
    Output: (B, n_patches, d_model)   where n_patches = T // patch_size
    """

    def __init__(self, d_model: int, patch_size: int, max_seq_len: int) -> None:
        super().__init__()
        assert max_seq_len % patch_size == 0, (
            f"max_seq_len={max_seq_len} must be divisible by "
            f"patch_size={patch_size} (remainder {max_seq_len % patch_size})."
        )
        self.d_model = d_model
        self.patch_size = patch_size
        self.max_n_patches = max_seq_len // patch_size

        # Linear projection: flatten P timesteps → one d_model token
        # Input dim is (P * d_model); each patch is a contiguous block of
        # P timestep embeddings concatenated along the feature axis.
        self.proj = nn.Linear(patch_size * d_model, d_model)

        # Learnable patch positional encoding: one vector per patch slot.
        # Shape (max_n_patches, d_model); sliced to [:n_patches] in forward
        # so the same parameter set works for any T ≤ max_seq_len.
        # N(0, 0.02) init: small relative to typical post-projection norms,
        # following the convention in BERT and PatchTST.
        self.pos_enc = nn.Parameter(
            torch.randn(self.max_n_patches, d_model) * 0.02
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, d_model)
        Returns : (B, n_patches, d_model)
        """
        B, T, d = x.shape
        n_patches = T // self.patch_size

        assert n_patches <= self.max_n_patches, (
            f"n_patches={n_patches} exceeds max_n_patches={self.max_n_patches}. "
            f"Increase max_seq_len (currently {self.max_n_patches * self.patch_size}) "
            f"when constructing PatchEmbedding."
        )

        # Step 1: reshape T timesteps into n_patches groups of patch_size
        # (B, T, d) → (B, n_patches, patch_size * d)
        x = x.reshape(B, n_patches, self.patch_size * d)

        # Step 2: linear projection per patch → (B, n_patches, d_model)
        x = self.proj(x)

        # Step 3: add learnable patch positional encoding (slice to n_patches)
        # pos_enc broadcasts over the batch dimension automatically
        x = x + self.pos_enc[:n_patches]

        return x  # (B, n_patches, d_model)

    def extra_repr(self) -> str:
        return (
            f"patch_size={self.patch_size}, "
            f"max_n_patches={self.max_n_patches}, "
            f"proj=Linear({self.patch_size * self.d_model}, {self.d_model})"
        )


# ──────────────────────────────────────────────────────────────────────────
# AttentionEncoderLayer  (unchanged from pre-U4)
# ──────────────────────────────────────────────────────────────────────────

class AttentionEncoderLayer(nn.Module):
    """Single Pre-LN Transformer encoder layer.

    x' = x + Dropout(MultiHeadAttn(LayerNorm(x)))
    x'' = x' + Dropout(FFN(LayerNorm(x')))
    FFN: Linear(d, 4d) → GELU → Dropout → Linear(4d, d)
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, S, d_model)   where S is T (per-timestep) or n_patches (patched)
        attn_mask: (S, S) float tensor with 0 and -inf

        Returns (output, attention_weights)
        """
        # Pre-LN → Self-Attention
        x_norm = self.ln1(x)
        attn_out, attn_weights = self.self_attn(
            x_norm, x_norm, x_norm,
            attn_mask=attn_mask,
            need_weights=True,
            average_attn_weights=True,  # Average across heads
        )
        x = x + self.dropout(attn_out)

        # Pre-LN → FFN
        x = x + self.dropout(self.ffn(self.ln2(x)))

        return x, attn_weights


# ──────────────────────────────────────────────────────────────────────────
# AttentionEncoder  (U4: adds PatchEmbedding path)
# ──────────────────────────────────────────────────────────────────────────

class AttentionEncoder(nn.Module):
    """Multi-Head Self-Attention encoder with causal masking and optional patching.

    Input/output contract (UNCHANGED from pre-U4):
        Input:  (batch, T, d_model)
        Output: (batch, T, d_model),  list of attention weight tensors

    When use_patch_attention=True (default):
        - T timesteps → n_patches = T // patch_size patch tokens
        - Transformer operates on n_patches tokens (causal at patch level)
        - Output upsampled back to T via repeat_interleave(patch_size, dim=1)
        - Attention weights per layer: (batch, n_patches, n_patches)

    When use_patch_attention=False (pre-U4 backward-compat mode):
        - Identical to pre-U4: T tokens fed directly, (T × T) attention
        - Attention weights per layer: (batch, T, T)

    Parameters
    ----------
    d_model              : Embedding dimension.
    n_heads              : Number of attention heads (d_model must be divisible).
    n_layers             : Number of Transformer layers.
    dropout              : Dropout probability for attention + FFN.
    use_patch_attention  : Enable PatchTST-style patching (U4). Default True.
    patch_size           : Timesteps per patch. Supported: 8, 16, 32. Default 16.
    seq_len              : Expected sequence length T. Used to:
                           (a) assert seq_len % patch_size == 0 at __init__,
                           (b) size the patch positional encoding parameter.
                           If forward receives a different T (still divisible
                           by patch_size and ≤ seq_len), it works correctly
                           by slicing the positional encoding.

    XAI note
    --------
    attn_weights[i].shape changes from (B, T, T) to (B, n_patches, n_patches)
    when patching is active.  attention_viz.py's heatmap path is shape-agnostic
    at the numpy level, so existing visualisation code continues to run.  Axis
    labels should be updated to "Patch index" in a future viz pass.
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_patch_attention: bool = True,
        patch_size: int = 16,
        seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_patch_attention = use_patch_attention
        self.patch_size = patch_size

        # ── Patch embedding (only when patching is enabled) ──────────────
        # The assertion here catches misconfiguration at construction time.
        # A runtime assertion in forward() provides a second line of defence
        # for dynamically varying T values.
        if use_patch_attention:
            assert seq_len % patch_size == 0, (
                f"seq_len={seq_len} is not divisible by patch_size={patch_size} "
                f"(remainder {seq_len % patch_size}).  "
                f"For T=128 the valid patch sizes are: "
                f"8 (16 patches), 16 (8 patches), 32 (4 patches)."
            )
            self.patch_embed = PatchEmbedding(d_model, patch_size, seq_len)

        # ── Transformer layers (same structure regardless of patching) ───
        self.layers = nn.ModuleList([
            AttentionEncoderLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        self.final_ln = nn.LayerNorm(d_model)

    # ──────────────────────────────────────────────────────────────────────
    # Static helpers
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _generate_causal_mask(S: int, device: torch.device) -> torch.Tensor:
        """Generate causal (lower-triangular) attention mask of size (S, S).

        Returns 0 where attention is allowed, -inf where it is blocked.
        S may be T (per-timestep mode) or n_patches (patch mode).
        """
        return torch.triu(
            torch.ones(S, S, device=device) * float("-inf"),
            diagonal=1,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────────────────────────────────

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, T, d_model).

        Returns
        -------
        output : torch.Tensor
            Shape (batch, T, d_model).  Shape contract is UNCHANGED from
            pre-U4 regardless of whether patching is active.

        all_attn_weights : list[torch.Tensor]
            One tensor per Transformer layer.
            - Patching enabled:  each tensor is (batch, n_patches, n_patches)
            - Patching disabled: each tensor is (batch, T, T)
        """
        T = x.size(1)
        all_attn_weights: list[torch.Tensor] = []

        if self.use_patch_attention:
            # ── Runtime divisibility guard ─────────────────────────────
            assert T % self.patch_size == 0, (
                f"Input sequence length T={T} is not divisible by "
                f"patch_size={self.patch_size} (remainder {T % self.patch_size}).  "
                f"Pad or crop the input, or choose a compatible patch_size."
            )
            n_patches = T // self.patch_size

            # ── Step 1: patch embedding ────────────────────────────────
            # (B, T, d_model) → (B, n_patches, d_model)
            # Each patch is flattened (P * d_model) and projected to d_model.
            # Learnable patch PE is added inside PatchEmbedding.forward().
            z = self.patch_embed(x)  # (B, n_patches, d_model)

            # ── Step 2: Transformer over patch tokens ─────────────────
            # Causal mask is (n_patches × n_patches): patch i cannot see j > i.
            causal_mask = self._generate_causal_mask(n_patches, x.device)
            for layer in self.layers:
                z, attn_w = layer(z, attn_mask=causal_mask)
                all_attn_weights.append(attn_w)  # (B, n_patches, n_patches)

            z = self.final_ln(z)  # (B, n_patches, d_model)

            # ── Step 3: upsample back to (B, T, d_model) ──────────────
            # repeat_interleave repeats each patch token patch_size times
            # along dim=1, restoring the T-length sequence.
            # All P timesteps within a patch share the same patch-level
            # context vector — this is a deliberate design choice; see
            # module docstring §1 for full justification.
            output = z.repeat_interleave(self.patch_size, dim=1)
            # shape: (B, n_patches * patch_size, d_model) = (B, T, d_model) ✓

        else:
            # ── Pre-U4 per-timestep mode (unchanged code path) ─────────
            causal_mask = self._generate_causal_mask(T, x.device)
            for layer in self.layers:
                x, attn_w = layer(x, attn_mask=causal_mask)
                all_attn_weights.append(attn_w)  # (B, T, T)
            output = self.final_ln(x)

        return output, all_attn_weights

    def extra_repr(self) -> str:
        if self.use_patch_attention:
            n_patches = f"T/{self.patch_size}"
            return (
                f"d_model={self.d_model}, patching=True, "
                f"patch_size={self.patch_size}, n_patches={n_patches}"
            )
        return f"d_model={self.d_model}, patching=False (per-timestep, pre-U4 mode)"
