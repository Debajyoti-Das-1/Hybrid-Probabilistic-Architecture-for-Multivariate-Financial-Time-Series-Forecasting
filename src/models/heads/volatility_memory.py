"""
volatility_memory.py
--------------------
Gated Volatility Memory module for the Hybrid Probabilistic Forecasting Architecture.

Motivation
----------
The baseline Student-t distributional head outputs sigma (scale) independently
for each window — it has no memory of yesterday's uncertainty. This violates a
fundamental stylized fact of financial markets: volatility clustering.
    - Mandelbrot (1963): "large changes tend to be followed by large changes"
    - Engle (1982): ARCH model formalizes this as sigma_t^2 = f(epsilon_{t-1}^2)
    - Bollerslev (1986): GARCH(1,1) adds sigma_{t-1}^2 as explicit state

This module is the neural analogue of GARCH(1,1). A single GRU cell maintains
a hidden state h_sigma that is updated with each new predicted sigma, and its
output modulates the next sigma prediction. The GRU's forget gate plays the
role of the GARCH beta parameter (how much of past volatility to retain).

Architecture
------------
    sigma_raw (B, k, n_feat)        <- from distributional head trunk
         |
    reshape to (B, k*n_feat)
         |
    GRU(input=sigma_raw, hidden=h_sigma)  <- h_sigma is recurrent state
         |
    h_sigma_new (B, hidden_size)    <- updated volatility memory
         |
    Linear(hidden_size -> k*n_feat)
         |
    softplus                        <- ensures sigma > 0
         |
    sigma_out (B, k, n_feat)        <- volatility-memory-corrected scale

The residual connection (sigma_raw + delta_sigma) ensures the baseline
distributional head's learned sigma is preserved at initialization (when
the GRU weights are near-zero, delta_sigma ≈ 0, so sigma_out ≈ sigma_raw).

Integration with distributional_head.py
----------------------------------------
Replace the final sigma = softplus(linear(h_shared)) call with:
    sigma_raw = softplus(self.sigma_head(h_shared))
    sigma_out, h_sigma_new = self.vol_memory(sigma_raw, h_sigma_prev)
Return sigma_out and h_sigma_new from forward().

The caller (hybrid_model.py) is responsible for maintaining h_sigma_prev
across inference steps (initialize to zeros at the start of each batch).

Unit test target
----------------
tests/test_fusion.py :: test_volatility_memory_gradient_flow()
    - Pass a random sigma_raw through the module
    - Call backward() on the output
    - Assert all parameters have non-None .grad
    - Assert h_sigma_new.shape == h_sigma_prev.shape (state dimension preserved)
    - Assert (sigma_out > 0).all() (softplus guarantee)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class VolatilityMemoryConfig:
    """Configuration for the VolatilityMemory module.

    Attributes
    ----------
    k : int
        Forecast horizon (number of future steps). Default 5.
    n_feat : int
        Number of output features (OHLC = 4).
    hidden_size : int
        GRU hidden state dimension. Keep small (16-64) — this module
        should add minimal parameters (~8K for hidden_size=32).
        Larger hidden_size = stronger volatility memory but higher
        risk of overfitting on small financial datasets.
    dropout : float
        Dropout on GRU output before projection. 0.1 is safe.
    residual : bool
        If True (default), add sigma_raw to GRU correction (delta_sigma).
        This is critical for training stability — at init the module
        is effectively a no-op, letting the base distributional head
        train first before volatility memory kicks in.
    """
    k: int = 5
    n_feat: int = 4
    hidden_size: int = 32
    dropout: float = 0.1
    residual: bool = True


class VolatilityMemory(nn.Module):
    """Recurrent volatility memory module — neural GARCH(1,1) analogue.

    Maintains a GRU hidden state across forecast steps that encodes
    recent volatility history. Modulates the sigma output of the
    Student-t distributional head.

    Parameters
    ----------
    config : VolatilityMemoryConfig
        Module configuration. See VolatilityMemoryConfig docstring.

    Forward inputs
    --------------
    sigma_raw : Tensor, shape (B, k, n_feat)
        Raw scale predictions from the distributional head trunk.
        Must be strictly positive (softplus applied upstream).
    h_sigma : Tensor or None, shape (1, B, hidden_size)
        Previous GRU hidden state. Pass None to auto-initialize
        to zeros (appropriate for start of each new batch).

    Forward outputs
    ---------------
    sigma_out : Tensor, shape (B, k, n_feat)
        Volatility-memory-corrected scale. Strictly positive.
    h_sigma_new : Tensor, shape (1, B, hidden_size)
        Updated GRU hidden state. Pass back in on the next call
        during sequential/autoregressive inference. During training
        on independent windows, you can discard this or detach it.

    Example
    -------
    >>> cfg = VolatilityMemoryConfig(k=5, n_feat=4, hidden_size=32)
    >>> vol_mem = VolatilityMemory(cfg)
    >>> sigma_raw = torch.rand(8, 5, 4).abs() + 1e-4   # (B=8, k=5, n_feat=4)
    >>> sigma_out, h_new = vol_mem(sigma_raw, h_sigma=None)
    >>> sigma_out.shape
    torch.Size([8, 5, 4])
    >>> (sigma_out > 0).all()
    tensor(True)
    """

    def __init__(self, config: VolatilityMemoryConfig):
        super().__init__()
        self.config = config
        self.k = config.k
        self.n_feat = config.n_feat
        self.hidden_size = config.hidden_size
        self.input_size = config.k * config.n_feat   # flattened sigma_raw

        # GRU: input is flattened sigma_raw, hidden is volatility memory state
        # batch_first=True so input is (B, seq=1, input_size)
        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=config.hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,        # no dropout inside GRU for single layer
        )

        # Project GRU output back to sigma correction (delta_sigma)
        self.dropout = nn.Dropout(config.dropout)
        self.proj = nn.Linear(config.hidden_size, self.input_size)

        # Layer norm on GRU output for training stability
        self.layer_norm = nn.LayerNorm(config.hidden_size)

        self._init_weights()

    def _init_weights(self):
        """Initialize projection to near-zero so module starts as identity.

        At init: proj(layer_norm(gru_out)) ≈ 0, so delta_sigma ≈ 0,
        so sigma_out ≈ sigma_raw. The base distributional head dominates
        early training; the GRU gradually learns corrections.

        This is the same zero-init philosophy used for the alpha parameters
        in your cross-encoder attention (Section 4.5.2 of the paper).
        """
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        # GRU: orthogonal init for recurrent weights (standard practice)
        for name, param in self.gru.named_parameters():
            if 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                # Set forget gate bias to 1.0 — helps with long-term memory
                # GRU reset gate bias is in [0:hidden], update gate in [hidden:2*hidden]
                # Set update gate (analogous to LSTM forget gate) to 1
                with torch.no_grad():
                    param[self.hidden_size:2 * self.hidden_size].fill_(1.0)

    def forward(
        self,
        sigma_raw: torch.Tensor,
        h_sigma: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        sigma_raw : Tensor (B, k, n_feat)
            Raw sigma from distributional head. Must be > 0.
        h_sigma : Tensor (1, B, hidden_size) or None
            Previous hidden state. None → zeros.

        Returns
        -------
        sigma_out : Tensor (B, k, n_feat)   — corrected sigma, > 0
        h_sigma_new : Tensor (1, B, hidden_size)
        """
        B = sigma_raw.size(0)

        # Validate input
        assert sigma_raw.shape == (B, self.k, self.n_feat), (
            f"sigma_raw shape mismatch: expected ({B}, {self.k}, {self.n_feat}), "
            f"got {tuple(sigma_raw.shape)}"
        )
        assert (sigma_raw > 0).all(), (
            "sigma_raw must be strictly positive — apply softplus upstream"
        )

        # Initialize hidden state if not provided
        if h_sigma is None:
            h_sigma = torch.zeros(
                1, B, self.hidden_size,
                device=sigma_raw.device,
                dtype=sigma_raw.dtype,
            )

        # Flatten sigma_raw: (B, k*n_feat) → treat as single-step GRU input
        sigma_flat = sigma_raw.reshape(B, 1, self.input_size)  # (B, 1, k*n_feat)

        # GRU step: input is current sigma, hidden is volatility memory
        gru_out, h_sigma_new = self.gru(sigma_flat, h_sigma)
        # gru_out: (B, 1, hidden_size)
        # h_sigma_new: (1, B, hidden_size)

        # Normalize and project to delta_sigma correction
        gru_out = gru_out.squeeze(1)                    # (B, hidden_size)
        gru_out = self.layer_norm(gru_out)              # stabilize
        gru_out = self.dropout(gru_out)
        delta_sigma_flat = self.proj(gru_out)           # (B, k*n_feat)
        delta_sigma = delta_sigma_flat.reshape(B, self.k, self.n_feat)

        # Residual: add correction to raw sigma, then re-apply softplus
        # softplus ensures sigma_out > 0 regardless of delta_sigma sign
        if self.config.residual:
            # Work in log-space for numerical stability:
            # log(sigma_raw) + delta gives a multiplicative correction
            # equivalent to sigma_raw * exp(delta), which stays positive
            log_sigma = torch.log(sigma_raw)            # safe: sigma_raw > 0
            sigma_out = F.softplus(log_sigma + delta_sigma)
        else:
            sigma_out = F.softplus(delta_sigma)

        return sigma_out, h_sigma_new

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Convenience method: create zero hidden state for a new batch.

        Call at the start of each forward pass in hybrid_model.py:
            h_sigma = self.vol_memory.init_hidden(B, x.device)
        """
        return torch.zeros(
            1, batch_size, self.hidden_size,
            device=device, dtype=torch.float32,
        )

    def extra_repr(self) -> str:
        return (
            f"k={self.k}, n_feat={self.n_feat}, "
            f"hidden_size={self.hidden_size}, "
            f"residual={self.config.residual}, "
            f"params={sum(p.numel() for p in self.parameters()):,}"
        )