"""Student-t Distributional Head — Tier 2.

Outputs Student-t distribution parameters for each predicted timestep.
Enables calibrated confidence intervals with heavy tails.

Why Student-t over Gaussian:
- Financial returns have fat tails (kurtosis >> 3)
- Gaussian 3σ drastically underestimates extreme move probability
- Student-t has learnable ν controlling tail heaviness
- When ν → ∞, converges to Gaussian; small ν (3-5) gives heavy tails

IMPORTANT safeguards:
- softplus ensures σ > 0 (not exp — avoids gradient explosion)
- ν = 2 + softplus(...) ensures ν > 2 (required for finite variance)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import StudentT


class DistributionalHead(nn.Module):
    """Student-t distributional output for calibrated uncertainty.

    Shared trunk → three parallel heads: μ (location), σ (scale), ν (df)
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
        hidden = d_model // 2

        self.trunk = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.mu_head = nn.Linear(hidden, k * n_feat_out)
        self.sigma_head = nn.Linear(hidden, k * n_feat_out)
        self.nu_head = nn.Linear(hidden, k * n_feat_out)

        self.softplus = nn.Softplus()

    def forward(
        self, h_fused_last: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        h_fused_last: (batch, d_model)

        Returns: mu, sigma, nu — each (batch, k, n_feat_out)
        """
        h = self.trunk(h_fused_last)

        mu = self.mu_head(h).view(-1, self.k, self.n_feat_out)
        sigma = self.softplus(self.sigma_head(h)).view(-1, self.k, self.n_feat_out)
        nu = 2.0 + self.softplus(self.nu_head(h)).view(-1, self.k, self.n_feat_out)

        return mu, sigma, nu

    @staticmethod
    def predict_interval(
        mu: torch.Tensor,
        sigma: torch.Tensor,
        nu: torch.Tensor,
        alpha: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (1-α) confidence interval using Student-t quantiles.

        Returns (lower, upper), each (batch, k, n_feat_out).
        """
        nu_clamped = nu.clamp(min=2.01, max=100.0)
        dist = StudentT(df=nu_clamped, loc=mu, scale=sigma)

        lower = dist.icdf(torch.tensor(alpha / 2.0, device=mu.device))
        upper = dist.icdf(torch.tensor(1.0 - alpha / 2.0, device=mu.device))

        return lower, upper