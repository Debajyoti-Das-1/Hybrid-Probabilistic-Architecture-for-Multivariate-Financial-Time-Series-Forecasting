"""Conformal Prediction — distribution-free coverage guarantee.

Split conformal prediction provides marginal coverage of (1-α) regardless
of distributional assumptions. This is a key comparison point against
the raw Student-t CI for the thesis.

Protocol:
1. Fit on calibration set (part of validation, ~20%):
   - Compute nonconformity scores: s_i = |y_i - μ_i| / σ_i
   - Store sorted scores
2. Predict on test:
   - Quantile q = ceil((1-α)(1 + 1/n_cal)) quantile of calibration scores
   - Adjusted CI: [μ - q·σ, μ + q·σ]
"""
from __future__ import annotations

import numpy as np


class ConformalPredictor:
    """Split conformal prediction for distribution-free coverage."""

    def __init__(self):
        self.calibration_scores: np.ndarray | None = None
        self.is_fitted: bool = False

    def fit(
        self,
        y_true: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
    ) -> "ConformalPredictor":
        """Fit on calibration set.

        Parameters
        ----------
        y_true : (N, k, 4) — actual values
        mu : (N, k, 4) — predicted locations
        sigma : (N, k, 4) — predicted scales

        Computes nonconformity scores and stores them sorted.
        """
        # Normalized residuals
        sigma_safe = np.clip(sigma, 1e-6, None)
        scores = np.abs(y_true - mu) / sigma_safe  # (N, k, 4)

        # Flatten and sort
        self.calibration_scores = np.sort(scores.reshape(-1))
        self.is_fitted = True
        return self

    def predict(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        alpha: float = 0.1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute conformal-adjusted CI.

        Parameters
        ----------
        mu : (N, k, 4) — predicted locations
        sigma : (N, k, 4) — predicted scales
        alpha : float — significance level (0.1 → 90% CI)

        Returns
        -------
        lower, upper : (N, k, 4) — adjusted confidence intervals
        """
        assert self.is_fitted, "Must call .fit() first"

        n_cal = len(self.calibration_scores)
        # Quantile index (finite-sample correction)
        q_idx = int(np.ceil((1 - alpha) * (1 + 1 / n_cal) * n_cal)) - 1
        q_idx = min(q_idx, n_cal - 1)
        q = self.calibration_scores[q_idx]

        sigma_safe = np.clip(sigma, 1e-6, None)
        lower = mu - q * sigma_safe
        upper = mu + q * sigma_safe

        return lower, upper

    def evaluate_coverage(
        self,
        y_true: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> dict:
        """Evaluate conformal prediction coverage.

        Returns dict with coverage, mean width, and comparison info.
        """
        yt = y_true.reshape(-1)
        yl = lower.reshape(-1)
        yu = upper.reshape(-1)

        covered = (yt >= yl) & (yt <= yu)

        return {
            "coverage": float(covered.mean()),
            "mean_width": float(np.mean(yu - yl)),
            "n_samples": len(yt),
        }