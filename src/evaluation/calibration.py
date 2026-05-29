"""Calibration Evaluation — predicted vs observed quantiles.

If the model says "90% CI", do 90% of actuals fall inside?
Computes calibration across multiple confidence levels.
Results feed into publication-ready reliability diagrams.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def compute_calibration(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: np.ndarray,
    alphas: Optional[list[float]] = None,
) -> dict:
    """Compute calibration across multiple confidence levels.

    Parameters
    ----------
    y_true : (N, k, 4)
    mu, sigma, nu : (N, k, 4) — Student-t parameters
    alphas : list of significance levels (e.g., [0.1, 0.2, ..., 0.9])

    Returns
    -------
    dict with 'nominal', 'observed', 'calibration_error'.
    """
    from scipy.stats import t as t_dist

    if alphas is None:
        alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    yt = y_true.reshape(-1)
    mu_flat = mu.reshape(-1)
    sigma_flat = sigma.reshape(-1).clip(min=1e-6)
    nu_flat = nu.reshape(-1).clip(min=2.01, max=100.0)

    nominal = []
    observed = []

    for alpha in alphas:
        conf = 1 - alpha
        lower = t_dist.ppf(alpha / 2, df=nu_flat, loc=mu_flat, scale=sigma_flat)
        upper = t_dist.ppf(1 - alpha / 2, df=nu_flat, loc=mu_flat, scale=sigma_flat)

        coverage = ((yt >= lower) & (yt <= upper)).mean()
        nominal.append(conf)
        observed.append(float(coverage))

    calibration_error = np.mean(np.abs(np.array(nominal) - np.array(observed)))

    return {
        "nominal": nominal,
        "observed": observed,
        "calibration_error": float(calibration_error),
    }