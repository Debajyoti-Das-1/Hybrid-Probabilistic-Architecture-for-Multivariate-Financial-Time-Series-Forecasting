"""Evaluation Metrics — all computed in denormalized log-return space.

Point metrics: MSE, MAE, MAPE, R², Direction Accuracy
Probabilistic metrics (Tier 2+): Coverage, Interval Width, CRPS
Per-step breakdown for multi-horizon analysis.

All operate on numpy arrays for compatibility with calibration libraries.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lower: Optional[np.ndarray] = None,
    y_upper: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute all evaluation metrics.

    Parameters
    ----------
    y_true : (N, k, 4) — actual OHLC log-returns
    y_pred : (N, k, 4) — predicted OHLC log-returns
    y_lower, y_upper : (N, k, 4) — CI bounds (Tier 2+, optional)

    Returns
    -------
    dict with metric names and values.
    """
    metrics = {}

    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)

    # --- Point Metrics ---
    metrics["mse"] = float(np.mean((yt - yp) ** 2))
    metrics["mae"] = float(np.mean(np.abs(yt - yp)))

    # MAPE — skip if any y_true is exactly 0
    nonzero = np.abs(yt) > 1e-10
    if nonzero.sum() > 0:
        metrics["mape"] = float(
            np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero]))
        )
    else:
        metrics["mape"] = float("nan")

    # R²
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    metrics["r2"] = float(1 - ss_res / (ss_tot + 1e-10))

    # Direction Accuracy — % correct up/down sign predictions
    dir_correct = np.sign(y_true) == np.sign(y_pred)
    metrics["dir_acc"] = float(dir_correct.mean())

    # --- Per-Step Metrics ---
    k = y_true.shape[1]
    for step in range(k):
        yt_s = y_true[:, step, :].reshape(-1)
        yp_s = y_pred[:, step, :].reshape(-1)
        metrics[f"mse_step{step+1}"] = float(np.mean((yt_s - yp_s) ** 2))
        metrics[f"mae_step{step+1}"] = float(np.mean(np.abs(yt_s - yp_s)))

    # --- Probabilistic Metrics (if CI provided) ---
    if y_lower is not None and y_upper is not None:
        yl = y_lower.reshape(-1)
        yu = y_upper.reshape(-1)

        # Coverage: % of actuals within CI
        covered = (yt >= yl) & (yt <= yu)
        metrics["coverage_90"] = float(covered.mean())

        # Interval width
        metrics["interval_width"] = float(np.mean(yu - yl))

        # CRPS
        try:
            import properscoring as ps
            crps_vals = ps.crps_ensemble(yt, yp.reshape(-1, 1))
            metrics["crps"] = float(np.mean(crps_vals))
        except ImportError:
            metrics["crps"] = metrics["mae"]  # Fallback approximation

    return metrics


def compute_per_regime_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regime_labels: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Compute metrics separately for each regime.

    regime_labels: (N, 3) soft labels — uses argmax for hard assignment.
    Returns: {'bull': {...}, 'bear': {...}, 'sideways': {...}}
    """
    regime_names = ["bull", "bear", "sideways"]
    hard_labels = np.argmax(regime_labels, axis=1)

    results = {}
    for idx, name in enumerate(regime_names):
        mask = hard_labels == idx
        if mask.sum() == 0:
            results[name] = {"n_samples": 0}
            continue
        results[name] = compute_all_metrics(y_true[mask], y_pred[mask])
        results[name]["n_samples"] = int(mask.sum())

    return results