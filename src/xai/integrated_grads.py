"""Integrated Gradients — feature attribution from scratch.

Attribute predictions to input features via path integral of gradients.
Implemented from scratch (NOT dependent on captum, but can verify against it).

IG(x)_i = (x_i - baseline_i) × ∫₀¹ ∂F/∂x_i(baseline + α·(x - baseline)) dα

Approximated via Riemann sum over n_steps.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    tau: torch.Tensor,
    target_idx: int = 0,
    baseline: Optional[torch.Tensor] = None,
    n_steps: int = 50,
) -> torch.Tensor:
    """Compute integrated gradients for input features.

    Parameters
    ----------
    model : nn.Module
        The hybrid forecast model.
    x : (batch, T, n_feat) — input tensor
    tau : (batch, T) — time indices
    target_idx : int
        Which output feature to attribute (0=Open, 1=High, 2=Low, 3=Close).
    baseline : (batch, T, n_feat) or None
        Reference input. Default: zero tensor.
    n_steps : int
        Number of Riemann sum steps (higher = more accurate, slower).

    Returns
    -------
    attributions : (batch, T, n_feat) — per-feature, per-timestep attribution.
    """
    if baseline is None:
        baseline = torch.zeros_like(x)

    # Ensure model is in eval mode for consistent behavior
    model.eval()

    # Compute scaled inputs along the path
    # alpha goes from 0 (baseline) to 1 (input)
    alphas = torch.linspace(0, 1, n_steps + 1, device=x.device)

    # Accumulate gradients via Riemann sum
    grad_sum = torch.zeros_like(x)

    for alpha in alphas:
        # Interpolated input
        x_interp = baseline + alpha * (x - baseline)
        x_interp = x_interp.detach().requires_grad_(True)

        # Forward pass
        outputs = model(x_interp, tau)

        # Target: mean of point_pred for the specified feature across all steps
        target = outputs["point_pred"][:, :, target_idx].mean()

        # Backward
        model.zero_grad()
        target.backward()

        if x_interp.grad is not None:
            grad_sum += x_interp.grad.detach()

    # Average the gradient accumulation (trapezoidal rule)
    avg_grads = grad_sum / (n_steps + 1)

    # IG = (x - baseline) × avg_grads
    attributions = (x - baseline).detach() * avg_grads

    return attributions


def summarize_attributions(
    attributions: torch.Tensor,
    feature_names: Optional[list[str]] = None,
) -> dict:
    """Summarize attribution map into interpretable results.

    Parameters
    ----------
    attributions : (batch, T, n_feat)
    feature_names : list of feature names

    Returns
    -------
    dict with:
        'time_importance': (T,) — summed across features
        'feature_importance': (n_feat,) — summed across time
        'feature_names': list
    """
    attr_np = attributions.detach().cpu().numpy()

    # Average across batch
    attr_mean = attr_np.mean(axis=0)  # (T, n_feat)

    # L1-normalize for interpretability
    attr_abs = np.abs(attr_mean)

    time_importance = attr_abs.sum(axis=1)  # (T,)
    time_importance = time_importance / (time_importance.sum() + 1e-10)

    feature_importance = attr_abs.sum(axis=0)  # (n_feat,)
    feature_importance = feature_importance / (feature_importance.sum() + 1e-10)

    return {
        "time_importance": time_importance,
        "feature_importance": feature_importance,
        "feature_names": feature_names or [f"feat_{i}" for i in range(attr_np.shape[2])],
        "raw_attributions": attr_mean,
    }


def plot_feature_attributions(
    summary: dict,
    save_dir: str | Path = "outputs/figures",
) -> None:
    """Plot feature importance bar chart and temporal heatmap."""
    import matplotlib.pyplot as plt

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Feature importance bar chart
    names = summary["feature_names"]
    importance = summary["feature_importance"]
    sorted_idx = np.argsort(importance)[::-1]
    axes[0].barh(
        [names[i] for i in sorted_idx],
        importance[sorted_idx],
        color="#3498db",
    )
    axes[0].set_xlabel("Normalized Attribution")
    axes[0].set_title("Feature Importance (Integrated Gradients)")
    axes[0].invert_yaxis()

    # Time importance line plot
    axes[1].plot(summary["time_importance"], color="#e74c3c", linewidth=1.5)
    axes[1].set_xlabel("Timestep")
    axes[1].set_ylabel("Normalized Attribution")
    axes[1].set_title("Temporal Attribution")
    axes[1].fill_between(
        range(len(summary["time_importance"])),
        summary["time_importance"],
        alpha=0.3, color="#e74c3c",
    )

    plt.tight_layout()
    plt.savefig(
        save_dir / "feature_attributions_ig.png", dpi=150, bbox_inches="tight"
    )
    plt.close()