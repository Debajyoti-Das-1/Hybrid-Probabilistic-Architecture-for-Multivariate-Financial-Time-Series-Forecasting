"""Attention Visualization — extract and plot attention weights.

Three sources of attention-based interpretability:
1. Self-attention maps from the attention encoder — (n_heads, T, T)
2. Cross-encoder gate weights from fusion — (T, 3)
3. Cross-attention weights from Tier 1.5 fusion

Saves publication-ready matplotlib figures with proper labels and colorbars.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def extract_attention_maps(
    model_outputs: Dict[str, any],
) -> Dict[str, np.ndarray]:
    """Extract all attention-related weights from model outputs.

    Returns dict with:
        'self_attn':    list of (T, T) arrays per layer
        'gate_weights': (T, 3) — encoder gating per timestep
    """
    import torch

    result = {}

    # Self-attention maps from the attention encoder
    attn_weights = model_outputs.get("attn_weights", [])
    if attn_weights:
        result["self_attn"] = [
            w.detach().cpu().numpy() if isinstance(w, torch.Tensor) else w
            for w in attn_weights
        ]

    # Gate weights from fusion
    gate = model_outputs.get("gate_weights")
    if gate is not None:
        result["gate_weights"] = (
            gate.detach().cpu().numpy()
            if isinstance(gate, torch.Tensor)
            else gate
        )

    return result


def plot_self_attention(
    attn_maps: list[np.ndarray],
    save_dir: str | Path = "outputs/figures",
    sample_idx: int = 0,
) -> None:
    """Plot self-attention heatmaps for each layer.

    attn_maps: list of (batch, T, T) arrays, one per layer.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    n_layers = len(attn_maps)
    fig, axes = plt.subplots(1, n_layers, figsize=(6 * n_layers, 5))
    if n_layers == 1:
        axes = [axes]

    for i, attn in enumerate(attn_maps):
        # Take one sample
        if attn.ndim == 3:
            a = attn[sample_idx]  # (T, T)
        else:
            a = attn
        sns.heatmap(
            a, ax=axes[i], cmap="viridis", cbar=True,
            xticklabels=False, yticklabels=False,
        )
        axes[i].set_title(f"Self-Attention Layer {i+1}")
        axes[i].set_xlabel("Key position")
        axes[i].set_ylabel("Query position")

    plt.tight_layout()
    plt.savefig(save_dir / "attention_maps_sample.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_gate_weights(
    gate_weights: np.ndarray,
    save_dir: str | Path = "outputs/figures",
    sample_idx: int = 0,
) -> None:
    """Plot encoder gating weights over time.

    gate_weights: (batch, T, 3) or (T, 3).
    """
    import matplotlib.pyplot as plt

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if gate_weights.ndim == 3:
        g = gate_weights[sample_idx]  # (T, 3)
    else:
        g = gate_weights

    T = g.shape[0]
    encoder_names = ["TCN", "Attention", "BiLSTM"]
    colors = ["#2ecc71", "#9b59b6", "#3498db"]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.stackplot(
        range(T), g[:, 0], g[:, 1], g[:, 2],
        labels=encoder_names, colors=colors, alpha=0.8,
    )
    ax.set_xlim(0, T - 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Gate Weight")
    ax.set_title("Encoder Dominance Over Time")
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(
        save_dir / "gate_weights_over_time.png", dpi=150, bbox_inches="tight"
    )
    plt.close()