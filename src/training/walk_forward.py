"""Walk-Forward Cross-Validation Engine.

NEVER use standard k-fold for time series — it creates data leakage.

Fold structure (expanding window):
    Fold 1: Train [0 : N],     Val [N : N+V]
    Fold 2: Train [0 : N+V],   Val [N+V : N+2V]
    ...

For each fold:
- Re-initialize model weights from scratch
- Train until early stopping
- Evaluate on validation window
- Record all metrics

The test set is NEVER touched during walk-forward CV.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import OHLCVDataset
from src.models.hybrid_model import HybridForecastModel
from src.training.trainer import Trainer
from src.utils.config import Config

logger = logging.getLogger("hybrid_ts.training.walk_forward")


def walk_forward_cv(
    features: np.ndarray,
    close_logret: np.ndarray,
    config: Config,
    n_folds: int = 5,
    regime_labels: Optional[np.ndarray] = None,
    target_cols: Optional[list[int]] = None,
    device: Optional[torch.device] = None,
    seeds: list[int] = [42, 123, 7],
) -> Dict[str, np.ndarray]:
    """Walk-forward cross-validation.

    Parameters
    ----------
    features : np.ndarray
        (N, n_features) — full preprocessed features (train + val, NOT test).
    close_logret : np.ndarray
        (N,) — close log-returns column.
    config : Config
        Full configuration.
    n_folds : int
        Number of walk-forward folds.
    regime_labels : np.ndarray or None
        (N, 3) — precomputed soft regime labels.
    target_cols : list[int] or None
        Indices of OHLC target columns.
    device : torch.device or None
    seeds : list[int]
        Random seeds (report mean ± std across seeds).

    Returns
    -------
    dict: keys like 'mse', 'nll', etc. Each value is np.ndarray (n_seeds, n_folds).
    """
    if device is None:
        from src.utils.device import get_device
        device = get_device()

    N = len(features)
    V = N // (n_folds + 1)  # Validation window size
    T = config.model.T
    k = config.model.k

    all_results: Dict[str, list] = {
        "mse": [], "nll": [], "regime": [], "total": []
    }

    for seed in seeds:
        seed_results: Dict[str, list] = {
            "mse": [], "nll": [], "regime": [], "total": []
        }

        for fold in range(n_folds):
            train_end = N - (n_folds - fold) * V
            val_start = train_end
            val_end = min(val_start + V, N)

            if train_end < T + k + 50:
                logger.warning(
                    f"Fold {fold+1}: insufficient training data, skipping."
                )
                continue

            logger.info(
                f"Seed {seed} | Fold {fold+1}/{n_folds}: "
                f"Train [0:{train_end}], Val [{val_start}:{val_end}]"
            )

            # Create fold-specific datasets
            train_ds = OHLCVDataset(
                features[:train_end], close_logret[:train_end],
                T=T, k=k,
                regime_labels=(
                    regime_labels[:train_end] if regime_labels is not None else None
                ),
                target_cols=target_cols,
            )
            val_ds = OHLCVDataset(
                features[val_start:val_end], close_logret[val_start:val_end],
                T=T, k=k,
                regime_labels=(
                    regime_labels[val_start:val_end]
                    if regime_labels is not None
                    else None
                ),
                target_cols=target_cols,
            )

            train_dl = DataLoader(
                train_ds, batch_size=config.training.batch_size,
                shuffle=False, drop_last=True,
            )
            val_dl = DataLoader(
                val_ds, batch_size=config.training.batch_size,
                shuffle=False, drop_last=False,
            )

            # Re-initialize model from scratch each fold
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = HybridForecastModel(config.model)

            # Enable Tier 2 heads if configured
            if config.loss.lambda_nll > 0:
                model.enable_distributional_head()
            if config.loss.lambda_regime > 0:
                model.enable_regime_head()

            trainer = Trainer(
                model=model,
                config=config,
                train_loader=train_dl,
                val_loader=val_dl,
                device=device,
                checkpoint_dir=f"outputs/checkpoints/wf_s{seed}_f{fold+1}",
                log_dir=f"outputs/logs/wf_s{seed}_f{fold+1}",
            )

            val_metrics = trainer.train(tier_name=f"wf_s{seed}_f{fold+1}")

            for key in seed_results:
                seed_results[key].append(val_metrics.get(key, 0.0))

        for key in all_results:
            all_results[key].append(seed_results[key])

    # Convert to numpy: (n_seeds, n_folds)
    result_arrays = {}
    for key, vals in all_results.items():
        arr = np.array(vals)
        result_arrays[key] = arr
        logger.info(
            f"Walk-forward {key}: {arr.mean():.6f} ± {arr.std():.6f}"
        )

    return result_arrays