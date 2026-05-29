"""PyTorch Dataset and DataLoader for windowed financial time-series.

Sliding windows with step=1. Per-window normalization at __getitem__ time.
No data leakage: targets come strictly AFTER the input window.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.data.preprocessing import normalize_window

logger = logging.getLogger("hybrid_ts.data.dataset")


class OHLCVDataset(Dataset):
    """Sliding-window dataset for multivariate financial time-series.

    Parameters
    ----------
    features : np.ndarray
        Shape (N, n_features) — full preprocessed feature matrix.
    close_log_returns : np.ndarray
        Shape (N,) — close log-returns column (for regime labels).
    T : int
        Lookback window size.
    k : int
        Forecast horizon (number of steps ahead to predict).
    regime_labels : np.ndarray or None
        Shape (N, 3) — precomputed soft regime labels.
    target_cols : list[int] or None
        Indices of columns in `features` that correspond to OHLC log-returns
        (the prediction targets). Default: first 4 columns.
    """

    def __init__(
        self,
        features: np.ndarray,
        close_log_returns: np.ndarray,
        T: int = 128,
        k: int = 5,
        regime_labels: Optional[np.ndarray] = None,
        target_cols: Optional[list[int]] = None,
    ):
        self.features = features.astype(np.float32)
        self.close_log_returns = close_log_returns.astype(np.float32)
        self.T = T
        self.k = k
        self.regime_labels = regime_labels
        self.target_cols = target_cols if target_cols is not None else [0, 1, 2, 3]

        # Compute valid window range
        # Input window: [idx, idx+T)
        # Target: [idx+T, idx+T+k) — strictly AFTER input
        self.max_start = len(features) - T - k

        if regime_labels is not None:
            # Exclude windows where regime label is NaN
            valid_regime_end = np.where(~np.isnan(regime_labels[:, 0]))[0]
            if len(valid_regime_end) > 0:
                max_regime = valid_regime_end[-1] - T + 1
                self.max_start = min(self.max_start, max_regime)

        if self.max_start < 0:
            raise ValueError(
                f"Not enough data for T={T}, k={k}. "
                f"Need at least {T + k} rows, got {len(features)}."
            )

        self.n_windows = self.max_start + 1
        logger.info(
            f"Dataset created: {self.n_windows} windows, T={T}, k={k}, "
            f"n_features={features.shape[1]}"
        )

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Return a single windowed sample.

        Returns dict with keys:
            'x'            : (T, n_features) — normalized input window
            'y'            : (k, 4)          — target OHLC log-returns (UN-normalized)
            'tau'          : (T,)            — time indices for Time2Vec [0,1]
            'regime_label' : (3,)            — soft one-hot regime label
            'norm_mean'    : (n_features,)   — window mean for denormalization
            'norm_std'     : (n_features,)   — window std for denormalization
        """
        # --- Input window ---
        x_raw = self.features[idx : idx + self.T]  # (T, n_features)

        # --- Target: next k steps, OHLC log-returns only (UN-normalized) ---
        target_raw = self.features[
            idx + self.T : idx + self.T + self.k,
            self.target_cols,
        ]  # (k, 4)

        # --- Per-window normalization ---
        x_norm, mean, std = normalize_window(x_raw)

        # --- Time indices for Time2Vec — normalized to [0, 1] ---
        tau = np.linspace(0, 1, self.T, dtype=np.float32)

        # --- Regime label (at the end of the input window) ---
        if self.regime_labels is not None:
            regime = self.regime_labels[idx + self.T - 1]
        else:
            regime = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=np.float32)

        return {
            "x": torch.from_numpy(x_norm.astype(np.float32)),
            "y": torch.from_numpy(target_raw.astype(np.float32)),
            "tau": torch.from_numpy(tau),
            "regime_label": torch.from_numpy(regime.astype(np.float32)),
            "norm_mean": torch.from_numpy(mean.astype(np.float32)),
            "norm_std": torch.from_numpy(std.astype(np.float32)),
        }


def create_dataloaders(
    train_features: np.ndarray,
    val_features: np.ndarray,
    test_features: np.ndarray,
    train_close_logret: np.ndarray,
    val_close_logret: np.ndarray,
    test_close_logret: np.ndarray,
    T: int = 128,
    k: int = 5,
    batch_size: int = 64,
    train_regime_labels: Optional[np.ndarray] = None,
    val_regime_labels: Optional[np.ndarray] = None,
    test_regime_labels: Optional[np.ndarray] = None,
    target_cols: Optional[list[int]] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test DataLoaders.

    Note: shuffle=False for all — time series order is preserved.
    """
    train_ds = OHLCVDataset(
        train_features, train_close_logret, T, k,
        regime_labels=train_regime_labels, target_cols=target_cols,
    )
    val_ds = OHLCVDataset(
        val_features, val_close_logret, T, k,
        regime_labels=val_regime_labels, target_cols=target_cols,
    )
    test_ds = OHLCVDataset(
        test_features, test_close_logret, T, k,
        regime_labels=test_regime_labels, target_cols=target_cols,
    )

    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False, drop_last=True
    )
    val_dl = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False
    )
    test_dl = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, drop_last=False
    )

    return train_dl, val_dl, test_dl