"""Preprocessing transforms for financial time-series.

Each transform is composable and follows sklearn's fit/transform pattern
where state is required (e.g., normalization parameters).

Key design decisions:
- Log-returns for stationarity (np.log, NOT np.log1p for prices)
- Technical indicators as domain-knowledge injection
- Per-window normalization (NOT global) to prevent leakage
- Time2Vec is a nn.Module (in models), NOT a preprocessing step
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("hybrid_ts.data.preprocessing")


# ---------------------------------------------------------------------------
# 1. Log-Returns Transform
# ---------------------------------------------------------------------------

def compute_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert OHLC prices to log-returns, Volume to log-volume.

    r_t = ln(P_t / P_{t-1})   for O, H, L, C
    v_t = ln(V_t + 1)          for Volume (+1 to handle zero volume)

    Drops the first row (NaN from differencing).
    Raises ValueError if inf or NaN found after transformation.
    """
    result = pd.DataFrame(index=df.index)

    price_cols = ["Open", "High", "Low", "Close"]
    for col in price_cols:
        result[f"{col}_logret"] = np.log(df[col] / df[col].shift(1))

    result["Volume_log"] = np.log(df["Volume"] + 1)

    # Drop first row (NaN from shift)
    result = result.iloc[1:].copy()

    # Validate — raise early, not silently propagate
    if result.isnull().any().any():
        bad_cols = result.columns[result.isnull().any()].tolist()
        raise ValueError(f"NaN found after log-returns in columns: {bad_cols}")
    if np.isinf(result.values).any():
        raise ValueError("Inf found after log-returns transformation.")

    logger.info(
        f"Log-returns computed: {result.shape[0]} rows, "
        f"{result.shape[1]} features"
    )
    return result


# ---------------------------------------------------------------------------
# 2. Technical Indicators
# ---------------------------------------------------------------------------

def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators from raw OHLCV data.

    Returns DataFrame with indicator columns only (not original OHLCV).

    Indicators computed:
    - RSI(14)
    - MACD(12,26,9) → macd, macd_signal, macd_hist
    - Bollinger %B (period=20, std=2) — already standardized to [0,1]
    - ATR(14) — log-transformed (in price units)
    - OBV — log-transformed (in volume units)
    """
    result = pd.DataFrame(index=df.index)

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # --- RSI(14) ---
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=14, min_periods=14).mean()
    avg_loss = loss.rolling(window=14, min_periods=14).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    result["rsi_14"] = 100 - (100 / (1 + rs))

    # --- MACD(12,26,9) ---
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    result["macd"] = ema12 - ema26
    result["macd_signal"] = result["macd"].ewm(span=9, adjust=False).mean()
    result["macd_hist"] = result["macd"] - result["macd_signal"]

    # --- Bollinger Bands(20,2) → keep only %B ---
    sma20 = close.rolling(window=20).mean()
    std20 = close.rolling(window=20).std()
    bb_upper = sma20 + 2 * std20
    bb_lower = sma20 - 2 * std20
    bb_range = bb_upper - bb_lower
    result["bb_pct"] = ((close - bb_lower) / (bb_range + 1e-10)).clip(0, 1)

    # --- ATR(14) — log-transformed ---
    tr = pd.DataFrame(
        {
            "hl": high - low,
            "hc": (high - close.shift(1)).abs(),
            "lc": (low - close.shift(1)).abs(),
        }
    ).max(axis=1)
    atr_raw = tr.rolling(window=14).mean()
    result["atr_14"] = np.log(atr_raw + 1e-10)

    # --- OBV — log-transformed ---
    obv_direction = np.sign(close.diff()).fillna(0)
    obv = (obv_direction * volume).cumsum()
    result["obv"] = np.log(obv.abs() + 1) * np.sign(obv)

    logger.info(f"Technical indicators computed: {list(result.columns)}")
    return result


# ---------------------------------------------------------------------------
# 3. Full Preprocessing Pipeline
# ---------------------------------------------------------------------------

def preprocess_dataframe(
    df: pd.DataFrame,
    warmup_drop: int = 26,
) -> Tuple[pd.DataFrame, list[str]]:
    """Full preprocessing pipeline: log-returns + indicators.

    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV data.
    warmup_drop : int
        Number of initial rows to drop for indicator warmup (MACD needs 26).

    Returns
    -------
    features_df : pd.DataFrame
        Combined feature DataFrame, ready for windowing.
    feature_names : list[str]
        Ordered list of feature names.
    """
    # Log-returns (drops 1st row)
    log_rets = compute_log_returns(df)

    # Technical indicators (computed on raw prices, then aligned)
    indicators = compute_technical_indicators(df)

    # Align indices (log_rets starts 1 row later)
    common_idx = log_rets.index.intersection(indicators.index)
    features_df = pd.concat(
        [log_rets.loc[common_idx], indicators.loc[common_idx]],
        axis=1,
    )

    # Drop warmup rows (MACD needs 26 rows to stabilize)
    features_df = features_df.iloc[warmup_drop:].copy()

    # Drop any remaining NaN rows
    n_before = len(features_df)
    features_df = features_df.dropna()
    if len(features_df) < n_before:
        logger.warning(
            f"Dropped {n_before - len(features_df)} NaN rows after warmup period."
        )

    # Final validation
    assert not features_df.isnull().any().any(), "NaN in final features"
    assert not np.isinf(features_df.values).any(), "Inf in final features"

    feature_names = list(features_df.columns)
    logger.info(
        f"Preprocessing complete: {features_df.shape[0]} rows, "
        f"{features_df.shape[1]} features: {feature_names}"
    )
    return features_df, feature_names


# ---------------------------------------------------------------------------
# 4. Per-Window Normalization (applied at Dataset.__getitem__ level)
# ---------------------------------------------------------------------------

def normalize_window(
    x: np.ndarray, eps: float = 1e-8
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-window normalization: x_norm = (x - mean) / (std + eps).

    Parameters
    ----------
    x : np.ndarray
        Shape (T, n_features) — a single sliding window.

    Returns
    -------
    x_norm : np.ndarray — normalized window, same shape.
    mean   : np.ndarray — shape (n_features,).
    std    : np.ndarray — shape (n_features,).
    """
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    x_norm = (x - mean) / (std + eps)
    return x_norm, mean, std


# ---------------------------------------------------------------------------
# 5. Regime Labels (Heuristic)
# ---------------------------------------------------------------------------

def compute_regime_labels(
    log_returns_close: np.ndarray,
    threshold: float = 0.05,
    lookahead: int = 20,
    temperature: float = 0.1,
) -> np.ndarray:
    """Compute soft regime labels based on forward returns.

    Parameters
    ----------
    log_returns_close : np.ndarray
        Shape (N,) — close log-returns for the full dataset.
    threshold : float
        Bull/bear threshold on cumulative 20-day return.
    lookahead : int
        Number of days to look ahead for return computation.
    temperature : float
        Label smoothing temperature.

    Returns
    -------
    soft_labels : np.ndarray
        Shape (N, 3) — soft one-hot [P(bull), P(bear), P(sideways)].
        Final `lookahead` rows will be NaN (to be clipped by the dataset).
    """
    n = len(log_returns_close)
    labels = np.full((n, 3), np.nan)

    for t in range(n - lookahead):
        # Cumulative log-return over next `lookahead` days
        ret_forward = log_returns_close[t + 1 : t + 1 + lookahead].sum()

        if ret_forward > threshold:
            hard_label = 0  # Bull
        elif ret_forward < -threshold:
            hard_label = 1  # Bear
        else:
            hard_label = 2  # Sideways

        # Label smoothing: (1-τ) * one_hot + τ/3
        one_hot = np.zeros(3)
        one_hot[hard_label] = 1.0
        soft = (1 - temperature) * one_hot + temperature / 3.0
        labels[t] = soft

    return labels