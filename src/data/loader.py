"""Data ingestion and chronological splitting.

Key invariant: NEVER shuffle time series data. All splits are temporal.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("hybrid_ts.data.loader")


def load_raw(
    ticker: str,
    start: str,
    end: str,
    csv_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Load raw OHLCV data from CSV.

    Parameters
    ----------
    ticker : str
        Ticker symbol (used for logging / file naming).
    start, end : str
        Date range in 'YYYY-MM-DD' format.
    csv_path : str or Path, optional
        Path to a pre-downloaded CSV. If None, attempts to load from
        data/raw/{ticker}.csv.

    Returns
    -------
    pd.DataFrame
        Columns: ['Open', 'High', 'Low', 'Close', 'Volume'], index = DatetimeIndex.
    """
    required_cols = {"Open", "High", "Low", "Close", "Volume"}

    if csv_path is not None:
        csv_path = Path(csv_path)
    else:
        # Default path convention
        safe_ticker = ticker.replace("^", "").replace("/", "_")
        csv_path = (
            Path(__file__).resolve().parents[2] / "data" / "raw" / f"{safe_ticker}.csv"
        )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found at {csv_path}. Please download the data first:\n"
            f"  import yfinance as yf\n"
            f"  df = yf.download('{ticker}', start='{start}', end='{end}')\n"
            f"  df.to_csv('{csv_path}')"
        )

    df = pd.read_csv(csv_path, parse_dates=True, index_col=0)

    # Handle multi-level columns from yfinance (e.g., ('Close', 'NSEI'))
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Validate columns
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}. Got: {list(df.columns)}")

    # Select and order
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Filter date range
    df.index = pd.to_datetime(df.index)
    df = df.loc[start:end]

    # Validate dtypes
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with NaN (e.g., holidays with partial data)
    n_before = len(df)
    df = df.dropna()
    if len(df) < n_before:
        logger.warning(f"Dropped {n_before - len(df)} rows with NaN values.")

    # Validate no zeros in price columns (would break log transform)
    price_cols = ["Open", "High", "Low", "Close"]
    if (df[price_cols] <= 0).any().any():
        raise ValueError("Price columns contain zero or negative values.")

    logger.info(
        f"Loaded {ticker}: {len(df)} rows, "
        f"{df.index[0].date()} to {df.index[-1].date()}"
    )
    return df


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train/val/test preserving temporal order.

    NEVER shuffles. Test set is always the most recent data.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, (
        "Split fractions must sum to 1.0"
    )

    n = len(df)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    logger.info(
        f"Split: train={len(train_df)} "
        f"({train_df.index[0].date()} to {train_df.index[-1].date()}), "
        f"val={len(val_df)} "
        f"({val_df.index[0].date()} to {val_df.index[-1].date()}), "
        f"test={len(test_df)} "
        f"({test_df.index[0].date()} to {test_df.index[-1].date()})"
    )
    return train_df, val_df, test_df