"""Download fresh OHLCV data via yfinance.

Targets assets with long histories (10K+ rows) and full OHLCV including Volume.
Run this once, then use the CSVs for all experiments.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --ticker AAPL --start 1990-01-01
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# ============================================================
# Target assets — chosen for long history + Volume availability
# ============================================================
# Each entry: (ticker, start_date, description)
# All end at today to get maximum data.
#
# Row count estimates (trading days ≈ 252/year):
#   IBM:    1962–2025 → ~16K rows (our primary, matches your preference)
#   AAPL:   1980–2025 → ~11K rows
#   ^GSPC:  1928–2025 → ~24K rows (S&P 500 index — largest)
#   ^NSEI:  1990–2025 → ~8K rows  (NIFTY 50 — from build prompt)
#   GC=F:   2000–2025 → ~6K rows  (Gold futures)
#   JPY=X:  2003–2025 → ~5K rows  (USD/JPY forex)

DEFAULT_ASSETS = [
    ("IBM",    "1962-01-01", "IBM — US tech, ~60yr history, ~16K rows"),
    ("AAPL",   "1980-01-01", "Apple — US tech, ~45yr history, ~11K rows"),
    ("^GSPC",  "1928-01-01", "S&P 500 Index — longest, ~24K rows"),
    ("^NSEI",  "1990-01-01", "NIFTY 50 Index — Indian market, ~8K rows"),
    ("GC=F",   "2000-01-01", "Gold Futures — commodity, ~6K rows"),
]

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download_single(
    ticker: str,
    start: str,
    end: str = "2025-12-31",
    save_dir: Path = DATA_DIR,
) -> pd.DataFrame | None:
    """Download OHLCV data for a single ticker and save as CSV.

    Returns the DataFrame or None if download fails.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading {ticker} from {start} to {end}...")

    try:
        df = yf.download(ticker, start=start, end=end, progress=False)
    except Exception as e:
        logger.error(f"Failed to download {ticker}: {e}")
        return None

    if df.empty:
        logger.error(f"No data returned for {ticker}")
        return None

    # Handle multi-level columns from yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Ensure we have the required columns
    required = {"Open", "High", "Low", "Close", "Volume"}
    available = set(df.columns)
    missing = required - available

    if missing:
        logger.warning(f"{ticker}: missing columns {missing}, available: {available}")
        # If Volume is missing, we can still work — fill with zeros
        if missing == {"Volume"}:
            logger.warning(f"{ticker}: filling Volume with 0 (index/forex data)")
            df["Volume"] = 0
        else:
            logger.error(f"{ticker}: cannot proceed without {missing}")
            return None

    # Select and order
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Drop NaN rows
    n_before = len(df)
    df = df.dropna()
    if len(df) < n_before:
        logger.info(f"  Dropped {n_before - len(df)} NaN rows")

    # Save
    safe_name = ticker.replace("^", "").replace("=", "_")
    csv_path = save_dir / f"{safe_name}.csv"
    df.to_csv(csv_path)

    logger.info(
        f"  ✓ {ticker} → {csv_path.name}: {len(df)} rows, "
        f"{df.index[0].date()} to {df.index[-1].date()}"
    )

    # Quick data quality summary
    has_volume = (df["Volume"] > 0).sum()
    logger.info(
        f"    Volume coverage: {has_volume}/{len(df)} rows "
        f"({100*has_volume/len(df):.1f}%)"
    )

    return df


def download_all(assets: list[tuple] = None) -> dict[str, pd.DataFrame]:
    """Download all target assets. Returns dict of DataFrames."""
    if assets is None:
        assets = DEFAULT_ASSETS

    results = {}

    print("=" * 60)
    print("DOWNLOADING OHLCV DATA")
    print("=" * 60)

    for ticker, start, desc in assets:
        print(f"\n{desc}")
        df = download_single(ticker, start)
        if df is not None:
            results[ticker] = df

    # Summary
    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    total_rows = 0
    for ticker, df in results.items():
        rows = len(df)
        total_rows += rows
        vol = "✓" if (df["Volume"] > 0).any() else "✗ (no volume)"
        print(f"  {ticker:10s}: {rows:>7,d} rows  |  Volume: {vol}")
    print(f"  {'TOTAL':10s}: {total_rows:>7,d} rows")
    print("=" * 60)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download OHLCV data")
    parser.add_argument("--ticker", type=str, help="Single ticker to download")
    parser.add_argument("--start", type=str, default="1962-01-01", help="Start date")
    parser.add_argument("--end", type=str, default="2025-12-31", help="End date")
    parser.add_argument("--all", action="store_true", help="Download all default assets")
    args = parser.parse_args()

    if args.ticker:
        download_single(args.ticker, args.start, args.end)
    else:
        # Default: download everything
        download_all()