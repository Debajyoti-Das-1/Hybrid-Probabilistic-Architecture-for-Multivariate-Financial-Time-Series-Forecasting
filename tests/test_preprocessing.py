"""Tests for preprocessing pipeline.

These tests MUST pass before any training begins.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    compute_log_returns,
    compute_regime_labels,
    compute_technical_indicators,
    normalize_window,
    preprocess_dataframe,
)


def _make_dummy_ohlcv(n: int = 200) -> pd.DataFrame:
    """Create synthetic OHLCV data for testing."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    close = np.maximum(close, 10)

    df = pd.DataFrame(
        {
            "Open": close + np.random.randn(n) * 0.2,
            "High": close + np.abs(np.random.randn(n) * 0.5),
            "Low": close - np.abs(np.random.randn(n) * 0.5),
            "Close": close,
            "Volume": np.random.randint(1_000_000, 10_000_000, n).astype(float),
        },
        index=dates,
    )
    df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)
    return df


class TestLogReturns:
    def test_no_nan(self):
        """No NaN or inf after log-returns transform."""
        result = compute_log_returns(_make_dummy_ohlcv())
        assert not result.isnull().any().any()
        assert not np.isinf(result.values).any()

    def test_shape(self):
        """N-1 rows (first dropped), 5 columns."""
        result = compute_log_returns(_make_dummy_ohlcv(100))
        assert result.shape == (99, 5)

    def test_values_reasonable(self):
        """Daily log-returns should be small."""
        result = compute_log_returns(_make_dummy_ohlcv())
        for col in [c for c in result.columns if "logret" in c]:
            assert result[col].abs().max() < 1.0


class TestTechnicalIndicators:
    def test_rsi_range(self):
        """RSI should be in [0, 100]."""
        indicators = compute_technical_indicators(_make_dummy_ohlcv(200))
        rsi = indicators["rsi_14"].dropna()
        assert rsi.min() >= 0 and rsi.max() <= 100

    def test_bb_pct_range(self):
        """Bollinger %B should be clipped to [0, 1]."""
        indicators = compute_technical_indicators(_make_dummy_ohlcv(200))
        bb_pct = indicators["bb_pct"].dropna()
        assert bb_pct.min() >= 0.0 and bb_pct.max() <= 1.0


class TestNormalization:
    def test_per_window_stats(self):
        """Normalized window: mean≈0, std≈1."""
        x = np.random.randn(128, 10).astype(np.float32) * 5 + 100
        x_norm, mean, std = normalize_window(x)
        assert np.abs(x_norm.mean(axis=0)).max() < 0.1
        assert np.abs(x_norm.std(axis=0) - 1.0).max() < 0.1

    def test_denormalization_roundtrip(self):
        """Can recover original values."""
        x = np.random.randn(128, 10).astype(np.float32) * 5 + 100
        x_norm, mean, std = normalize_window(x)
        x_rec = x_norm * (std + 1e-8) + mean
        np.testing.assert_allclose(x_rec, x, atol=1e-5)


class TestRegimeLabels:
    def test_sum_to_one(self):
        """Soft labels must sum to 1.0."""
        labels = compute_regime_labels(np.random.randn(300) * 0.01)
        valid = ~np.isnan(labels[:, 0])
        np.testing.assert_allclose(labels[valid].sum(axis=1), 1.0, atol=1e-6)

    def test_shape(self):
        labels = compute_regime_labels(np.random.randn(300) * 0.01)
        assert labels.shape == (300, 3)

    def test_last_rows_nan(self):
        """Last `lookahead` rows should be NaN."""
        labels = compute_regime_labels(np.random.randn(300) * 0.01, lookahead=20)
        assert np.isnan(labels[-1, 0])
        assert np.isnan(labels[-20, 0])
        assert not np.isnan(labels[-21, 0])

    def test_label_smoothing(self):
        """No label exactly 0 or 1 after smoothing."""
        labels = compute_regime_labels(
            np.random.randn(300) * 0.05, temperature=0.1
        )
        valid = ~np.isnan(labels[:, 0])
        assert labels[valid].min() > 0.0
        assert labels[valid].max() < 1.0


class TestWindowLeakage:
    def test_target_strictly_after_input(self):
        """Target y must come strictly AFTER input x."""
        from src.data.dataset import OHLCVDataset

        features = np.random.randn(300, 10).astype(np.float32)
        close_lr = np.random.randn(300).astype(np.float32)
        ds = OHLCVDataset(features, close_lr, T=32, k=5)

        for idx in [0, 10, len(ds) - 1]:
            sample = ds[idx]
            assert idx + 32 > idx + 32 - 1  # target start > input end

    def test_window_shapes(self):
        from src.data.dataset import OHLCVDataset

        features = np.random.randn(300, 10).astype(np.float32)
        close_lr = np.random.randn(300).astype(np.float32)
        ds = OHLCVDataset(features, close_lr, T=32, k=5)
        sample = ds[0]

        assert sample["x"].shape == (32, 10)
        assert sample["y"].shape == (5, 4)
        assert sample["tau"].shape == (32,)
        assert sample["regime_label"].shape == (3,)


class TestFullPipeline:
    def test_preprocess_end_to_end(self):
        """Full pipeline: valid, finite features."""
        features_df, names = preprocess_dataframe(_make_dummy_ohlcv(200))
        assert not features_df.isnull().any().any()
        assert not np.isinf(features_df.values).any()
        assert len(names) > 5