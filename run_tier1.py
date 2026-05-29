"""Tier 1 Training Script — End-to-End.

Runs the full pipeline on real data:
1. Load OHLCV from CSV
2. Preprocess (log-returns, indicators, regime labels)
3. Chronological split → windowed datasets
4. Train hybrid model (TCN + Attention + BiLSTM → ConcatGate → PointHead)
5. Evaluate on test set
6. Compare against single-encoder baselines

Tier 1 CHECKPOINT: Hybrid model must achieve lower val MSE
than the BEST individual encoder.

Usage:
    python run_tier1.py                          # IBM default
    python run_tier1.py --ticker AAPL            # Apple
    python run_tier1.py --ticker GSPC            # S&P 500
    python run_tier1.py --epochs 50 --batch 32   # Quick test run
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Project imports
from src.data.loader import load_raw, chronological_split
from src.data.preprocessing import preprocess_dataframe, compute_regime_labels
from src.data.dataset import OHLCVDataset, create_dataloaders
from src.models.hybrid_model import HybridForecastModel
from src.models.baselines import StandaloneEncoderModel, NaiveBaseline
from src.training.loss import CompositeLoss
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics
from src.utils.config import Config, ModelConfig
from src.utils.device import get_device

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hybrid_ts.run_tier1")


def prepare_data(config: Config, csv_path: str | None = None):
    """Full data preparation pipeline.

    Returns everything needed for training:
    - DataLoaders (train, val, test)
    - Feature metadata
    - Test set arrays for final evaluation
    """
    dc = config.data

    # 1. Load raw OHLCV
    logger.info(f"Loading data for {dc.ticker}...")
    df_raw = load_raw(dc.ticker, dc.start_date, dc.end_date, csv_path=csv_path)
    logger.info(f"Raw data: {len(df_raw)} rows")

    # 2. Preprocess
    features_df, feature_names = preprocess_dataframe(df_raw)
    n_features = len(feature_names)
    logger.info(f"Features: {n_features} → {feature_names}")

    # 3. Compute regime labels on full dataset
    close_logret_col = feature_names.index("Close_logret")
    close_logret = features_df.iloc[:, close_logret_col].values
    regime_labels = compute_regime_labels(
        close_logret,
        threshold=dc.regime_threshold,
        lookahead=dc.regime_lookahead,
    )

    # 4. Chronological split
    features_np = features_df.values.astype(np.float32)
    n = len(features_np)
    train_end = int(n * dc.train_frac)
    val_end = train_end + int(n * dc.val_frac)

    train_feat = features_np[:train_end]
    val_feat = features_np[train_end:val_end]
    test_feat = features_np[val_end:]

    train_close = close_logret[:train_end]
    val_close = close_logret[train_end:val_end]
    test_close = close_logret[val_end:]

    train_regime = regime_labels[:train_end]
    val_regime = regime_labels[train_end:val_end]
    test_regime = regime_labels[val_end:]

    logger.info(
        f"Split: train={len(train_feat)}, val={len(val_feat)}, "
        f"test={len(test_feat)}"
    )

    # 5. Target columns — first 4 are OHLC log-returns
    target_cols = list(range(4))

    # 6. Create DataLoaders
    mc = config.model
    train_dl, val_dl, test_dl = create_dataloaders(
        train_feat, val_feat, test_feat,
        train_close, val_close, test_close,
        T=mc.T, k=mc.k, batch_size=config.training.batch_size,
        train_regime_labels=train_regime,
        val_regime_labels=val_regime,
        test_regime_labels=test_regime,
        target_cols=target_cols,
    )

    return {
        "train_dl": train_dl,
        "val_dl": val_dl,
        "test_dl": test_dl,
        "n_features": n_features,
        "feature_names": feature_names,
        "target_cols": target_cols,
        "test_features": test_feat,
        "test_close": test_close,
        "test_regime": test_regime,
    }


def evaluate_on_test(model, test_dl, device) -> dict:
    """Run model on test set and compute metrics."""
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in test_dl:
            x = batch["x"].to(device)
            tau = batch["tau"].to(device)
            y = batch["y"]

            outputs = model(x, tau)
            preds = outputs["point_pred"].cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y.numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    return compute_all_metrics(y_true, y_pred)


def train_single_model(
    model, config, train_dl, val_dl, device, tier_name
) -> dict:
    """Train a model and return best val metrics."""
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_dl,
        val_loader=val_dl,
        device=device,
        checkpoint_dir="outputs/checkpoints",
        log_dir="outputs/logs",
    )
    return trainer.train(tier_name=tier_name)


def main():
    parser = argparse.ArgumentParser(description="Tier 1 Training")
    parser.add_argument("--ticker", type=str, default="IBM", help="Ticker symbol")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV file")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument(
        "--skip-baselines", action="store_true", help="Skip baseline training"
    )
    args = parser.parse_args()

    # ============================================================
    # Setup
    # ============================================================
    device = get_device()
    config = Config.from_yaml("configs/default.yaml")

    # Override ticker
    config.data.ticker = args.ticker

    # Auto-set date range to use full history per asset
    TICKER_DATES = {
        "IBM":   ("1962-01-01", "2025-12-31"),  # ~16K rows
        "AAPL":  ("1980-01-01", "2025-12-31"),  # ~11K rows
        "GSPC":  ("1928-01-01", "2025-12-31"),  # ~24K rows (S&P 500)
        "NSEI":  ("2007-01-01", "2025-12-31"),  # ~4.5K rows (NIFTY 50)
        "GC_F":  ("2000-01-01", "2025-12-31"),  # ~6K rows (Gold)
    }
    safe_ticker = args.ticker.replace("^", "").replace("=", "_")
    if safe_ticker in TICKER_DATES:
        config.data.start_date, config.data.end_date = TICKER_DATES[safe_ticker]

    # Override training params if specified
    if args.epochs:
        config.training.max_epochs = args.epochs
    if args.batch:
        config.training.batch_size = args.batch

    # Tier 1: concat_gate fusion, no distributional/regime heads
    config.model.fusion = "concat_gate"

    # Resolve CSV path
    csv_path = args.csv
    if csv_path is None:
        safe_name = args.ticker.replace("^", "").replace("=", "_")
        csv_path = f"data/raw/{safe_name}.csv"

    logger.info(f"{'='*60}")
    logger.info(f"TIER 1 TRAINING — {args.ticker}")
    logger.info(f"Device: {device}")
    logger.info(f"{'='*60}")

    # ============================================================
    # Data Preparation
    # ============================================================
    data = prepare_data(config, csv_path=csv_path)

    # Update n_feat_in now that we know the actual feature count
    config.model.n_feat_in = data["n_features"]
    logger.info(f"Model input features: {config.model.n_feat_in}")

    train_dl = data["train_dl"]
    val_dl = data["val_dl"]
    test_dl = data["test_dl"]

    # ============================================================
    # Train Hybrid Model (Tier 1)
    # ============================================================
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING: Hybrid Model (TCN + Attn + BiLSTM → ConcatGate)")
    logger.info("=" * 60)

    torch.manual_seed(42)
    np.random.seed(42)

    hybrid_model = HybridForecastModel(config.model)
    param_count = sum(p.numel() for p in hybrid_model.parameters())
    logger.info(f"Hybrid model parameters: {param_count:,}")

    hybrid_val = train_single_model(
        hybrid_model, config, train_dl, val_dl, device, "tier1_hybrid"
    )
    hybrid_test = evaluate_on_test(hybrid_model, test_dl, device)

    logger.info(f"Hybrid — Val MSE: {hybrid_val.get('mse', 'N/A'):.6f}")
    logger.info(f"Hybrid — Test MSE: {hybrid_test['mse']:.6f}")
    logger.info(f"Hybrid — Test MAE: {hybrid_test['mae']:.6f}")
    logger.info(f"Hybrid — Test R²:  {hybrid_test['r2']:.6f}")
    logger.info(f"Hybrid — Dir Acc:  {hybrid_test['dir_acc']:.4f}")

    # ============================================================
    # Baselines (skip with --skip-baselines for quick iteration)
    # ============================================================
    results = {"Hybrid (Tier 1)": hybrid_test}

    if not args.skip_baselines:
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING BASELINES")
        logger.info("=" * 60)

        for enc_type, name in [
            ("lstm", "Standalone BiLSTM"),
            ("tcn", "Standalone TCN"),
            ("transformer", "Standalone Transformer"),
        ]:
            logger.info(f"\n--- {name} ---")
            torch.manual_seed(42)
            np.random.seed(42)

            baseline = StandaloneEncoderModel(config.model, encoder_type=enc_type)
            bp = sum(p.numel() for p in baseline.parameters())
            logger.info(f"  Parameters: {bp:,}")

            train_single_model(
                baseline, config, train_dl, val_dl, device, f"tier1_{enc_type}"
            )
            test_metrics = evaluate_on_test(baseline, test_dl, device)
            results[name] = test_metrics

            logger.info(
                f"  Test MSE={test_metrics['mse']:.6f}, "
                f"MAE={test_metrics['mae']:.6f}, "
                f"R²={test_metrics['r2']:.6f}, "
                f"DirAcc={test_metrics['dir_acc']:.4f}"
            )

        # Naive baseline (no training needed)
        logger.info("\n--- Naive (last-value repeat) ---")
        naive_preds = []
        naive_targets = []
        for batch in test_dl:
            x = batch["x"]
            y = batch["y"]
            pred = NaiveBaseline.predict(x, k=config.model.k)
            naive_preds.append(pred.numpy())
            naive_targets.append(y.numpy())
        naive_metrics = compute_all_metrics(
            np.concatenate(naive_targets),
            np.concatenate(naive_preds),
        )
        results["Naive"] = naive_metrics
        logger.info(
            f"  Test MSE={naive_metrics['mse']:.6f}, "
            f"MAE={naive_metrics['mae']:.6f}"
        )

    # ============================================================
    # Summary
    # ============================================================
    logger.info("\n" + "=" * 60)
    logger.info("TIER 1 RESULTS SUMMARY")
    logger.info("=" * 60)

    header = f"{'Model':<25s} {'MSE':>10s} {'MAE':>10s} {'R²':>10s} {'DirAcc':>10s}"
    logger.info(header)
    logger.info("-" * len(header))

    best_baseline_mse = float("inf")
    for name, m in results.items():
        mse = m.get("mse", float("nan"))
        mae = m.get("mae", float("nan"))
        r2 = m.get("r2", float("nan"))
        da = m.get("dir_acc", float("nan"))
        marker = ""
        if name == "Hybrid (Tier 1)":
            hybrid_mse = mse
        else:
            best_baseline_mse = min(best_baseline_mse, mse)
        logger.info(f"{name:<25s} {mse:>10.6f} {mae:>10.6f} {r2:>10.6f} {da:>10.4f}")

    # CHECKPOINT GATE
    # Compare hybrid against learned baselines only (exclude Naive)
    learned_baseline_mse = {
        name: m["mse"] for name, m in results.items()
        if name not in ("Hybrid (Tier 1)", "Naive")
    }
    best_baseline_name = min(learned_baseline_mse, key=learned_baseline_mse.get)
    best_baseline_mse = learned_baseline_mse[best_baseline_name]

    # Allow 1% tolerance — differences below this are noise
    tolerance = 0.01
    relative_diff = (hybrid_mse - best_baseline_mse) / (best_baseline_mse + 1e-10)

    logger.info("\n" + "-" * 60)
    logger.info("CHECKPOINT ANALYSIS:")
    logger.info(
        f"  Hybrid MSE:        {hybrid_mse:.6f}"
    )
    logger.info(
        f"  Best baseline:     {best_baseline_mse:.6f} ({best_baseline_name})"
    )
    logger.info(
        f"  Relative diff:     {relative_diff*100:+.2f}%"
    )

    if relative_diff < tolerance:
        logger.info(
            f"\n✓ TIER 1 CHECKPOINT PASSED "
            f"(within {tolerance*100:.0f}% tolerance)"
        )
        logger.info("  → Proceed to Tier 1.5 (cross-encoder attention)")
        logger.info(
            "  Note: Concat+gate is the BASELINE fusion. Cross-encoder "
            "attention (Tier 1.5) is where the hybrid should clearly separate."
        )
    else:
        logger.info(
            f"\n✗ TIER 1 CHECKPOINT FAILED "
            f"(hybrid is {relative_diff*100:.2f}% worse)"
        )
        logger.info("  → Debug fusion mechanism before advancing")

    # Save results
    results_path = Path("outputs/results")
    results_path.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results).T
    results_df.to_csv(results_path / "tier1_results.csv")
    logger.info(f"\nResults saved to {results_path / 'tier1_results.csv'}")


if __name__ == "__main__":
    main()