"""P0 Task 2: Complete A6 Ablation — Feature Set.

Compares full 12-feature model vs OHLCV-only (5 features, no tech indicators).
This completes the missing ablation from the original study.

Usage:
    python run_a6_ablation.py --ticker IBM
    python run_a6_ablation.py --ticker IBM --epochs 20  # Quick test
"""
from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.loader import load_raw
from src.data.preprocessing import (
    compute_log_returns, compute_technical_indicators,
    preprocess_dataframe, compute_regime_labels,
)
from src.data.dataset import OHLCVDataset, create_dataloaders
from src.models.hybrid_model import HybridForecastModel
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.calibration import compute_calibration
from src.utils.config import Config
from src.utils.device import get_device

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("hybrid_ts.a6_ablation")

TICKER_DATES = {
    "IBM": ("1962-01-01", "2025-12-31"),
    "AAPL": ("1980-01-01", "2025-12-31"),
    "GSPC": ("1928-01-01", "2025-12-31"),
}


def prepare_ohlcv_only(config, csv_path=None):
    """Prepare data with ONLY 5 raw features (no technical indicators)."""
    dc = config.data
    df_raw = load_raw(dc.ticker, dc.start_date, dc.end_date, csv_path=csv_path)

    # Only log-returns, no technical indicators
    log_rets = compute_log_returns(df_raw)

    # Drop first row (already done by compute_log_returns)
    # No warmup drop needed since no indicators
    features_df = log_rets.dropna()

    feature_names = list(features_df.columns)
    logger.info(f"OHLCV-only features ({len(feature_names)}): {feature_names}")

    close_col = feature_names.index("Close_logret")
    close_logret = features_df.iloc[:, close_col].values
    regime_labels = compute_regime_labels(
        close_logret, threshold=dc.regime_threshold, lookahead=dc.regime_lookahead,
    )

    features_np = features_df.values.astype(np.float32)
    n = len(features_np)
    train_end = int(n * dc.train_frac)
    val_end = train_end + int(n * dc.val_frac)

    target_cols = list(range(4))  # First 4 are still OHLC log-returns
    mc = config.model

    train_dl, val_dl, test_dl = create_dataloaders(
        features_np[:train_end], features_np[train_end:val_end], features_np[val_end:],
        close_logret[:train_end], close_logret[train_end:val_end], close_logret[val_end:],
        T=mc.T, k=mc.k, batch_size=config.training.batch_size,
        train_regime_labels=regime_labels[:train_end],
        val_regime_labels=regime_labels[train_end:val_end],
        test_regime_labels=regime_labels[val_end:],
        target_cols=target_cols,
    )

    return train_dl, val_dl, test_dl, len(feature_names), feature_names


def prepare_full_features(config, csv_path=None):
    """Prepare data with all 12 features (standard pipeline)."""
    dc = config.data
    df_raw = load_raw(dc.ticker, dc.start_date, dc.end_date, csv_path=csv_path)
    features_df, feature_names = preprocess_dataframe(df_raw)

    close_col = feature_names.index("Close_logret")
    close_logret = features_df.iloc[:, close_col].values
    regime_labels = compute_regime_labels(
        close_logret, threshold=dc.regime_threshold, lookahead=dc.regime_lookahead,
    )

    features_np = features_df.values.astype(np.float32)
    n = len(features_np)
    train_end = int(n * dc.train_frac)
    val_end = train_end + int(n * dc.val_frac)

    target_cols = list(range(4))
    mc = config.model

    train_dl, val_dl, test_dl = create_dataloaders(
        features_np[:train_end], features_np[train_end:val_end], features_np[val_end:],
        close_logret[:train_end], close_logret[train_end:val_end], close_logret[val_end:],
        T=mc.T, k=mc.k, batch_size=config.training.batch_size,
        train_regime_labels=regime_labels[:train_end],
        val_regime_labels=regime_labels[train_end:val_end],
        test_regime_labels=regime_labels[val_end:],
        target_cols=target_cols,
    )

    return train_dl, val_dl, test_dl, len(feature_names), feature_names


def evaluate_full(model, test_dl, device):
    model.eval()
    all_pred, all_true, all_mu, all_sigma, all_nu = [], [], [], [], []

    with torch.no_grad():
        for batch in test_dl:
            x = batch["x"].to(device)
            tau = batch["tau"].to(device)
            out = model(x, tau)
            all_pred.append(out["point_pred"].cpu().numpy())
            all_true.append(batch["y"].numpy())
            if out["mu"] is not None:
                all_mu.append(out["mu"].cpu().numpy())
                all_sigma.append(out["sigma"].cpu().numpy())
                all_nu.append(out["nu"].cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    metrics = compute_all_metrics(y_true, y_pred)

    if all_mu:
        mu = np.concatenate(all_mu)
        sigma = np.concatenate(all_sigma)
        nu = np.concatenate(all_nu)
        from scipy.stats import t as t_dist
        nu_c = np.clip(nu, 2.01, 100.0)
        sigma_c = np.clip(sigma, 1e-6, None)
        lo = t_dist.ppf(0.05, df=nu_c, loc=mu, scale=sigma_c)
        hi = t_dist.ppf(0.95, df=nu_c, loc=mu, scale=sigma_c)
        yt = y_true.reshape(-1)
        metrics["coverage_90"] = float(((yt >= lo.reshape(-1)) & (yt <= hi.reshape(-1))).mean())
        metrics["ci_width"] = float(np.mean(hi - lo))
        ci_m = compute_all_metrics(y_true, y_pred, lo, hi)
        metrics["crps"] = ci_m.get("crps", metrics["mae"])

    return metrics


def train_and_eval(config, train_dl, val_dl, test_dl, device, name, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = HybridForecastModel(config.model)
    model.enable_distributional_head()
    model.enable_regime_head()

    trainer = Trainer(
        model=model, config=config,
        train_loader=train_dl, val_loader=val_dl, device=device,
        checkpoint_dir=f"outputs/checkpoints/a6_{name}_s{seed}",
        log_dir=f"outputs/logs/a6_{name}_s{seed}",
    )
    trainer.train(tier_name=f"a6_{name}_s{seed}")
    return evaluate_full(model, test_dl, device)


def main():
    parser = argparse.ArgumentParser(description="A6 Ablation: Feature Set")
    parser.add_argument("--ticker", type=str, default="IBM")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    device = get_device()
    config = Config.from_yaml("configs/default.yaml")
    config.data.ticker = args.ticker
    config.model.fusion = "cross_attention"

    safe_ticker = args.ticker.replace("^", "").replace("=", "_")
    if safe_ticker in TICKER_DATES:
        config.data.start_date, config.data.end_date = TICKER_DATES[safe_ticker]

    if args.epochs:
        config.training.max_epochs = args.epochs

    csv_path = args.csv or f"data/raw/{safe_ticker}.csv"
    seeds = [42, 123, 7]

    logger.info("=" * 60)
    logger.info("A6 ABLATION: FEATURE SET COMPARISON")
    logger.info("=" * 60)

    all_results = []

    # --- Variant 1: OHLCV only (5 features) ---
    logger.info("\n--- OHLCV Only (5 features) ---")
    cfg_ohlcv = copy.deepcopy(config)
    train_dl, val_dl, test_dl, n_feat, feat_names = prepare_ohlcv_only(cfg_ohlcv, csv_path)
    cfg_ohlcv.model.n_feat_in = n_feat

    for seed in seeds:
        logger.info(f"  Seed {seed}...")
        metrics = train_and_eval(cfg_ohlcv, train_dl, val_dl, test_dl, device, "ohlcv", seed)
        metrics["variant"] = "OHLCV only (5 feat)"
        metrics["seed"] = seed
        metrics["n_features"] = n_feat
        all_results.append(metrics)
        logger.info(f"    MSE={metrics['mse']:.6f}, DirAcc={metrics['dir_acc']:.4f}")

    # --- Variant 2: Full features (12 features) ---
    logger.info("\n--- Full Features (12 features) ---")
    cfg_full = copy.deepcopy(config)
    train_dl, val_dl, test_dl, n_feat, feat_names = prepare_full_features(cfg_full, csv_path)
    cfg_full.model.n_feat_in = n_feat

    for seed in seeds:
        logger.info(f"  Seed {seed}...")
        metrics = train_and_eval(cfg_full, train_dl, val_dl, test_dl, device, "full", seed)
        metrics["variant"] = "Full (12 feat)"
        metrics["seed"] = seed
        metrics["n_features"] = n_feat
        all_results.append(metrics)
        logger.info(f"    MSE={metrics['mse']:.6f}, DirAcc={metrics['dir_acc']:.4f}")

    # --- Summary ---
    df = pd.DataFrame(all_results)
    results_path = Path("outputs/results")
    results_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_path / "a6_feature_ablation.csv", index=False)

    logger.info("\n" + "=" * 60)
    logger.info("A6 ABLATION RESULTS")
    logger.info("=" * 60)

    for variant in ["OHLCV only (5 feat)", "Full (12 feat)"]:
        subset = df[df["variant"] == variant]
        logger.info(f"\n{variant}:")
        logger.info(f"  MSE:      {subset['mse'].mean():.6f} ± {subset['mse'].std():.6f}")
        logger.info(f"  MAE:      {subset['mae'].mean():.6f} ± {subset['mae'].std():.6f}")
        logger.info(f"  DirAcc:   {subset['dir_acc'].mean():.4f} ± {subset['dir_acc'].std():.4f}")
        if "coverage_90" in subset.columns:
            logger.info(f"  Coverage: {subset['coverage_90'].mean():.4f} ± {subset['coverage_90'].std():.4f}")

    # Significance
    ohlcv_mse = df[df["variant"] == "OHLCV only (5 feat)"]["mse"].values
    full_mse = df[df["variant"] == "Full (12 feat)"]["mse"].values
    diff_pct = (ohlcv_mse.mean() - full_mse.mean()) / full_mse.mean() * 100

    logger.info(f"\nIndicators contribution: {diff_pct:+.2f}% MSE change")
    if diff_pct > 0:
        logger.info("  → Technical indicators IMPROVE prediction (lower MSE with full features)")
    else:
        logger.info("  → Technical indicators do NOT improve MSE (possible overfitting)")

    logger.info(f"\nResults saved to {results_path / 'a6_feature_ablation.csv'}")


if __name__ == "__main__":
    main()