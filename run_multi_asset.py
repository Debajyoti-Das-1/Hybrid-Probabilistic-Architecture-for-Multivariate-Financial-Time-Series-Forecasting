"""P0 Task 3: Multi-Asset Generalization.

Runs the exact same pipeline on multiple assets to test generalization.
Key questions: Do gate weight shifts generalize? Does ν stay heavy-tailed?
Is OBV still the top feature? Is bear MSE still ~2× sideways?

Usage:
    python run_multi_asset.py                    # All assets
    python run_multi_asset.py --assets IBM GSPC  # Specific assets
    python run_multi_asset.py --epochs 20        # Quick test
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.loader import load_raw
from src.data.preprocessing import preprocess_dataframe, compute_regime_labels
from src.data.dataset import create_dataloaders
from src.models.hybrid_model import HybridForecastModel
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics, compute_per_regime_metrics
from src.evaluation.calibration import compute_calibration
from src.xai.integrated_grads import integrated_gradients, summarize_attributions
from src.utils.config import Config
from src.utils.device import get_device

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("hybrid_ts.multi_asset")

ASSETS = {
    "IBM":  {"csv": "data/raw/IBM.csv",  "start": "1962-01-01", "end": "2025-12-31", "desc": "IBM (16K rows)"},
    "GSPC": {"csv": "data/raw/GSPC.csv", "start": "1928-01-01", "end": "2025-12-31", "desc": "S&P 500 (24K rows)"},
    "AAPL": {"csv": "data/raw/AAPL.csv", "start": "1980-01-01", "end": "2025-12-31", "desc": "Apple (11K rows)"},
    "NSEI": {"csv": "data/raw/NSEI.csv", "start": "2007-01-01", "end": "2025-12-31", "desc": "NIFTY 50 (4.5K rows)"},
    "GC_F": {"csv": "data/raw/GC_F.csv", "start": "2000-01-01", "end": "2025-12-31", "desc": "Gold Futures (6K rows)"},
}


def run_single_asset(ticker, config, device):
    """Full pipeline for one asset. Returns comprehensive metrics dict."""
    asset = ASSETS[ticker]
    config.data.ticker = ticker
    config.data.start_date = asset["start"]
    config.data.end_date = asset["end"]

    logger.info(f"\n{'='*60}")
    logger.info(f"ASSET: {asset['desc']}")
    logger.info(f"{'='*60}")

    # Data
    df_raw = load_raw(ticker, asset["start"], asset["end"], csv_path=asset["csv"])
    features_df, feature_names = preprocess_dataframe(df_raw)
    n_features = len(feature_names)
    config.model.n_feat_in = n_features

    close_col = feature_names.index("Close_logret")
    close_logret = features_df.iloc[:, close_col].values
    regime_labels = compute_regime_labels(
        close_logret, threshold=config.data.regime_threshold,
        lookahead=config.data.regime_lookahead,
    )

    features_np = features_df.values.astype(np.float32)
    n = len(features_np)
    train_end = int(n * config.data.train_frac)
    val_end = train_end + int(n * config.data.val_frac)

    target_cols = list(range(4))
    train_dl, val_dl, test_dl = create_dataloaders(
        features_np[:train_end], features_np[train_end:val_end], features_np[val_end:],
        close_logret[:train_end], close_logret[train_end:val_end], close_logret[val_end:],
        T=config.model.T, k=config.model.k, batch_size=config.training.batch_size,
        train_regime_labels=regime_labels[:train_end],
        val_regime_labels=regime_labels[train_end:val_end],
        test_regime_labels=regime_labels[val_end:],
        target_cols=target_cols,
    )

    # Train
    torch.manual_seed(42)
    np.random.seed(42)
    model = HybridForecastModel(config.model)
    model.enable_distributional_head()
    model.enable_regime_head()

    params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Parameters: {params:,}, Features: {n_features}")

    trainer = Trainer(
        model=model, config=config,
        train_loader=train_dl, val_loader=val_dl, device=device,
        checkpoint_dir=f"outputs/checkpoints/multi_{ticker}",
        log_dir=f"outputs/logs/multi_{ticker}",
    )
    trainer.train(tier_name=f"multi_{ticker}")

    # Evaluate
    model.eval()
    all_pred, all_true, all_mu, all_sigma, all_nu = [], [], [], [], []
    all_regime_pred, all_regime_true, all_gate = [], [], []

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
            if out["regime_logits"] is not None:
                all_regime_pred.append(out["regime_logits"].cpu().numpy())
                all_regime_true.append(batch["regime_label"].numpy())
            if out["gate_weights"] is not None:
                all_gate.append(out["gate_weights"].cpu().numpy())

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    result = compute_all_metrics(y_true, y_pred)
    result["asset"] = ticker
    result["n_rows"] = n
    result["n_train_windows"] = len(train_dl.dataset)

    # Distributional metrics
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

        result["coverage_90"] = float(((yt >= lo.reshape(-1)) & (yt <= hi.reshape(-1))).mean())
        result["ci_width"] = float(np.mean(hi - lo))
        result["nu_mean"] = float(nu.mean())
        result["nu_min"] = float(nu.min())
        result["nu_max"] = float(nu.max())
        result["sigma_mean"] = float(sigma.mean())

        cal = compute_calibration(y_true, mu, sigma, nu)
        result["cal_error"] = cal["calibration_error"]

    # Gate weights
    if all_gate:
        gw = np.concatenate(all_gate)
        result["gate_tcn"] = float(gw[:, :, 0].mean())
        result["gate_attn"] = float(gw[:, :, 1].mean())
        result["gate_lstm"] = float(gw[:, :, 2].mean())

    # Regime accuracy
    if all_regime_pred:
        rp = np.concatenate(all_regime_pred)
        rt = np.concatenate(all_regime_true)
        result["regime_acc"] = float((np.argmax(rp, 1) == np.argmax(rt, 1)).mean())

        # Per-regime MSE
        regime_m = compute_per_regime_metrics(y_true, y_pred, rt)
        for regime in ["bull", "bear", "sideways"]:
            result[f"mse_{regime}"] = regime_m[regime].get("mse", float("nan"))
            result[f"n_{regime}"] = regime_m[regime].get("n_samples", 0)

    # Top feature (integrated gradients on small sample)
    try:
        sample_batch = next(iter(test_dl))
        x_sample = sample_batch["x"][:4].to(device)
        tau_sample = sample_batch["tau"][:4].to(device)
        attr = integrated_gradients(model, x_sample, tau_sample, target_idx=3, n_steps=30)
        summary = summarize_attributions(attr, feature_names)
        top_idx = np.argsort(summary["feature_importance"])[::-1][0]
        result["top_feature"] = feature_names[top_idx]
        result["top_feature_importance"] = float(summary["feature_importance"][top_idx])
    except Exception as e:
        logger.warning(f"  IG failed: {e}")
        result["top_feature"] = "N/A"

    # Alpha values
    if config.model.fusion == "cross_attention":
        result["alpha_a"] = float(model.fusion.alpha_a.item())
        result["alpha_b"] = float(model.fusion.alpha_b.item())
        result["alpha_c"] = float(model.fusion.alpha_c.item())

    return result


def main():
    parser = argparse.ArgumentParser(description="Multi-Asset Generalization")
    parser.add_argument("--assets", nargs="+", default=["IBM", "GSPC"],
                        help="Assets to evaluate")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    args = parser.parse_args()

    device = get_device()
    config = Config.from_yaml("configs/default.yaml")
    config.model.fusion = "cross_attention"

    if args.epochs:
        config.training.max_epochs = args.epochs
    if args.batch:
        config.training.batch_size = args.batch

    logger.info("=" * 60)
    logger.info("MULTI-ASSET GENERALIZATION STUDY")
    logger.info(f"Assets: {args.assets}")
    logger.info("=" * 60)

    all_results = []
    for ticker in args.assets:
        if ticker not in ASSETS:
            logger.warning(f"Unknown asset {ticker}, skipping")
            continue
        import copy
        asset_config = copy.deepcopy(config)
        result = run_single_asset(ticker, asset_config, device)
        all_results.append(result)

    # Summary table
    df = pd.DataFrame(all_results)
    results_path = Path("outputs/results")
    results_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_path / "multi_asset_results.csv", index=False)

    logger.info("\n" + "=" * 80)
    logger.info("CROSS-ASSET SUMMARY")
    logger.info("=" * 80)

    header = (
        f"{'Asset':<8s} {'Rows':>7s} {'MSE':>10s} {'DirAcc':>8s} "
        f"{'Cov90':>7s} {'Width':>8s} {'ν_mean':>7s} "
        f"{'Gate(T/A/L)':>15s} {'TopFeat':>12s}"
    )
    logger.info(header)
    logger.info("-" * len(header))

    for _, r in df.iterrows():
        gate_str = f"{r.get('gate_tcn',0):.2f}/{r.get('gate_attn',0):.2f}/{r.get('gate_lstm',0):.2f}"
        logger.info(
            f"{r['asset']:<8s} {r.get('n_rows',0):>7.0f} {r['mse']:>10.6f} "
            f"{r['dir_acc']:>8.4f} {r.get('coverage_90',0):>7.4f} "
            f"{r.get('ci_width',0):>8.5f} {r.get('nu_mean',0):>7.2f} "
            f"{gate_str:>15s} {r.get('top_feature','N/A'):>12s}"
        )

    # Cross-asset analysis
    logger.info("\n--- GENERALIZATION ANALYSIS ---")

    # Q1: Gate weight pattern
    logger.info("\nQ1: Do gate weights show the same shift pattern?")
    for _, r in df.iterrows():
        dominant = "BiLSTM" if r.get("gate_lstm",0) > 0.5 else (
            "Attention" if r.get("gate_attn",0) > 0.5 else "TCN"
        )
        logger.info(f"  {r['asset']}: Dominant encoder = {dominant} "
                     f"(T={r.get('gate_tcn',0):.2f}/A={r.get('gate_attn',0):.2f}/L={r.get('gate_lstm',0):.2f})")

    # Q2: Heavy tails
    logger.info("\nQ2: Does ν converge to heavy-tail range (3-5)?")
    for _, r in df.iterrows():
        nu = r.get("nu_mean", 0)
        heavy = "YES (heavy tails)" if nu < 10 else "NO (near-Gaussian)"
        logger.info(f"  {r['asset']}: ν_mean = {nu:.2f} → {heavy}")

    # Q3: Top feature
    logger.info("\nQ3: Is OBV still the top feature?")
    for _, r in df.iterrows():
        logger.info(f"  {r['asset']}: Top feature = {r.get('top_feature', 'N/A')} "
                     f"({r.get('top_feature_importance',0):.1%})")

    # Q4: Regime difficulty
    logger.info("\nQ4: Is bear MSE still ~2× sideways?")
    for _, r in df.iterrows():
        bear = r.get("mse_bear", 0)
        sideways = r.get("mse_sideways", 0)
        ratio = bear / sideways if sideways > 0 else float("nan")
        logger.info(f"  {r['asset']}: Bear/Sideways ratio = {ratio:.2f}× "
                     f"(bear={bear:.6f}, sideways={sideways:.6f})")

    logger.info(f"\nResults saved to {results_path / 'multi_asset_results.csv'}")


if __name__ == "__main__":
    main()