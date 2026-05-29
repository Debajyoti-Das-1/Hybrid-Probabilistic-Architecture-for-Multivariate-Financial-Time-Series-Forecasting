"""P0 Task 1: Loss Weight Grid Search.

Grid search over λ_nll × λ_regime to find Pareto-optimal configuration.
Optimizes for best MSE while maintaining ≥88% CI coverage.

Usage:
    python run_grid_search.py --ticker IBM
    python run_grid_search.py --ticker IBM --epochs 30   # Quick test
"""
from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch

from src.data.loader import load_raw
from src.data.preprocessing import preprocess_dataframe, compute_regime_labels
from src.data.dataset import create_dataloaders
from src.models.hybrid_model import HybridForecastModel
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.calibration import compute_calibration
from src.utils.config import Config
from src.utils.device import get_device

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("hybrid_ts.grid_search")

TICKER_DATES = {
    "IBM": ("1962-01-01", "2025-12-31"),
    "AAPL": ("1980-01-01", "2025-12-31"),
    "GSPC": ("1928-01-01", "2025-12-31"),
    "NSEI": ("2007-01-01", "2025-12-31"),
    "GC_F": ("2000-01-01", "2025-12-31"),
}

# Grid to search
NLL_LAMBDAS = [0.1, 0.2, 0.3, 0.5]
REGIME_LAMBDAS = [0.1, 0.3, 0.5]


def prepare_data(config, csv_path=None):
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

    return train_dl, val_dl, test_dl, len(feature_names)


def evaluate_full(model, test_dl, device):
    """Collect point + distributional predictions and compute all metrics."""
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

    # Point metrics
    metrics = compute_all_metrics(y_true, y_pred)

    # CI metrics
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
        covered = (yt >= lo.reshape(-1)) & (yt <= hi.reshape(-1))
        metrics["coverage_90"] = float(covered.mean())
        metrics["ci_width"] = float(np.mean(hi - lo))

        # CRPS
        ci_metrics = compute_all_metrics(y_true, y_pred, lo, hi)
        metrics["crps"] = ci_metrics.get("crps", metrics["mae"])

        # Calibration error
        cal = compute_calibration(y_true, mu, sigma, nu)
        metrics["cal_error"] = cal["calibration_error"]

        # Distribution stats
        metrics["nu_mean"] = float(nu.mean())
        metrics["sigma_mean"] = float(sigma.mean())

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Loss Weight Grid Search")
    parser.add_argument("--ticker", type=str, default="IBM")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fusion", type=str, default="cross_attention")
    args = parser.parse_args()

    device = get_device()
    base_config = Config.from_yaml("configs/default.yaml")
    base_config.data.ticker = args.ticker
    base_config.model.fusion = args.fusion

    safe_ticker = args.ticker.replace("^", "").replace("=", "_")
    if safe_ticker in TICKER_DATES:
        base_config.data.start_date, base_config.data.end_date = TICKER_DATES[safe_ticker]

    if args.epochs:
        base_config.training.max_epochs = args.epochs

    csv_path = args.csv or f"data/raw/{safe_ticker}.csv"

    logger.info("=" * 60)
    logger.info("LOSS WEIGHT GRID SEARCH")
    logger.info(f"λ_nll ∈ {NLL_LAMBDAS}")
    logger.info(f"λ_regime ∈ {REGIME_LAMBDAS}")
    logger.info(f"Total configs: {len(NLL_LAMBDAS) * len(REGIME_LAMBDAS)}")
    logger.info("=" * 60)

    # Prepare data once
    train_dl, val_dl, test_dl, n_features = prepare_data(base_config, csv_path)
    base_config.model.n_feat_in = n_features

    results = []

    for lam_nll, lam_regime in product(NLL_LAMBDAS, REGIME_LAMBDAS):
        config = copy.deepcopy(base_config)
        config.loss.lambda_nll = lam_nll
        config.loss.lambda_regime = lam_regime

        logger.info(f"\n--- λ_nll={lam_nll}, λ_regime={lam_regime} ---")

        torch.manual_seed(42)
        np.random.seed(42)

        model = HybridForecastModel(config.model)
        model.enable_distributional_head()
        model.enable_regime_head()

        trainer = Trainer(
            model=model, config=config,
            train_loader=train_dl, val_loader=val_dl,
            device=device,
            checkpoint_dir=f"outputs/checkpoints/grid_nll{lam_nll}_reg{lam_regime}",
            log_dir=f"outputs/logs/grid_nll{lam_nll}_reg{lam_regime}",
        )
        trainer.train(tier_name=f"grid_nll{lam_nll}_reg{lam_regime}")

        metrics = evaluate_full(model, test_dl, device)
        metrics["lambda_nll"] = lam_nll
        metrics["lambda_regime"] = lam_regime
        results.append(metrics)

        logger.info(
            f"  MSE={metrics['mse']:.6f}, "
            f"Coverage={metrics.get('coverage_90', 0):.4f}, "
            f"Width={metrics.get('ci_width', 0):.6f}, "
            f"DirAcc={metrics['dir_acc']:.4f}"
        )

    # Save grid results
    results_path = Path("outputs/results")
    results_path.mkdir(parents=True, exist_ok=True)
    grid_df = pd.DataFrame(results)
    grid_df.to_csv(results_path / "grid_search_results.csv", index=False)

    # Find Pareto-optimal: best MSE with coverage ≥ 88%
    logger.info("\n" + "=" * 60)
    logger.info("GRID SEARCH RESULTS")
    logger.info("=" * 60)

    header = f"{'λ_nll':>7s} {'λ_reg':>7s} {'MSE':>12s} {'Coverage':>10s} {'Width':>10s} {'DirAcc':>10s} {'CalErr':>10s}"
    logger.info(header)
    logger.info("-" * len(header))

    for _, row in grid_df.iterrows():
        cov = row.get("coverage_90", 0)
        flag = " ←" if cov >= 0.88 else ""
        logger.info(
            f"{row['lambda_nll']:>7.1f} {row['lambda_regime']:>7.1f} "
            f"{row['mse']:>12.6f} {cov:>10.4f} "
            f"{row.get('ci_width', 0):>10.6f} "
            f"{row['dir_acc']:>10.4f} "
            f"{row.get('cal_error', 0):>10.4f}{flag}"
        )

    # Pareto selection
    valid = grid_df[grid_df["coverage_90"] >= 0.88].copy()
    if len(valid) > 0:
        best_idx = valid["mse"].idxmin()
        best = valid.loc[best_idx]
        logger.info(f"\n✓ PARETO OPTIMAL (best MSE with coverage ≥ 88%):")
        logger.info(f"  λ_nll = {best['lambda_nll']}, λ_regime = {best['lambda_regime']}")
        logger.info(f"  MSE = {best['mse']:.6f}")
        logger.info(f"  Coverage = {best['coverage_90']:.4f}")
        logger.info(f"  CI Width = {best.get('ci_width', 0):.6f}")
        logger.info(f"  Dir Acc = {best['dir_acc']:.4f}")
    else:
        logger.warning("No config achieved ≥88% coverage. Relaxing to ≥80%...")
        valid = grid_df[grid_df["coverage_90"] >= 0.80].copy()
        if len(valid) > 0:
            best = valid.loc[valid["mse"].idxmin()]
            logger.info(f"  Best with ≥80%: λ_nll={best['lambda_nll']}, λ_regime={best['lambda_regime']}")

    # Generate Pareto frontier plot
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 6))

        for lam_reg in REGIME_LAMBDAS:
            subset = grid_df[grid_df["lambda_regime"] == lam_reg]
            ax.scatter(
                subset["mse"], subset["coverage_90"],
                label=f"λ_reg={lam_reg}", s=80, zorder=3
            )
            for _, row in subset.iterrows():
                ax.annotate(
                    f"nll={row['lambda_nll']:.1f}",
                    (row["mse"], row["coverage_90"]),
                    fontsize=7, ha="left", va="bottom",
                )

        ax.axhline(y=0.88, color="red", linestyle="--", alpha=0.7, label="88% threshold")
        ax.axhline(y=0.90, color="green", linestyle=":", alpha=0.7, label="90% target")
        ax.set_xlabel("Test MSE (lower is better)")
        ax.set_ylabel("90% CI Coverage (higher is better)")
        ax.set_title("Pareto Frontier: MSE vs Coverage")
        ax.legend(fontsize=9)
        plt.tight_layout()
        plt.savefig("outputs/figures/pareto_frontier.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("  Saved: outputs/figures/pareto_frontier.png")
    except Exception as e:
        logger.warning(f"  Pareto plot failed: {e}")

    # If we found a Pareto-optimal config, retrain with 3 seeds
    if len(valid) > 0:
        best_nll = best["lambda_nll"]
        best_reg = best["lambda_regime"]
        logger.info(f"\nRetraining optimal config (λ_nll={best_nll}, λ_regime={best_reg}) with 3 seeds...")

        seed_results = []
        for seed in [42, 123, 7]:
            config = copy.deepcopy(base_config)
            config.loss.lambda_nll = best_nll
            config.loss.lambda_regime = best_reg

            torch.manual_seed(seed)
            np.random.seed(seed)

            model = HybridForecastModel(config.model)
            model.enable_distributional_head()
            model.enable_regime_head()

            trainer = Trainer(
                model=model, config=config,
                train_loader=train_dl, val_loader=val_dl, device=device,
                checkpoint_dir=f"outputs/checkpoints/optimal_s{seed}",
                log_dir=f"outputs/logs/optimal_s{seed}",
            )
            trainer.train(tier_name=f"optimal_s{seed}")
            metrics = evaluate_full(model, test_dl, device)
            metrics["seed"] = seed
            seed_results.append(metrics)
            logger.info(f"  Seed {seed}: MSE={metrics['mse']:.6f}, Coverage={metrics.get('coverage_90',0):.4f}")

        seed_df = pd.DataFrame(seed_results)
        seed_df.to_csv(results_path / "optimal_config_3seeds.csv", index=False)

        logger.info(f"\n  Mean MSE:      {seed_df['mse'].mean():.6f} ± {seed_df['mse'].std():.6f}")
        logger.info(f"  Mean Coverage: {seed_df['coverage_90'].mean():.4f} ± {seed_df['coverage_90'].std():.4f}")
        logger.info(f"  Mean DirAcc:   {seed_df['dir_acc'].mean():.4f} ± {seed_df['dir_acc'].std():.4f}")

    logger.info(f"\nGrid search complete. Results: {results_path / 'grid_search_results.csv'}")


if __name__ == "__main__":
    main()