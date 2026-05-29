"""P3 Task 9: Walk-Forward Cross-Validation.

5-fold expanding-window walk-forward CV with 3 seeds.
Provides uncertainty bounds on all metrics, addressing:
"Are results robust to the choice of train/val/test split?"

Fold structure (expanding window):
    Fold 1: Train [0 : N],     Val [N : N+V]
    Fold 2: Train [0 : N+V],   Val [N+V : N+2V]
    ...
The test set from the original split is NEVER used here.

Usage:
    python run_walk_forward.py --ticker IBM
    python run_walk_forward.py --ticker IBM --epochs 20 --folds 3   # Quick test
    python run_walk_forward.py --ticker IBM --folds 5 --seeds 42,123,7
"""
from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.loader import load_raw
from src.data.preprocessing import preprocess_dataframe, compute_regime_labels
from src.data.dataset import OHLCVDataset
from src.models.hybrid_model import HybridForecastModel
from src.training.loss import CompositeLoss
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.calibration import compute_calibration
from src.utils.config import Config
from src.utils.device import get_device

from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("hybrid_ts.walk_forward")

TICKER_DATES = {
    "IBM": ("1962-01-01", "2025-12-31"),
    "GSPC": ("1928-01-01", "2025-12-31"),
    "AAPL": ("1980-01-01", "2025-12-31"),
}


def prepare_full_dataset(config, csv_path=None):
    """Load and preprocess the full dataset (no splitting yet)."""
    dc = config.data
    df_raw = load_raw(dc.ticker, dc.start_date, dc.end_date, csv_path=csv_path)
    features_df, feature_names = preprocess_dataframe(df_raw)

    close_col = feature_names.index("Close_logret")
    close_logret = features_df.iloc[:, close_col].values
    regime_labels = compute_regime_labels(
        close_logret, threshold=dc.regime_threshold, lookahead=dc.regime_lookahead,
    )

    features_np = features_df.values.astype(np.float32)

    return features_np, close_logret, regime_labels, feature_names


def evaluate_model(model, test_dl, device):
    """Full evaluation: point + distributional metrics."""
    model.eval()
    all_pred, all_true = [], []
    all_mu, all_sigma, all_nu = [], [], []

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
        metrics["nu_mean"] = float(nu.mean())

        cal = compute_calibration(y_true, mu, sigma, nu)
        metrics["cal_error"] = cal["calibration_error"]

    return metrics


def run_walk_forward(
    features: np.ndarray,
    close_logret: np.ndarray,
    regime_labels: np.ndarray,
    config: Config,
    device: torch.device,
    n_folds: int = 5,
    seeds: list[int] = [42, 123, 7],
) -> pd.DataFrame:
    """Walk-forward cross-validation.

    Returns DataFrame with one row per (seed, fold).
    """
    T = config.model.T
    k = config.model.k
    N = len(features)
    target_cols = list(range(4))

    # Compute fold boundaries
    # Reserve last 15% as held-out test (never touched)
    usable_end = int(N * 0.85)
    V = (usable_end) // (n_folds + 1)  # Validation window size

    logger.info(f"  Total data: {N} rows, usable for WF-CV: {usable_end}")
    logger.info(f"  Validation window size: {V} rows per fold")
    logger.info(f"  Folds: {n_folds}, Seeds: {seeds}")

    all_results = []

    for seed in seeds:
        logger.info(f"\n  {'='*50}")
        logger.info(f"  SEED {seed}")
        logger.info(f"  {'='*50}")

        for fold in range(n_folds):
            train_end = usable_end - (n_folds - fold) * V
            val_start = train_end
            val_end = min(val_start + V, usable_end)

            if train_end < T + k + 100:
                logger.warning(f"  Fold {fold+1}: insufficient data ({train_end} rows), skipping")
                continue

            logger.info(f"\n  Fold {fold+1}/{n_folds}: "
                         f"Train [0:{train_end}] ({train_end} rows), "
                         f"Val [{val_start}:{val_end}] ({val_end - val_start} rows)")

            # Create datasets
            try:
                train_ds = OHLCVDataset(
                    features[:train_end], close_logret[:train_end],
                    T=T, k=k,
                    regime_labels=regime_labels[:train_end],
                    target_cols=target_cols,
                )
                val_ds = OHLCVDataset(
                    features[val_start:val_end], close_logret[val_start:val_end],
                    T=T, k=k,
                    regime_labels=regime_labels[val_start:val_end],
                    target_cols=target_cols,
                )
            except ValueError as e:
                logger.warning(f"  Fold {fold+1}: dataset creation failed: {e}")
                continue

            train_dl = DataLoader(
                train_ds, batch_size=config.training.batch_size,
                shuffle=False, drop_last=True,
            )
            val_dl = DataLoader(
                val_ds, batch_size=config.training.batch_size,
                shuffle=False, drop_last=False,
            )

            if len(train_dl) == 0 or len(val_dl) == 0:
                logger.warning(f"  Fold {fold+1}: empty dataloader, skipping")
                continue

            # Train from scratch
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = HybridForecastModel(config.model)
            model.enable_distributional_head()
            model.enable_regime_head()

            trainer = Trainer(
                model=model, config=config,
                train_loader=train_dl, val_loader=val_dl,
                device=device,
                checkpoint_dir=f"outputs/checkpoints/wf_s{seed}_f{fold+1}",
                log_dir=f"outputs/logs/wf_s{seed}_f{fold+1}",
            )
            trainer.train(tier_name=f"wf_s{seed}_f{fold+1}")

            # Evaluate on validation fold
            metrics = evaluate_model(model, val_dl, device)
            metrics["seed"] = seed
            metrics["fold"] = fold + 1
            metrics["train_rows"] = train_end
            metrics["val_rows"] = val_end - val_start
            all_results.append(metrics)

            logger.info(
                f"    → MSE={metrics['mse']:.6f}, "
                f"DirAcc={metrics['dir_acc']:.4f}, "
                f"Coverage={metrics.get('coverage_90', 0):.4f}"
            )

    return pd.DataFrame(all_results)


def main():
    parser = argparse.ArgumentParser(description="Walk-Forward Cross-Validation")
    parser.add_argument("--ticker", type=str, default="IBM")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=str, default="42,123,7")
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
    if args.batch:
        config.training.batch_size = args.batch

    csv_path = args.csv or f"data/raw/{safe_ticker}.csv"
    seeds = [int(s) for s in args.seeds.split(",")]

    logger.info("=" * 60)
    logger.info("WALK-FORWARD CROSS-VALIDATION")
    logger.info(f"Ticker: {args.ticker} | Folds: {args.folds} | Seeds: {seeds}")
    logger.info(f"Device: {device}")
    logger.info("=" * 60)

    # Load full dataset
    features, close_logret, regime_labels, feature_names = prepare_full_dataset(
        config, csv_path
    )
    config.model.n_feat_in = len(feature_names)
    logger.info(f"Dataset: {len(features)} rows, {len(feature_names)} features")

    # Run walk-forward CV
    results_df = run_walk_forward(
        features, close_logret, regime_labels,
        config, device,
        n_folds=args.folds, seeds=seeds,
    )

    # Save raw results
    results_path = Path("outputs/results")
    results_path.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path / "walk_forward_results.csv", index=False)

    # ============================================================
    # Summary statistics
    # ============================================================
    logger.info("\n" + "=" * 70)
    logger.info("WALK-FORWARD CROSS-VALIDATION RESULTS")
    logger.info("=" * 70)

    # Per-fold summary
    logger.info("\nPer-fold results (averaged across seeds):")
    header = f"{'Fold':>5s} {'MSE':>14s} {'MAE':>14s} {'DirAcc':>12s} {'Coverage':>12s}"
    logger.info(header)
    logger.info("-" * len(header))

    for fold in sorted(results_df["fold"].unique()):
        fold_data = results_df[results_df["fold"] == fold]
        logger.info(
            f"{fold:>5d} "
            f"{fold_data['mse'].mean():>7.6f}±{fold_data['mse'].std():>6.6f} "
            f"{fold_data['mae'].mean():>7.6f}±{fold_data['mae'].std():>6.6f} "
            f"{fold_data['dir_acc'].mean():>6.4f}±{fold_data['dir_acc'].std():>5.4f} "
            f"{fold_data.get('coverage_90', pd.Series([0])).mean():>6.4f}"
        )

    # Overall summary
    key_metrics = ["mse", "mae", "dir_acc", "r2", "coverage_90", "ci_width", "cal_error", "nu_mean"]
    logger.info("\nOverall (mean ± std across all folds × seeds):")
    for metric in key_metrics:
        if metric in results_df.columns:
            vals = results_df[metric].dropna()
            if len(vals) > 0:
                logger.info(f"  {metric:>15s}: {vals.mean():.6f} ± {vals.std():.6f}")

    # Comparison with single-split result
    logger.info("\nComparison with single chronological split:")
    wf_mse = results_df["mse"].mean()
    wf_std = results_df["mse"].std()
    logger.info(f"  Walk-forward MSE: {wf_mse:.6f} ± {wf_std:.6f}")
    logger.info(f"  (Single split MSE was ~0.000286 from Tier 2)")
    logger.info(f"  Walk-forward provides {len(results_df)} data points for uncertainty estimation")

    # ============================================================
    # Visualization
    # ============================================================
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Figure 1: MSE per fold (box plot)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # MSE by fold
        fold_groups = [results_df[results_df["fold"] == f]["mse"].values
                       for f in sorted(results_df["fold"].unique())]
        fold_labels = [f"Fold {f}" for f in sorted(results_df["fold"].unique())]

        bp1 = axes[0].boxplot(fold_groups, labels=fold_labels, patch_artist=True)
        for patch in bp1["boxes"]:
            patch.set_facecolor("#3498db")
            patch.set_alpha(0.7)
        axes[0].set_ylabel("MSE")
        axes[0].set_title("MSE by fold")
        axes[0].ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))

        # Direction accuracy by fold
        da_groups = [results_df[results_df["fold"] == f]["dir_acc"].values
                     for f in sorted(results_df["fold"].unique())]
        bp2 = axes[1].boxplot(da_groups, labels=fold_labels, patch_artist=True)
        for patch in bp2["boxes"]:
            patch.set_facecolor("#2ecc71")
            patch.set_alpha(0.7)
        axes[1].set_ylabel("Direction Accuracy")
        axes[1].set_title("Direction accuracy by fold")
        axes[1].axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Random (50%)")
        axes[1].legend(fontsize=9)

        # Coverage by fold (if available)
        if "coverage_90" in results_df.columns:
            cov_groups = [results_df[results_df["fold"] == f]["coverage_90"].dropna().values
                          for f in sorted(results_df["fold"].unique())]
            cov_groups = [g for g in cov_groups if len(g) > 0]
            if cov_groups:
                bp3 = axes[2].boxplot(cov_groups, labels=fold_labels[:len(cov_groups)],
                                       patch_artist=True)
                for patch in bp3["boxes"]:
                    patch.set_facecolor("#e74c3c")
                    patch.set_alpha(0.7)
                axes[2].set_ylabel("90% CI Coverage")
                axes[2].set_title("Coverage by fold")
                axes[2].axhline(y=0.9, color="green", linestyle="--", alpha=0.5, label="90% target")
                axes[2].legend(fontsize=9)

        plt.suptitle(
            f"Walk-Forward CV: {args.folds} folds × {len(seeds)} seeds",
            fontsize=14, fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(fig_dir / "walk_forward_boxplots.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"\nSaved: {fig_dir / 'walk_forward_boxplots.png'}")

        # Figure 2: MSE trend across folds (temporal stability)
        fig, ax = plt.subplots(figsize=(8, 4))
        for seed in seeds:
            seed_data = results_df[results_df["seed"] == seed].sort_values("fold")
            ax.plot(seed_data["fold"], seed_data["mse"],
                    "o-", label=f"Seed {seed}", alpha=0.7)

        fold_means = results_df.groupby("fold")["mse"].mean()
        ax.plot(fold_means.index, fold_means.values, "s-", color="black",
                linewidth=2, markersize=8, label="Mean", zorder=5)

        ax.set_xlabel("Fold")
        ax.set_ylabel("MSE")
        ax.set_title("MSE stability across walk-forward folds")
        ax.legend()
        ax.set_xticks(sorted(results_df["fold"].unique()))
        plt.tight_layout()
        plt.savefig(fig_dir / "walk_forward_mse_trend.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved: {fig_dir / 'walk_forward_mse_trend.png'}")

    except Exception as e:
        logger.warning(f"Visualization failed: {e}")

    logger.info(f"\nAll results saved to {results_path / 'walk_forward_results.csv'}")
    logger.info(f"Total model trains: {len(results_df)}")


if __name__ == "__main__":
    main()