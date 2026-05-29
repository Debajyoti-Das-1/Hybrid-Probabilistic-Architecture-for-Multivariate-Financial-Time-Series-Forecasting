"""Tier 2 Training Script — Probabilistic Extension.

Adds:
1. Student-t distributional head (μ, σ, ν) for calibrated confidence intervals
2. Regime classification auxiliary head (bull/bear/sideways)
3. Composite loss: MSE + λ_nll×NLL + λ_regime×RegimeCE

CHECKPOINT: Coverage of 90% CI should be ≥ 80%.
If coverage < 70%, something is wrong with the distributional head.

Usage:
    python run_tier2.py --ticker IBM
    python run_tier2.py --ticker IBM --epochs 10                # Quick test
    python run_tier2.py --ticker IBM --fusion cross_attention   # Use Tier 1.5 fusion
    python run_tier2.py --ticker IBM --fusion concat_gate       # Use Tier 1 fusion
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
from src.models.heads.distributional_head import DistributionalHead
from src.training.loss import CompositeLoss
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.calibration import compute_calibration
from src.xai.attention_viz import plot_gate_weights
from src.utils.config import Config
from src.utils.device import get_device

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hybrid_ts.run_tier2")

TICKER_DATES = {
    "IBM":   ("1962-01-01", "2025-12-31"),
    "AAPL":  ("1980-01-01", "2025-12-31"),
    "GSPC":  ("1928-01-01", "2025-12-31"),
    "NSEI":  ("2007-01-01", "2025-12-31"),
    "GC_F":  ("2000-01-01", "2025-12-31"),
}


def prepare_data(config, csv_path=None):
    """Data pipeline — same as Tier 1/1.5."""
    dc = config.data
    df_raw = load_raw(dc.ticker, dc.start_date, dc.end_date, csv_path=csv_path)
    features_df, feature_names = preprocess_dataframe(df_raw)

    close_logret_col = feature_names.index("Close_logret")
    close_logret = features_df.iloc[:, close_logret_col].values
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

    return {
        "train_dl": train_dl, "val_dl": val_dl, "test_dl": test_dl,
        "n_features": len(feature_names), "feature_names": feature_names,
        "test_regime": regime_labels[val_end:],
    }


def evaluate_tier2(model, test_dl, device):
    """Full Tier 2 evaluation: point metrics + CI + regime accuracy."""
    model.eval()
    all_preds, all_targets = [], []
    all_mu, all_sigma, all_nu = [], [], []
    all_regime_preds, all_regime_labels = [], []
    all_gate_weights = []

    with torch.no_grad():
        for batch in test_dl:
            x = batch["x"].to(device)
            tau = batch["tau"].to(device)
            outputs = model(x, tau)

            all_preds.append(outputs["point_pred"].cpu().numpy())
            all_targets.append(batch["y"].numpy())

            if outputs["mu"] is not None:
                all_mu.append(outputs["mu"].cpu().numpy())
                all_sigma.append(outputs["sigma"].cpu().numpy())
                all_nu.append(outputs["nu"].cpu().numpy())

            if outputs["regime_logits"] is not None:
                all_regime_preds.append(outputs["regime_logits"].cpu().numpy())
                all_regime_labels.append(batch["regime_label"].numpy())

            if outputs["gate_weights"] is not None:
                all_gate_weights.append(outputs["gate_weights"].cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    # Point metrics
    point_metrics = compute_all_metrics(y_true, y_pred)

    result = {"point": point_metrics}

    # Distributional metrics
    if all_mu:
        mu = np.concatenate(all_mu, axis=0)
        sigma = np.concatenate(all_sigma, axis=0)
        nu = np.concatenate(all_nu, axis=0)

        # Compute CI bounds using Student-t
        from scipy.stats import t as t_dist
        nu_clamped = np.clip(nu, 2.01, 100.0)
        sigma_clamped = np.clip(sigma, 1e-6, None)

        lower_90 = t_dist.ppf(0.05, df=nu_clamped, loc=mu, scale=sigma_clamped)
        upper_90 = t_dist.ppf(0.95, df=nu_clamped, loc=mu, scale=sigma_clamped)

        # CI metrics
        ci_metrics = compute_all_metrics(y_true, y_pred, lower_90, upper_90)
        result["ci"] = ci_metrics

        # Calibration
        cal = compute_calibration(y_true, mu, sigma, nu)
        result["calibration"] = cal

        # Distribution parameter stats
        result["dist_stats"] = {
            "mu_mean": float(mu.mean()),
            "sigma_mean": float(sigma.mean()),
            "sigma_std": float(sigma.std()),
            "nu_mean": float(nu.mean()),
            "nu_min": float(nu.min()),
            "nu_max": float(nu.max()),
        }

    # Regime accuracy
    if all_regime_preds:
        regime_pred = np.concatenate(all_regime_preds, axis=0)
        regime_label = np.concatenate(all_regime_labels, axis=0)
        pred_class = np.argmax(regime_pred, axis=1)
        true_class = np.argmax(regime_label, axis=1)
        regime_acc = (pred_class == true_class).mean()
        result["regime_accuracy"] = float(regime_acc)

    # Gate weights
    if all_gate_weights:
        gw = np.concatenate(all_gate_weights, axis=0)
        result["gate_weight_means"] = {
            "TCN": float(gw[:, :, 0].mean()),
            "Attention": float(gw[:, :, 1].mean()),
            "BiLSTM": float(gw[:, :, 2].mean()),
        }

    return result


def main():
    parser = argparse.ArgumentParser(description="Tier 2 Training")
    parser.add_argument("--ticker", type=str, default="IBM")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--fusion", type=str, default="cross_attention",
                        choices=["concat_gate", "cross_attention"],
                        help="Fusion mechanism to use")
    args = parser.parse_args()

    device = get_device()
    config = Config.from_yaml("configs/default.yaml")
    config.data.ticker = args.ticker

    safe_ticker = args.ticker.replace("^", "").replace("=", "_")
    if safe_ticker in TICKER_DATES:
        config.data.start_date, config.data.end_date = TICKER_DATES[safe_ticker]

    if args.epochs:
        config.training.max_epochs = args.epochs
    if args.batch:
        config.training.batch_size = args.batch

    # Tier 2: cross-attention + distributional + regime
    config.model.fusion = args.fusion

    csv_path = args.csv or f"data/raw/{safe_ticker}.csv"

    logger.info("=" * 60)
    logger.info("TIER 2 — PROBABILISTIC EXTENSION")
    logger.info(f"Ticker: {args.ticker} | Device: {device}")
    logger.info(f"Fusion: {args.fusion}")
    logger.info(f"Loss: MSE + {config.loss.lambda_nll}×NLL + "
                f"{config.loss.lambda_regime}×Regime")
    logger.info("=" * 60)

    # ============================================================
    # Data
    # ============================================================
    data = prepare_data(config, csv_path=csv_path)
    config.model.n_feat_in = data["n_features"]

    train_dl = data["train_dl"]
    val_dl = data["val_dl"]
    test_dl = data["test_dl"]

    # ============================================================
    # Model — enable Tier 2 heads
    # ============================================================
    torch.manual_seed(42)
    np.random.seed(42)

    model = HybridForecastModel(config.model)
    model.enable_distributional_head()
    model.enable_regime_head()

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    logger.info(f"  Distributional head: enabled (Student-t)")
    logger.info(f"  Regime head: enabled (3-class)")

    if config.model.fusion == "cross_attention":
        logger.info(
            f"  Alpha init: "
            f"a={model.fusion.alpha_a.item():.4f}, "
            f"b={model.fusion.alpha_b.item():.4f}, "
            f"c={model.fusion.alpha_c.item():.4f}"
        )

    # ============================================================
    # Train
    # ============================================================
    trainer = Trainer(
        model=model, config=config,
        train_loader=train_dl, val_loader=val_dl,
        device=device,
        checkpoint_dir="outputs/checkpoints",
        log_dir="outputs/logs",
    )
    val_metrics = trainer.train(tier_name="tier2")

    if config.model.fusion == "cross_attention":
        logger.info(
            f"  Alpha learned: "
            f"a={model.fusion.alpha_a.item():.4f}, "
            f"b={model.fusion.alpha_b.item():.4f}, "
            f"c={model.fusion.alpha_c.item():.4f}"
        )

    # ============================================================
    # Evaluate
    # ============================================================
    logger.info("\nEvaluating on test set...")
    results = evaluate_tier2(model, test_dl, device)

    # ============================================================
    # Results
    # ============================================================
    logger.info("\n" + "=" * 60)
    logger.info("TIER 2 RESULTS")
    logger.info("=" * 60)

    pm = results["point"]
    logger.info("\n--- Point Forecast Metrics ---")
    logger.info(f"  MSE:       {pm['mse']:.6f}")
    logger.info(f"  MAE:       {pm['mae']:.6f}")
    logger.info(f"  R²:        {pm['r2']:.6f}")
    logger.info(f"  Dir Acc:   {pm['dir_acc']:.4f}")

    # Per-step breakdown
    for step in range(config.model.k):
        logger.info(
            f"  Step {step+1}: MSE={pm.get(f'mse_step{step+1}', 0):.6f}, "
            f"MAE={pm.get(f'mae_step{step+1}', 0):.6f}"
        )

    if "ci" in results:
        ci = results["ci"]
        logger.info("\n--- Confidence Interval Metrics ---")
        logger.info(f"  90% CI Coverage: {ci.get('coverage_90', 0):.4f}")
        logger.info(f"  Mean CI Width:   {ci.get('interval_width', 0):.6f}")
        logger.info(f"  CRPS:            {ci.get('crps', 0):.6f}")

    if "dist_stats" in results:
        ds = results["dist_stats"]
        logger.info("\n--- Distribution Parameters ---")
        logger.info(f"  σ mean: {ds['sigma_mean']:.6f} (std={ds['sigma_std']:.6f})")
        logger.info(
            f"  ν range: [{ds['nu_min']:.2f}, {ds['nu_max']:.2f}] "
            f"(mean={ds['nu_mean']:.2f})"
        )
        if ds["nu_mean"] < 10:
            logger.info("  → Heavy tails (ν < 10): model learned fat-tail behavior")
        else:
            logger.info("  → Near-Gaussian tails (ν > 10)")

    if "regime_accuracy" in results:
        logger.info(f"\n--- Regime Classification ---")
        logger.info(f"  Accuracy: {results['regime_accuracy']:.4f}")

    if "calibration" in results:
        cal = results["calibration"]
        logger.info(f"\n--- Calibration ---")
        logger.info(f"  Mean Calibration Error: {cal['calibration_error']:.4f}")
        logger.info(f"  Nominal → Observed coverage:")
        for nom, obs in zip(cal["nominal"], cal["observed"]):
            marker = " ✓" if abs(nom - obs) < 0.05 else " ✗"
            logger.info(f"    {nom:.0%} CI → {obs:.1%} actual{marker}")

    if "gate_weight_means" in results:
        gw = results["gate_weight_means"]
        logger.info(f"\n--- Gate Weight Distribution ---")
        logger.info(f"  TCN:       {gw['TCN']:.4f}")
        logger.info(f"  Attention: {gw['Attention']:.4f}")
        logger.info(f"  BiLSTM:    {gw['BiLSTM']:.4f}")

    # ============================================================
    # CHECKPOINT GATE
    # ============================================================
    logger.info(f"\n{'─'*60}")
    logger.info("TIER 2 CHECKPOINT:")

    coverage = results.get("ci", {}).get("coverage_90", 0)
    if coverage >= 0.80:
        logger.info(
            f"✓ PASSED: 90% CI coverage = {coverage:.1%} (≥ 80% required)"
        )
        logger.info("  → Proceed to Tier 3 (conformal prediction, XAI)")
    elif coverage >= 0.70:
        logger.info(
            f"⚠ MARGINAL: 90% CI coverage = {coverage:.1%} "
            f"(70-80% range — acceptable, conformal will fix)"
        )
        logger.info("  → Proceed to Tier 3 (conformal prediction will calibrate)")
    else:
        logger.info(
            f"✗ FAILED: 90% CI coverage = {coverage:.1%} (< 70%)"
        )
        logger.info("  → Debug distributional head (check σ, ν values)")

    # Save gate weight visualization
    logger.info("\nSaving visualizations...")
    model.eval()
    with torch.no_grad():
        sample_batch = next(iter(test_dl))
        sample_out = model(
            sample_batch["x"].to(device), sample_batch["tau"].to(device)
        )
        gw_np = sample_out["gate_weights"].detach().cpu().numpy()
    plot_gate_weights(gw_np, save_dir="outputs/figures")

    # Save results
    results_path = Path("outputs/results")
    results_path.mkdir(parents=True, exist_ok=True)

    # Flatten for CSV
    flat = {}
    flat.update({f"point_{k}": v for k, v in results["point"].items()})
    if "ci" in results:
        flat.update({f"ci_{k}": v for k, v in results["ci"].items()})
    if "dist_stats" in results:
        flat.update({f"dist_{k}": v for k, v in results["dist_stats"].items()})
    if "regime_accuracy" in results:
        flat["regime_accuracy"] = results["regime_accuracy"]
    if "calibration" in results:
        flat["calibration_error"] = results["calibration"]["calibration_error"]

    pd.DataFrame([flat]).to_csv(results_path / "tier2_results.csv", index=False)
    logger.info(f"Results saved to {results_path / 'tier2_results.csv'}")


if __name__ == "__main__":
    main()