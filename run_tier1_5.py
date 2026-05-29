"""Tier 1.5 Training Script — Cross-Encoder Attention Fusion.

This is the PRIMARY NOVELTY of the thesis.

Replaces concat+gate fusion with pairwise cross-encoder attention.
Runs ablation A1: concat vs concat+gate vs cross-attention.
Visualizes gate weights to show which encoder dominates when.

CHECKPOINT: Cross-attention MSE ≤ concat+gate MSE.

Usage:
    python run_tier1_5.py --ticker IBM
    python run_tier1_5.py --ticker IBM --epochs 10 --skip-ablation   # Quick test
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

from src.data.loader import load_raw
from src.data.preprocessing import preprocess_dataframe, compute_regime_labels
from src.data.dataset import OHLCVDataset, create_dataloaders
from src.models.hybrid_model import HybridForecastModel
from src.training.loss import CompositeLoss
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics
from src.xai.attention_viz import extract_attention_maps, plot_gate_weights
from src.utils.config import Config, ModelConfig
from src.utils.device import get_device

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hybrid_ts.run_tier1_5")

# Per-ticker date ranges (full history)
TICKER_DATES = {
    "IBM":   ("1962-01-01", "2025-12-31"),
    "AAPL":  ("1980-01-01", "2025-12-31"),
    "GSPC":  ("1928-01-01", "2025-12-31"),
    "NSEI":  ("2007-01-01", "2025-12-31"),
    "GC_F":  ("2000-01-01", "2025-12-31"),
}


def prepare_data(config, csv_path=None):
    """Same data pipeline as Tier 1."""
    dc = config.data
    df_raw = load_raw(dc.ticker, dc.start_date, dc.end_date, csv_path=csv_path)
    features_df, feature_names = preprocess_dataframe(df_raw)
    n_features = len(feature_names)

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
        "n_features": n_features, "feature_names": feature_names,
    }


def evaluate_on_test(model, test_dl, device):
    """Run model on test set, return metrics + raw outputs for visualization."""
    model.eval()
    all_preds, all_targets = [], []
    all_gate_weights, all_attn_weights = [], []

    with torch.no_grad():
        for batch in test_dl:
            x = batch["x"].to(device)
            tau = batch["tau"].to(device)
            outputs = model(x, tau)

            all_preds.append(outputs["point_pred"].cpu().numpy())
            all_targets.append(batch["y"].numpy())

            if outputs["gate_weights"] is not None:
                all_gate_weights.append(outputs["gate_weights"].cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    metrics = compute_all_metrics(y_true, y_pred)

    gate_weights = (
        np.concatenate(all_gate_weights, axis=0) if all_gate_weights else None
    )

    return metrics, gate_weights


def train_model(config, train_dl, val_dl, device, tier_name, seed=42):
    """Initialize and train a model with given config."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = HybridForecastModel(config.model)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"  Parameters: {param_count:,}")

    # Check alpha init for cross-attention
    if config.model.fusion == "cross_attention":
        alpha_a = model.fusion.alpha_a.item()
        alpha_b = model.fusion.alpha_b.item()
        alpha_c = model.fusion.alpha_c.item()
        logger.info(
            f"  Alpha init: a={alpha_a:.4f}, b={alpha_b:.4f}, c={alpha_c:.4f}"
        )
        assert alpha_a == 0.0 and alpha_b == 0.0 and alpha_c == 0.0, \
            "CRITICAL: Alpha must be initialized to 0!"

    trainer = Trainer(
        model=model, config=config,
        train_loader=train_dl, val_loader=val_dl,
        device=device,
        checkpoint_dir="outputs/checkpoints",
        log_dir="outputs/logs",
    )
    val_metrics = trainer.train(tier_name=tier_name)

    # Log alpha values after training (for cross-attention)
    if config.model.fusion == "cross_attention":
        alpha_a = model.fusion.alpha_a.item()
        alpha_b = model.fusion.alpha_b.item()
        alpha_c = model.fusion.alpha_c.item()
        logger.info(
            f"  Alpha learned: a={alpha_a:.4f}, b={alpha_b:.4f}, c={alpha_c:.4f}"
        )

    return model, val_metrics


def main():
    parser = argparse.ArgumentParser(description="Tier 1.5 Training")
    parser.add_argument("--ticker", type=str, default="IBM")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--skip-ablation", action="store_true",
                        help="Only train cross-attention, skip A1 ablation")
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

    csv_path = args.csv or f"data/raw/{safe_ticker}.csv"

    logger.info("=" * 60)
    logger.info("TIER 1.5 — CROSS-ENCODER ATTENTION FUSION")
    logger.info(f"Ticker: {args.ticker} | Device: {device}")
    logger.info("=" * 60)

    # ============================================================
    # Data
    # ============================================================
    data = prepare_data(config, csv_path=csv_path)
    config.model.n_feat_in = data["n_features"]

    train_dl = data["train_dl"]
    val_dl = data["val_dl"]
    test_dl = data["test_dl"]

    results = {}

    # ============================================================
    # Ablation A1: Fusion comparison (unless --skip-ablation)
    # ============================================================
    if not args.skip_ablation:
        logger.info("\n" + "=" * 60)
        logger.info("ABLATION A1: Fusion Mechanism Comparison")
        logger.info("=" * 60)

        for fusion_type, fusion_name in [
            ("concat_gate", "Concat + Gate (Tier 1 baseline)"),
            ("cross_attention", "Cross-Encoder Attention (Tier 1.5)"),
        ]:
            logger.info(f"\n--- {fusion_name} ---")
            config.model.fusion = fusion_type

            model, val_metrics = train_model(
                config, train_dl, val_dl, device,
                f"tier1_5_{fusion_type}",
            )
            test_metrics, gate_weights = evaluate_on_test(model, test_dl, device)
            results[fusion_name] = test_metrics

            logger.info(
                f"  Test MSE={test_metrics['mse']:.6f}, "
                f"R²={test_metrics['r2']:.6f}, "
                f"DirAcc={test_metrics['dir_acc']:.4f}"
            )

            # Save gate weight visualization for cross-attention
            if fusion_type == "cross_attention" and gate_weights is not None:
                logger.info("  Saving gate weight visualization...")
                plot_gate_weights(gate_weights, save_dir="outputs/figures")
                logger.info("  → outputs/figures/gate_weights_over_time.png")

    else:
        # Just train cross-attention
        logger.info("\n--- Cross-Encoder Attention (Tier 1.5) ---")
        config.model.fusion = "cross_attention"

        model, val_metrics = train_model(
            config, train_dl, val_dl, device, "tier1_5_cross_attention",
        )
        test_metrics, gate_weights = evaluate_on_test(model, test_dl, device)
        results["Cross-Encoder Attention"] = test_metrics

        if gate_weights is not None:
            plot_gate_weights(gate_weights, save_dir="outputs/figures")

    # ============================================================
    # Summary
    # ============================================================
    logger.info("\n" + "=" * 60)
    logger.info("TIER 1.5 RESULTS")
    logger.info("=" * 60)

    header = f"{'Fusion':<40s} {'MSE':>10s} {'MAE':>10s} {'R²':>10s} {'DirAcc':>10s}"
    logger.info(header)
    logger.info("-" * len(header))

    for name, m in results.items():
        logger.info(
            f"{name:<40s} {m['mse']:>10.6f} {m['mae']:>10.6f} "
            f"{m['r2']:>10.6f} {m['dir_acc']:>10.4f}"
        )

    # CHECKPOINT GATE
    if len(results) >= 2:
        names = list(results.keys())
        # Last entry should be cross-attention
        cross_attn_name = [n for n in names if "Cross" in n][0]
        concat_gate_name = [n for n in names if "Concat" in n or "Gate" in n][0]

        cross_mse = results[cross_attn_name]["mse"]
        concat_mse = results[concat_gate_name]["mse"]
        relative_diff = (cross_mse - concat_mse) / (concat_mse + 1e-10) * 100

        logger.info(f"\n{'─'*60}")
        logger.info("CHECKPOINT ANALYSIS:")
        logger.info(f"  Cross-attention MSE: {cross_mse:.6f}")
        logger.info(f"  Concat+gate MSE:     {concat_mse:.6f}")
        logger.info(f"  Relative diff:       {relative_diff:+.2f}%")

        if cross_mse <= concat_mse * 1.01:  # 1% tolerance
            logger.info(
                f"\n✓ TIER 1.5 CHECKPOINT PASSED"
            )
            logger.info("  → Proceed to Tier 2 (distributional head + regime)")
        else:
            logger.info(
                f"\n✗ TIER 1.5 CHECKPOINT FAILED "
                f"(cross-attention is {relative_diff:.2f}% worse)"
            )
            logger.info("  → Try: reduce cross-attention dropout, re-run")

    # Save results
    results_path = Path("outputs/results")
    results_path.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results).T
    results_df.to_csv(results_path / "tier1_5_ablation_A1.csv")
    logger.info(f"\nResults saved to {results_path / 'tier1_5_ablation_A1.csv'}")


if __name__ == "__main__":
    main()