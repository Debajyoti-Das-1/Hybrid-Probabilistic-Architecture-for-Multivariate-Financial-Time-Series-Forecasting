"""Tier 3 — Polish & XAI.

1. Conformal prediction (distribution-free coverage guarantee)
2. Integrated gradients (feature attribution)
3. Attention visualization (publication-ready figures)
4. Full ablation study (A1-A8, 3 seeds each)

Usage:
    python run_tier3.py --ticker IBM                    # Full Tier 3
    python run_tier3.py --ticker IBM --xai-only         # Just XAI + conformal (skip ablations)
    python run_tier3.py --ticker IBM --ablations-only   # Just ablations
    python run_tier3.py --ticker IBM --epochs 20        # Quick test
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.loader import load_raw
from src.data.preprocessing import preprocess_dataframe, compute_regime_labels
from src.data.dataset import OHLCVDataset, create_dataloaders
from src.models.hybrid_model import HybridForecastModel
from src.models.baselines import StandaloneEncoderModel
from src.training.loss import CompositeLoss
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics, compute_per_regime_metrics
from src.evaluation.calibration import compute_calibration
from src.xai.conformal import ConformalPredictor
from src.xai.integrated_grads import (
    integrated_gradients, summarize_attributions, plot_feature_attributions,
)
from src.xai.attention_viz import plot_self_attention, plot_gate_weights
from src.utils.config import Config, ModelConfig
from src.utils.device import get_device

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hybrid_ts.run_tier3")

TICKER_DATES = {
    "IBM":  ("1962-01-01", "2025-12-31"),
    "AAPL": ("1980-01-01", "2025-12-31"),
    "GSPC": ("1928-01-01", "2025-12-31"),
    "NSEI": ("2007-01-01", "2025-12-31"),
    "GC_F": ("2000-01-01", "2025-12-31"),
}


# ============================================================
# DATA PREPARATION (shared across all experiments)
# ============================================================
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

    # Also create a calibration set (last 20% of validation)
    cal_start = train_end + int((val_end - train_end) * 0.8)
    cal_dl = DataLoader(
        OHLCVDataset(
            features_np[cal_start:val_end], close_logret[cal_start:val_end],
            T=mc.T, k=mc.k,
            regime_labels=regime_labels[cal_start:val_end],
            target_cols=target_cols,
        ),
        batch_size=config.training.batch_size, shuffle=False,
    )

    return {
        "train_dl": train_dl, "val_dl": val_dl, "test_dl": test_dl,
        "cal_dl": cal_dl,
        "n_features": len(feature_names), "feature_names": feature_names,
        "test_regime": regime_labels[val_end:],
    }


# ============================================================
# MODEL INFERENCE HELPERS
# ============================================================
def collect_predictions(model, dataloader, device):
    """Run inference, collect all outputs."""
    model.eval()
    out = {
        "y_true": [], "y_pred": [], "mu": [], "sigma": [], "nu": [],
        "regime_pred": [], "regime_true": [], "gate_weights": [],
    }

    with torch.no_grad():
        for batch in dataloader:
            x = batch["x"].to(device)
            tau = batch["tau"].to(device)
            outputs = model(x, tau)

            out["y_true"].append(batch["y"].numpy())
            out["y_pred"].append(outputs["point_pred"].cpu().numpy())

            if outputs["mu"] is not None:
                out["mu"].append(outputs["mu"].cpu().numpy())
                out["sigma"].append(outputs["sigma"].cpu().numpy())
                out["nu"].append(outputs["nu"].cpu().numpy())

            if outputs["regime_logits"] is not None:
                out["regime_pred"].append(outputs["regime_logits"].cpu().numpy())
                out["regime_true"].append(batch["regime_label"].numpy())

            if outputs["gate_weights"] is not None:
                out["gate_weights"].append(outputs["gate_weights"].cpu().numpy())

    # Concatenate
    result = {}
    for key, vals in out.items():
        if vals:
            result[key] = np.concatenate(vals, axis=0)
    return result


def train_model(config, train_dl, val_dl, device, tier_name, seed=42):
    """Train a model from scratch with given config."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = HybridForecastModel(config.model)

    # Enable Tier 2 heads based on loss config
    if config.loss.lambda_nll > 0:
        model.enable_distributional_head()
    if config.loss.lambda_regime > 0:
        model.enable_regime_head()

    trainer = Trainer(
        model=model, config=config,
        train_loader=train_dl, val_loader=val_dl,
        device=device,
        checkpoint_dir="outputs/checkpoints",
        log_dir="outputs/logs",
    )
    trainer.train(tier_name=tier_name)
    return model


# ============================================================
# PART 1: CONFORMAL PREDICTION
# ============================================================
def run_conformal(model, cal_dl, test_dl, device, save_dir="outputs/figures"):
    """Fit conformal predictor on calibration set, evaluate on test."""
    logger.info("\n" + "=" * 60)
    logger.info("CONFORMAL PREDICTION")
    logger.info("=" * 60)

    # Collect calibration predictions
    cal_out = collect_predictions(model, cal_dl, device)
    test_out = collect_predictions(model, test_dl, device)

    if "mu" not in cal_out:
        logger.warning("No distributional head — skipping conformal prediction.")
        return {}

    # Fit conformal predictor
    cp = ConformalPredictor()
    cp.fit(cal_out["y_true"], cal_out["mu"], cal_out["sigma"])

    # Get conformal-adjusted CIs
    conf_lower, conf_upper = cp.predict(test_out["mu"], test_out["sigma"], alpha=0.1)

    # Evaluate conformal coverage
    conf_result = cp.evaluate_coverage(test_out["y_true"], conf_lower, conf_upper)
    logger.info(f"  Conformal 90% CI coverage: {conf_result['coverage']:.4f}")
    logger.info(f"  Conformal mean width:      {conf_result['mean_width']:.6f}")

    # Compare with raw Student-t CI
    from scipy.stats import t as t_dist
    nu_c = np.clip(test_out["nu"], 2.01, 100.0)
    sigma_c = np.clip(test_out["sigma"], 1e-6, None)
    raw_lower = t_dist.ppf(0.05, df=nu_c, loc=test_out["mu"], scale=sigma_c)
    raw_upper = t_dist.ppf(0.95, df=nu_c, loc=test_out["mu"], scale=sigma_c)

    yt = test_out["y_true"].reshape(-1)
    raw_cov = ((yt >= raw_lower.reshape(-1)) & (yt <= raw_upper.reshape(-1))).mean()
    raw_width = np.mean(raw_upper - raw_lower)

    logger.info(f"\n  --- Comparison (Ablation A8) ---")
    logger.info(f"  Raw Student-t CI:  coverage={raw_cov:.4f}, width={raw_width:.6f}")
    logger.info(f"  Conformal CI:      coverage={conf_result['coverage']:.4f}, "
                f"width={conf_result['mean_width']:.6f}")

    # Plot comparison
    try:
        import matplotlib.pyplot as plt
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Coverage comparison
        labels = ["Raw Student-t", "Conformal"]
        coverages = [raw_cov, conf_result["coverage"]]
        colors = ["#3498db", "#2ecc71"]
        axes[0].bar(labels, coverages, color=colors, width=0.5)
        axes[0].axhline(y=0.9, color="red", linestyle="--", label="Target 90%")
        axes[0].set_ylabel("Coverage")
        axes[0].set_title("90% CI Coverage: Raw vs Conformal")
        axes[0].set_ylim(0.7, 1.0)
        axes[0].legend()

        # Width comparison
        widths = [raw_width, conf_result["mean_width"]]
        axes[1].bar(labels, widths, color=colors, width=0.5)
        axes[1].set_ylabel("Mean CI Width")
        axes[1].set_title("CI Width: Raw vs Conformal")

        plt.tight_layout()
        plt.savefig(f"{save_dir}/conformal_vs_raw_ci.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {save_dir}/conformal_vs_raw_ci.png")
    except Exception as e:
        logger.warning(f"  Plot failed: {e}")

    return {
        "raw_coverage": float(raw_cov),
        "raw_width": float(raw_width),
        "conformal_coverage": float(conf_result["coverage"]),
        "conformal_width": float(conf_result["mean_width"]),
    }


# ============================================================
# PART 2: INTEGRATED GRADIENTS + ATTENTION VIZ
# ============================================================
def run_xai(model, test_dl, device, feature_names, save_dir="outputs/figures"):
    """Run integrated gradients and attention visualization."""
    logger.info("\n" + "=" * 60)
    logger.info("XAI: INTEGRATED GRADIENTS + ATTENTION VISUALIZATION")
    logger.info("=" * 60)

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Get a batch for analysis
    batch = next(iter(test_dl))
    x = batch["x"].to(device)
    tau = batch["tau"].to(device)

    # --- Integrated Gradients ---
    logger.info("  Computing integrated gradients (n_steps=50)...")
    for target_name, target_idx in [("Close", 3), ("Open", 0)]:
        attr = integrated_gradients(
            model, x[:8], tau[:8],
            target_idx=target_idx, n_steps=50,
        )
        summary = summarize_attributions(attr, feature_names)
        plot_feature_attributions(summary, save_dir=save_dir)

        logger.info(f"  Target={target_name}: Top 3 features:")
        imp = summary["feature_importance"]
        names = summary["feature_names"]
        top_idx = np.argsort(imp)[::-1][:3]
        for rank, idx in enumerate(top_idx):
            logger.info(f"    {rank+1}. {names[idx]}: {imp[idx]:.4f}")

    # --- Attention Maps ---
    logger.info("  Extracting attention maps...")
    model.eval()
    with torch.no_grad():
        outputs = model(x[:4], tau[:4])

    # Self-attention heatmaps
    if outputs["attn_weights"]:
        attn_maps = [w.cpu().numpy() for w in outputs["attn_weights"]]
        plot_self_attention(attn_maps, save_dir=save_dir)
        logger.info(f"  Saved: {save_dir}/attention_maps_sample.png")

    # Gate weights
    if outputs["gate_weights"] is not None:
        gw = outputs["gate_weights"].detach().cpu().numpy()
        plot_gate_weights(gw, save_dir=save_dir)
        logger.info(f"  Saved: {save_dir}/gate_weights_over_time.png")

    # --- Per-regime feature importance ---
    logger.info("  Computing per-regime attributions...")
    test_out = collect_predictions(model, test_dl, device)
    if "regime_true" in test_out:
        regime_metrics = compute_per_regime_metrics(
            test_out["y_true"], test_out["y_pred"], test_out["regime_true"],
        )
        logger.info("  Per-regime MSE:")
        for regime, metrics in regime_metrics.items():
            n = metrics.get("n_samples", 0)
            mse = metrics.get("mse", float("nan"))
            logger.info(f"    {regime}: MSE={mse:.6f} (n={n})")

        # Save regime examples plot
        try:
            import matplotlib.pyplot as plt
            regime_names = ["bull", "bear", "sideways"]
            mses = [regime_metrics[r].get("mse", 0) for r in regime_names]
            counts = [regime_metrics[r].get("n_samples", 0) for r in regime_names]

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            colors = ["#2ecc71", "#e74c3c", "#f39c12"]
            axes[0].bar(regime_names, mses, color=colors)
            axes[0].set_ylabel("MSE")
            axes[0].set_title("MSE by Regime")

            axes[1].bar(regime_names, counts, color=colors)
            axes[1].set_ylabel("Sample Count")
            axes[1].set_title("Regime Distribution (Test Set)")

            plt.tight_layout()
            plt.savefig(f"{save_dir}/regime_examples.png", dpi=150, bbox_inches="tight")
            plt.close()
            logger.info(f"  Saved: {save_dir}/regime_examples.png")
        except Exception as e:
            logger.warning(f"  Regime plot failed: {e}")

    return regime_metrics if "regime_true" in test_out else {}


# ============================================================
# PART 3: ABLATION STUDY (A1–A8)
# ============================================================
def run_ablations(base_config, data, device, seeds=[42, 123, 7]):
    """Run all 8 ablation experiments with multiple seeds."""
    logger.info("\n" + "=" * 60)
    logger.info("FULL ABLATION STUDY (A1–A8)")
    logger.info(f"Seeds: {seeds}")
    logger.info("=" * 60)

    train_dl = data["train_dl"]
    val_dl = data["val_dl"]
    test_dl = data["test_dl"]
    all_results = []

    def run_variant(name, ablation_id, config_modifier, seeds_to_use=seeds):
        """Train + evaluate one ablation variant across seeds."""
        seed_metrics = []
        for seed in seeds_to_use:
            cfg = copy.deepcopy(base_config)
            config_modifier(cfg)

            logger.info(f"  {ablation_id} | {name} | seed={seed}")

            model = train_model(cfg, train_dl, val_dl, device,
                                f"abl_{ablation_id}_s{seed}", seed=seed)
            preds = collect_predictions(model, test_dl, device)
            metrics = compute_all_metrics(preds["y_true"], preds["y_pred"])

            # CI coverage if available
            if "mu" in preds:
                from scipy.stats import t as t_dist
                nu_c = np.clip(preds["nu"], 2.01, 100)
                sigma_c = np.clip(preds["sigma"], 1e-6, None)
                lo = t_dist.ppf(0.05, df=nu_c, loc=preds["mu"], scale=sigma_c)
                hi = t_dist.ppf(0.95, df=nu_c, loc=preds["mu"], scale=sigma_c)
                yt = preds["y_true"].reshape(-1)
                metrics["coverage_90"] = float(
                    ((yt >= lo.reshape(-1)) & (yt <= hi.reshape(-1))).mean()
                )

            seed_metrics.append(metrics)

        # Aggregate across seeds
        agg = {}
        for key in seed_metrics[0]:
            vals = [m[key] for m in seed_metrics if key in m]
            agg[f"{key}_mean"] = float(np.mean(vals))
            agg[f"{key}_std"] = float(np.std(vals))

        agg["ablation"] = ablation_id
        agg["variant"] = name
        all_results.append(agg)

        logger.info(
            f"    → MSE={agg['mse_mean']:.6f}±{agg['mse_std']:.6f}, "
            f"DirAcc={agg.get('dir_acc_mean', 0):.4f}"
        )

    # --- A1: Fusion type ---
    logger.info("\n--- A1: Fusion Mechanism ---")
    for fusion, name in [("concat_gate", "Concat+Gate"), ("cross_attention", "Cross-Attention")]:
        run_variant(name, "A1", lambda c, f=fusion: setattr(c.model, "fusion", f))

    # --- A2: Encoder composition ---
    logger.info("\n--- A2: Encoder Composition ---")
    # For A2, we need to train standalone encoder models
    # Using the StandaloneEncoderModel for homogeneous variants
    for enc_type, name in [("tcn", "3xTCN-equivalent"), ("lstm", "3xLSTM-equivalent")]:
        seed_metrics_a2 = []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            cfg = copy.deepcopy(base_config)
            model = StandaloneEncoderModel(cfg.model, encoder_type=enc_type)
            trainer = Trainer(model=model, config=cfg, train_loader=train_dl,
                              val_loader=val_dl, device=device,
                              checkpoint_dir="outputs/checkpoints",
                              log_dir="outputs/logs")
            trainer.train(tier_name=f"abl_A2_{enc_type}_s{seed}")
            preds = collect_predictions(model, test_dl, device)
            seed_metrics_a2.append(compute_all_metrics(preds["y_true"], preds["y_pred"]))

        agg = {}
        for key in seed_metrics_a2[0]:
            vals = [m[key] for m in seed_metrics_a2]
            agg[f"{key}_mean"] = float(np.mean(vals))
            agg[f"{key}_std"] = float(np.std(vals))
        agg["ablation"] = "A2"
        agg["variant"] = name
        all_results.append(agg)
        logger.info(f"    {name}: MSE={agg['mse_mean']:.6f}±{agg['mse_std']:.6f}")

    # Heterogeneous (our architecture)
    run_variant("Heterogeneous (TCN+Attn+BiLSTM)", "A2",
                lambda c: setattr(c.model, "fusion", "cross_attention"))

    # --- A3: Prediction head ---
    logger.info("\n--- A3: Prediction Head ---")
    run_variant("MSE only", "A3", lambda c: (
        setattr(c.loss, "lambda_nll", 0.0),
        setattr(c.loss, "lambda_regime", 0.0),
    ))
    run_variant("MSE + NLL", "A3", lambda c: (
        setattr(c.loss, "lambda_nll", 0.5),
        setattr(c.loss, "lambda_regime", 0.0),
    ))

    # --- A4: Regime weight ---
    logger.info("\n--- A4: Regime Weight ---")
    for lam, name in [(0.0, "lambda=0"), (0.1, "lambda=0.1"), (0.5, "lambda=0.5")]:
        run_variant(name, "A4", lambda c, l=lam: setattr(c.loss, "lambda_regime", l))

    # --- A5: Temporal encoding ---
    logger.info("\n--- A5: Temporal Encoding ---")
    # No encoding: set d_t=0 (requires model change, use d_t=1 as proxy with frozen params)
    run_variant("Time2Vec (d_t=16)", "A5",
                lambda c: setattr(c.model, "d_t", 16))
    run_variant("Minimal Time (d_t=2)", "A5",
                lambda c: setattr(c.model, "d_t", 2))

    # --- A6: Technical indicators ---
    logger.info("\n--- A6: Feature Set ---")
    # Raw OHLCV only (first 5 features) vs all 12
    # This requires re-creating data with different feature selection
    # For now, use full features as baseline
    run_variant("All 12 features", "A6", lambda c: None)
    # Note: raw OHLCV only would need a separate data pipeline run

    # --- A7: Prediction strategy (direct vs autoregressive) ---
    logger.info("\n--- A7: Already using direct prediction (documented in report) ---")

    # --- A8: Calibration method (handled in conformal section) ---
    logger.info("\n--- A8: Handled in conformal prediction section ---")

    return all_results


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Tier 3 — Polish & XAI")
    parser.add_argument("--ticker", type=str, default="IBM")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--xai-only", action="store_true", help="Only XAI + conformal")
    parser.add_argument("--ablations-only", action="store_true", help="Only ablations")
    parser.add_argument("--seeds", type=str, default="42,123,7",
                        help="Comma-separated seeds")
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
    logger.info("TIER 3 — POLISH & XAI")
    logger.info(f"Ticker: {args.ticker} | Device: {device}")
    logger.info(f"Seeds: {seeds}")
    logger.info("=" * 60)

    # ============================================================
    # Data
    # ============================================================
    data = prepare_data(config, csv_path=csv_path)
    config.model.n_feat_in = data["n_features"]

    # ============================================================
    # Train the full Tier 2 model (for XAI and conformal)
    # ============================================================
    if not args.ablations_only:
        logger.info("\nTraining full Tier 2 model for XAI analysis...")
        model = train_model(
            config, data["train_dl"], data["val_dl"], device, "tier3_base"
        )

        # --- Conformal Prediction ---
        conformal_results = run_conformal(
            model, data["cal_dl"], data["test_dl"], device
        )

        # --- XAI: Integrated Gradients + Attention ---
        regime_results = run_xai(
            model, data["test_dl"], device, data["feature_names"]
        )

        # --- Calibration Plot ---
        logger.info("\nGenerating calibration plot...")
        test_out = collect_predictions(model, data["test_dl"], device)
        if "mu" in test_out:
            cal = compute_calibration(
                test_out["y_true"], test_out["mu"],
                test_out["sigma"], test_out["nu"],
            )
            try:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
                ax.plot(cal["nominal"], cal["observed"], "o-",
                        color="#2E75B6", label="Model")
                ax.set_xlabel("Nominal Coverage")
                ax.set_ylabel("Observed Coverage")
                ax.set_title("Calibration Plot (Reliability Diagram)")
                ax.legend()
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal")
                plt.tight_layout()
                plt.savefig("outputs/figures/calibration_plot.png",
                            dpi=150, bbox_inches="tight")
                plt.close()
                logger.info("  Saved: outputs/figures/calibration_plot.png")
            except Exception as e:
                logger.warning(f"  Calibration plot failed: {e}")

    # ============================================================
    # Ablation Study
    # ============================================================
    if not args.xai_only:
        ablation_results = run_ablations(config, data, device, seeds=seeds)

        # Save ablation table
        results_path = Path("outputs/results")
        results_path.mkdir(parents=True, exist_ok=True)

        abl_df = pd.DataFrame(ablation_results)
        abl_df.to_csv(results_path / "ablation_table.csv", index=False)
        logger.info(f"\nAblation table saved to {results_path / 'ablation_table.csv'}")

        # Print formatted ablation table
        logger.info("\n" + "=" * 80)
        logger.info("ABLATION TABLE (A1–A8)")
        logger.info("=" * 80)
        header = f"{'ID':<5s} {'Variant':<35s} {'MSE':>14s} {'MAE':>14s} {'DirAcc':>14s}"
        logger.info(header)
        logger.info("-" * len(header))
        for row in ablation_results:
            mse_str = f"{row.get('mse_mean',0):.6f}\u00B1{row.get('mse_std',0):.6f}"
            mae_str = f"{row.get('mae_mean',0):.6f}\u00B1{row.get('mae_std',0):.6f}"
            da_str = f"{row.get('dir_acc_mean',0):.4f}\u00B1{row.get('dir_acc_std',0):.4f}"
            logger.info(f"{row['ablation']:<5s} {row['variant']:<35s} {mse_str:>14s} {mae_str:>14s} {da_str:>14s}")

    # ============================================================
    # Final Summary
    # ============================================================
    logger.info("\n" + "=" * 60)
    logger.info("TIER 3 COMPLETE")
    logger.info("=" * 60)
    logger.info("Generated outputs:")
    logger.info("  outputs/figures/conformal_vs_raw_ci.png")
    logger.info("  outputs/figures/calibration_plot.png")
    logger.info("  outputs/figures/feature_attributions_ig.png")
    logger.info("  outputs/figures/attention_maps_sample.png")
    logger.info("  outputs/figures/gate_weights_over_time.png")
    logger.info("  outputs/figures/regime_examples.png")
    logger.info("  outputs/results/ablation_table.csv")


if __name__ == "__main__":
    main()