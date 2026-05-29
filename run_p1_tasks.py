"""P1 Tasks 4 & 5:
- Task 4: Reconcile conformal prediction numbers (single source of truth)
- Task 5: Gate weight evolution across tiers (3-panel figure)

Usage:
    python run_p1_tasks.py --ticker IBM
    python run_p1_tasks.py --ticker IBM --epochs 20   # Quick test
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
from src.data.dataset import OHLCVDataset, create_dataloaders
from src.models.hybrid_model import HybridForecastModel
from src.training.trainer import Trainer
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.calibration import compute_calibration
from src.xai.conformal import ConformalPredictor
from src.utils.config import Config
from src.utils.device import get_device

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("hybrid_ts.p1")

TICKER_DATES = {
    "IBM": ("1962-01-01", "2025-12-31"),
    "GSPC": ("1928-01-01", "2025-12-31"),
}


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

    # Calibration set: last 20% of validation
    cal_start = train_end + int((val_end - train_end) * 0.8)
    from torch.utils.data import DataLoader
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
        "n_features": len(feature_names),
    }


def collect_outputs(model, dl, device):
    """Run inference, collect everything."""
    model.eval()
    out = {"y_true": [], "y_pred": [], "mu": [], "sigma": [], "nu": [], "gate": []}
    with torch.no_grad():
        for batch in dl:
            x = batch["x"].to(device)
            tau = batch["tau"].to(device)
            o = model(x, tau)
            out["y_true"].append(batch["y"].numpy())
            out["y_pred"].append(o["point_pred"].cpu().numpy())
            if o["mu"] is not None:
                out["mu"].append(o["mu"].cpu().numpy())
                out["sigma"].append(o["sigma"].cpu().numpy())
                out["nu"].append(o["nu"].cpu().numpy())
            if o["gate_weights"] is not None:
                out["gate"].append(o["gate_weights"].detach().cpu().numpy())
    return {k: np.concatenate(v) if v else None for k, v in out.items()}


def train_model(config, data, device, tier_name, enable_dist=True, enable_regime=True):
    """Train and return model."""
    torch.manual_seed(42)
    np.random.seed(42)
    model = HybridForecastModel(config.model)
    if enable_dist:
        model.enable_distributional_head()
    if enable_regime:
        model.enable_regime_head()

    trainer = Trainer(
        model=model, config=config,
        train_loader=data["train_dl"], val_loader=data["val_dl"],
        device=device,
        checkpoint_dir=f"outputs/checkpoints/{tier_name}",
        log_dir=f"outputs/logs/{tier_name}",
    )
    trainer.train(tier_name=tier_name)
    return model


# ============================================================
# TASK 4: CONFORMAL RECONCILIATION
# ============================================================
def task4_conformal(model, data, device, save_dir="outputs"):
    """Single source of truth for conformal prediction numbers."""
    logger.info("\n" + "=" * 60)
    logger.info("TASK 4: CONFORMAL PREDICTION RECONCILIATION")
    logger.info("=" * 60)

    fig_dir = Path(save_dir) / "figures"
    res_dir = Path(save_dir) / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # Collect calibration + test predictions from the SAME model
    cal_out = collect_outputs(model, data["cal_dl"], device)
    test_out = collect_outputs(model, data["test_dl"], device)

    if test_out["mu"] is None:
        logger.warning("No distributional head — cannot run conformal.")
        return

    from scipy.stats import t as t_dist

    # --- Raw Student-t CI ---
    nu_c = np.clip(test_out["nu"], 2.01, 100.0)
    sigma_c = np.clip(test_out["sigma"], 1e-6, None)
    raw_lo = t_dist.ppf(0.05, df=nu_c, loc=test_out["mu"], scale=sigma_c)
    raw_hi = t_dist.ppf(0.95, df=nu_c, loc=test_out["mu"], scale=sigma_c)

    yt = test_out["y_true"].reshape(-1)
    raw_cov = float(((yt >= raw_lo.reshape(-1)) & (yt <= raw_hi.reshape(-1))).mean())
    raw_width = float(np.mean(raw_hi - raw_lo))

    # --- Conformal CI ---
    cp = ConformalPredictor()
    cp.fit(cal_out["y_true"], cal_out["mu"], cal_out["sigma"])
    conf_lo, conf_hi = cp.predict(test_out["mu"], test_out["sigma"], alpha=0.1)
    conf_result = cp.evaluate_coverage(test_out["y_true"], conf_lo, conf_hi)

    # --- Full calibration curve ---
    cal = compute_calibration(test_out["y_true"], test_out["mu"],
                               test_out["sigma"], test_out["nu"])

    # === SINGLE SOURCE OF TRUTH: Save to CSV ===
    conformal_df = pd.DataFrame([{
        "method": "Raw Student-t",
        "coverage_90": raw_cov,
        "ci_width": raw_width,
    }, {
        "method": "Conformal",
        "coverage_90": conf_result["coverage"],
        "ci_width": conf_result["mean_width"],
    }])
    conformal_df.to_csv(res_dir / "conformal_results.csv", index=False)
    logger.info(f"  Saved: {res_dir / 'conformal_results.csv'}")

    # Save calibration curve data
    cal_df = pd.DataFrame({
        "nominal": cal["nominal"],
        "observed": cal["observed"],
    })
    cal_df.to_csv(res_dir / "calibration_curve.csv", index=False)

    # === Generate figures FROM the CSV (single source) ===
    # Re-read to ensure figures match CSV exactly
    conformal_df = pd.read_csv(res_dir / "conformal_results.csv")
    cal_df = pd.read_csv(res_dir / "calibration_curve.csv")

    # Figure 1: Conformal vs Raw CI
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    labels = conformal_df["method"].tolist()
    coverages = conformal_df["coverage_90"].tolist()
    widths = conformal_df["ci_width"].tolist()
    colors = ["#3498db", "#2ecc71"]

    axes[0].bar(labels, coverages, color=colors, width=0.5)
    axes[0].axhline(y=0.9, color="red", linestyle="--", linewidth=1.5, label="Target 90%")
    axes[0].set_ylabel("Coverage", fontsize=12)
    axes[0].set_title("90% CI Coverage: Raw vs Conformal", fontsize=13)
    axes[0].set_ylim(0.7, 1.0)
    axes[0].legend(fontsize=10)
    for i, v in enumerate(coverages):
        axes[0].text(i, v + 0.005, f"{v:.1%}", ha="center", fontsize=11, fontweight="bold")

    axes[1].bar(labels, widths, color=colors, width=0.5)
    axes[1].set_ylabel("Mean CI Width", fontsize=12)
    axes[1].set_title("CI Width: Raw vs Conformal", fontsize=13)
    for i, v in enumerate(widths):
        axes[1].text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(fig_dir / "conformal_vs_raw_ci.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved: {fig_dir / 'conformal_vs_raw_ci.png'}")

    # Figure 2: Calibration plot
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")
    ax.plot(cal_df["nominal"], cal_df["observed"], "o-",
            color="#2E75B6", linewidth=2, markersize=8, label="Model")
    ax.set_xlabel("Nominal Coverage", fontsize=12)
    ax.set_ylabel("Observed Coverage", fontsize=12)
    ax.set_title("Calibration Plot (Reliability Diagram)", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "calibration_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved: {fig_dir / 'calibration_plot.png'}")

    # Print results
    logger.info("\n  CONFORMAL RESULTS (from CSV — single source of truth):")
    for _, row in conformal_df.iterrows():
        logger.info(f"    {row['method']:20s}: coverage={row['coverage_90']:.4f}, width={row['ci_width']:.6f}")
    logger.info(f"  Calibration error: {cal['calibration_error']:.4f}")

    return conformal_df


# ============================================================
# TASK 5: GATE WEIGHT EVOLUTION FIGURE
# ============================================================
def task5_gate_evolution(config, data, device, save_dir="outputs/figures"):
    """Train 3 models at different tiers and generate 3-panel gate weight figure."""
    logger.info("\n" + "=" * 60)
    logger.info("TASK 5: GATE WEIGHT EVOLUTION ACROSS TIERS")
    logger.info("=" * 60)

    fig_dir = Path(save_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    gate_data = {}  # tier_name → (T, 3) mean gate weights

    # --- Panel 1: Tier 1 (MSE only, concat+gate) ---
    logger.info("\n  Training Tier 1 (MSE only)...")
    cfg_t1 = copy.deepcopy(config)
    cfg_t1.model.fusion = "concat_gate"
    cfg_t1.loss.lambda_nll = 0.0
    cfg_t1.loss.lambda_regime = 0.0

    model_t1 = train_model(cfg_t1, data, device, "p1_tier1_mse",
                            enable_dist=False, enable_regime=False)
    out_t1 = collect_outputs(model_t1, data["test_dl"], device)
    if out_t1["gate"] is not None:
        gate_data["Tier 1: MSE only\n(concat + gate)"] = out_t1["gate"].mean(axis=0)  # (T, 3)
        logger.info(f"    Gate means: TCN={out_t1['gate'][:,:,0].mean():.3f}, "
                     f"Attn={out_t1['gate'][:,:,1].mean():.3f}, "
                     f"LSTM={out_t1['gate'][:,:,2].mean():.3f}")

    # --- Panel 2: Tier 2 early (MSE+NLL+Regime, cross-attention, 10 epochs) ---
    logger.info("\n  Training Tier 2 early (10 epochs)...")
    cfg_t2e = copy.deepcopy(config)
    cfg_t2e.model.fusion = "cross_attention"
    cfg_t2e.loss.lambda_nll = 0.5
    cfg_t2e.loss.lambda_regime = 0.1
    cfg_t2e.training.max_epochs = 10
    cfg_t2e.training.early_stopping_patience = 100  # Don't early stop

    model_t2e = train_model(cfg_t2e, data, device, "p1_tier2_early")
    out_t2e = collect_outputs(model_t2e, data["test_dl"], device)
    if out_t2e["gate"] is not None:
        gate_data["Tier 2: Early training\n(10 epochs, cross-attn)"] = out_t2e["gate"].mean(axis=0)
        logger.info(f"    Gate means: TCN={out_t2e['gate'][:,:,0].mean():.3f}, "
                     f"Attn={out_t2e['gate'][:,:,1].mean():.3f}, "
                     f"LSTM={out_t2e['gate'][:,:,2].mean():.3f}")

    # --- Panel 3: Tier 2 full (MSE+NLL+Regime, cross-attention, full training) ---
    logger.info("\n  Training Tier 2 full...")
    cfg_t2f = copy.deepcopy(config)
    cfg_t2f.model.fusion = "cross_attention"
    cfg_t2f.loss.lambda_nll = 0.5
    cfg_t2f.loss.lambda_regime = 0.1

    model_t2f = train_model(cfg_t2f, data, device, "p1_tier2_full")
    out_t2f = collect_outputs(model_t2f, data["test_dl"], device)
    if out_t2f["gate"] is not None:
        gate_data["Tier 2: Full training\n(converged, cross-attn)"] = out_t2f["gate"].mean(axis=0)
        logger.info(f"    Gate means: TCN={out_t2f['gate'][:,:,0].mean():.3f}, "
                     f"Attn={out_t2f['gate'][:,:,1].mean():.3f}, "
                     f"LSTM={out_t2f['gate'][:,:,2].mean():.3f}")

    # === Generate 3-panel figure ===
    n_panels = len(gate_data)
    if n_panels == 0:
        logger.warning("  No gate weight data collected!")
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.5), sharey=True)
    if n_panels == 1:
        axes = [axes]

    encoder_names = ["TCN", "Attention", "BiLSTM"]
    colors = ["#2ecc71", "#9b59b6", "#3498db"]

    for idx, (title, gw) in enumerate(gate_data.items()):
        ax = axes[idx]
        T = gw.shape[0]

        ax.stackplot(
            range(T), gw[:, 0], gw[:, 1], gw[:, 2],
            labels=encoder_names if idx == 0 else [None]*3,
            colors=colors, alpha=0.85,
        )
        ax.set_xlim(0, T - 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Timestep", fontsize=11)
        if idx == 0:
            ax.set_ylabel("Gate Weight", fontsize=11)
        ax.set_title(title, fontsize=11, fontweight="bold")

        # Add mean percentages as text
        means = [gw[:, i].mean() for i in range(3)]
        text_str = f"TCN {means[0]:.0%} | Attn {means[1]:.0%} | LSTM {means[2]:.0%}"
        ax.text(0.5, 0.02, text_str, transform=ax.transAxes,
                fontsize=9, ha="center", color="white",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.6))

    # Single legend for all panels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3,
               fontsize=11, bbox_to_anchor=(0.5, 1.02))

    plt.suptitle("Encoder dominance shifts with loss objective",
                 fontsize=14, fontweight="bold", y=1.08)
    plt.tight_layout()
    plt.savefig(fig_dir / "gate_weight_evolution.png", dpi=150,
                bbox_inches="tight")
    plt.close()
    logger.info(f"\n  Saved: {fig_dir / 'gate_weight_evolution.png'}")

    # Also save individual panels for flexibility
    for idx, (title, gw) in enumerate(gate_data.items()):
        safe_name = title.split(":")[0].strip().lower().replace(" ", "_")
        fig_single, ax_single = plt.subplots(figsize=(10, 3.5))
        T = gw.shape[0]
        ax_single.stackplot(
            range(T), gw[:, 0], gw[:, 1], gw[:, 2],
            labels=encoder_names, colors=colors, alpha=0.85,
        )
        ax_single.set_xlim(0, T - 1)
        ax_single.set_ylim(0, 1)
        ax_single.set_xlabel("Timestep")
        ax_single.set_ylabel("Gate Weight")
        ax_single.set_title(title.replace("\n", " — "))
        ax_single.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(fig_dir / f"gate_weights_{safe_name}.png", dpi=150,
                    bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved: {fig_dir / f'gate_weights_{safe_name}.png'}")

    # Return the Tier 2 full model for Task 4 to use
    return model_t2f


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="P1 Tasks 4 & 5")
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

    logger.info("=" * 60)
    logger.info("P1 TASKS: CONFORMAL RECONCILIATION + GATE EVOLUTION")
    logger.info(f"Ticker: {args.ticker} | Device: {device}")
    logger.info("=" * 60)

    # Prepare data
    data = prepare_data(config, csv_path)
    config.model.n_feat_in = data["n_features"]

    # Task 5 first (trains 3 models, returns the Tier 2 full model)
    tier2_model = task5_gate_evolution(config, data, device)

    # Task 4 uses the Tier 2 full model from Task 5
    if tier2_model is not None:
        task4_conformal(tier2_model, data, device)

    logger.info("\n" + "=" * 60)
    logger.info("P1 TASKS COMPLETE")
    logger.info("=" * 60)
    logger.info("Generated outputs:")
    logger.info("  outputs/figures/gate_weight_evolution.png     ← KEY THESIS FIGURE")
    logger.info("  outputs/figures/gate_weights_tier_1.png")
    logger.info("  outputs/figures/gate_weights_tier_2.png")
    logger.info("  outputs/figures/conformal_vs_raw_ci.png       ← Reconciled")
    logger.info("  outputs/figures/calibration_plot.png           ← Reconciled")
    logger.info("  outputs/results/conformal_results.csv          ← Single source of truth")
    logger.info("  outputs/results/calibration_curve.csv")


if __name__ == "__main__":
    main()