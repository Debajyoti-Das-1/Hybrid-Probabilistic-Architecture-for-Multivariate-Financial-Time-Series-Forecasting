"""pre_flight_fix.py — Verification script for fix-session-01 interventions.

Checks (no full training loop required):
  1. Optimizer has 2 param groups with correct LR ratio (TCN / others = 0.3).
  2. Gate entropy loss is non-zero and within the valid entropy range.
  3. Total loss is REDUCED by the gate entropy bonus (entropy > 0 means
     the bonus subtraction lowers total below the primary-terms sum).
  4. TCN dropout is 0.35 in the default config YAML.
  5. tcn_lr_scale is 0.3 in the default config YAML.
  6. lambda_gate_entropy is 0.05 in the default config YAML.
  7. All existing unit tests pass (regression check).

Run from the project root:
    python pre_flight_fix.py
"""
from __future__ import annotations

import subprocess
import sys
import traceback
from typing import Dict

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.hybrid_model import HybridForecastModel
from src.training.loss import CompositeLoss
from src.training.trainer import Trainer
from src.utils.config import Config

# ── Helpers ──────────────────────────────────────────────────────────────────

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def check(name: str, fn) -> bool:
    """Run a single check, print result, return True if passed."""
    try:
        fn()
        print(f"  [{PASS}] {name}")
        return True
    except Exception:
        print(f"  [{FAIL}] {name}")
        traceback.print_exc()
        return False


def _make_dummy_loader(
    cfg: Config, n_samples: int = 8
) -> DataLoader:
    """Build a minimal DataLoader that matches the Trainer's expected batch keys."""
    B  = n_samples
    T  = cfg.model.T
    NF = cfg.model.n_feat_in
    k  = cfg.model.k
    NR = 3

    x            = torch.randn(B, T, NF)
    tau          = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
    y            = torch.randn(B, k, cfg.model.n_feat_out)
    regime_label = torch.zeros(B, NR).fill_(1.0 / NR)  # uniform soft labels

    ds = TensorDataset(x, tau, y, regime_label)

    # DataLoader returns index-ordered tuples; Trainer expects named keys.
    # We wrap with a collator that converts to the expected dict format.
    def collate_fn(batch):
        xs, ts, ys, rl = zip(*batch)
        return {
            "x":            torch.stack(xs),
            "tau":          torch.stack(ts),
            "y":            torch.stack(ys),
            "regime_label": torch.stack(rl),
        }

    return DataLoader(ds, batch_size=B, collate_fn=collate_fn)


def _build_model_and_trainer(cfg: Config):
    """Instantiate model (with distributional + regime heads) and Trainer."""
    device = torch.device("cpu")
    model  = HybridForecastModel(cfg.model)
    model.enable_distributional_head()
    model.enable_regime_head()

    loader = _make_dummy_loader(cfg)
    trainer = Trainer(
        model=model,
        config=cfg,
        train_loader=loader,
        val_loader=loader,
        device=device,
        checkpoint_dir="/tmp/preflight_ckpt",
        log_dir="/tmp/preflight_logs",
    )
    return model, trainer, loader, device


# ── Checks ───────────────────────────────────────────────────────────────────

def check_1_optimizer_param_groups():
    """Optimizer has 2 param groups; TCN LR / base LR ratio ≈ 0.3."""
    cfg            = Config.from_yaml("configs/default.yaml")
    _, trainer, _, _ = _build_model_and_trainer(cfg)

    assert len(trainer.optimizer.param_groups) == 2, (
        f"Expected 2 param groups, got {len(trainer.optimizer.param_groups)}"
    )

    tcn_lr  = trainer.optimizer.param_groups[0]["lr"]
    base_lr = trainer.optimizer.param_groups[1]["lr"]
    ratio   = tcn_lr / base_lr

    assert abs(ratio - 0.3) < 0.01, (
        f"Expected TCN LR / base LR = 0.3, got {ratio:.4f} "
        f"(tcn_lr={tcn_lr:.2e}, base_lr={base_lr:.2e})"
    )


def check_2_gate_entropy_range():
    """Gate entropy loss is positive and ≤ log(3) ≈ 1.099."""
    cfg              = Config.from_yaml("configs/default.yaml")
    model, _, loader, device = _build_model_and_trainer(cfg)[:4]
    # Reconstruct criterion directly to avoid needing a full Trainer here
    criterion = CompositeLoss(
        lambda_nll=cfg.loss.lambda_nll,
        lambda_regime=cfg.loss.lambda_regime,
        lambda_early_regime=cfg.loss.lambda_early_regime,
        lambda_reg=cfg.loss.lambda_reg,
        lambda_gate_entropy=cfg.loss.lambda_gate_entropy,
    )
    model.eval()
    batch = next(iter(loader))
    x            = batch["x"].to(device)
    tau          = batch["tau"].to(device)
    y            = batch["y"].to(device)
    regime_label = batch["regime_label"].to(device)

    with torch.no_grad():
        outputs = model(x, tau)
        losses  = criterion(outputs, y, regime_label)

    assert "gate_entropy" in losses, "'gate_entropy' key missing from losses dict"

    ge = losses["gate_entropy"].item()
    assert ge > 0, f"gate_entropy should be > 0 (uniform-ish gate at init), got {ge:.6f}"

    max_entropy = torch.log(torch.tensor(3.0)).item()  # ≈ 1.0986
    assert ge <= max_entropy + 1e-4, (
        f"gate_entropy {ge:.4f} exceeds max possible entropy {max_entropy:.4f}"
    )


def check_3_entropy_bonus_reduces_total():
    """Total loss < primary-terms-only sum (entropy bonus has effect)."""
    cfg       = Config.from_yaml("configs/default.yaml")
    model, _, loader, device = _build_model_and_trainer(cfg)[:4]
    criterion = CompositeLoss(
        lambda_nll=cfg.loss.lambda_nll,
        lambda_regime=cfg.loss.lambda_regime,
        lambda_early_regime=cfg.loss.lambda_early_regime,
        lambda_reg=cfg.loss.lambda_reg,
        lambda_gate_entropy=cfg.loss.lambda_gate_entropy,
    )
    model.eval()
    batch = next(iter(loader))
    with torch.no_grad():
        outputs = model(batch["x"].to(device), batch["tau"].to(device))
        losses  = criterion(outputs, batch["y"].to(device), batch["regime_label"].to(device))

    # Primary terms (same weights as CompositeLoss but WITHOUT entropy bonus)
    loss_without_entropy = (
        losses["mse"]
        + 0.5  * losses["nll"]
        + cfg.loss.lambda_regime * losses["regime"]
    )
    assert losses["total"] < loss_without_entropy, (
        f"Expected total ({losses['total'].item():.6f}) < primary-only sum "
        f"({loss_without_entropy.item():.6f}).  Entropy bonus is not reducing total."
    )


def check_4_tcn_dropout():
    """TCN dropout is 0.35 in default config YAML."""
    cfg = Config.from_yaml("configs/default.yaml")
    assert cfg.model.tcn.dropout == 0.35, (
        f"Expected tcn.dropout=0.35, got {cfg.model.tcn.dropout}"
    )


def check_5_tcn_lr_scale():
    """tcn_lr_scale is 0.3 in default config YAML."""
    cfg = Config.from_yaml("configs/default.yaml")
    assert cfg.training.tcn_lr_scale == 0.3, (
        f"Expected tcn_lr_scale=0.3, got {cfg.training.tcn_lr_scale}"
    )


def check_6_lambda_gate_entropy():
    """lambda_gate_entropy is 0.05 in default config YAML."""
    cfg = Config.from_yaml("configs/default.yaml")
    assert cfg.loss.lambda_gate_entropy == 0.05, (
        f"Expected lambda_gate_entropy=0.05, got {cfg.loss.lambda_gate_entropy}"
    )


def check_7_existing_tests():
    """All existing unit tests pass (regression)."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q", "--tb=short"],
        capture_output=True,
        text=True,
    )
    print()  # blank line before pytest output
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    assert result.returncode == 0, (
        f"pytest exited with code {result.returncode} — see output above"
    )


# ── Main ─────────────────────────────────────────────────────────────────────

CHECKS = [
    ("Optimizer has 2 param groups with correct LR ratio",  check_1_optimizer_param_groups),
    ("Gate entropy loss is non-zero and in expected range",  check_2_gate_entropy_range),
    ("Total loss is reduced by gate entropy bonus",          check_3_entropy_bonus_reduces_total),
    ("TCN dropout is 0.35 in default config",                check_4_tcn_dropout),
    ("tcn_lr_scale is 0.3 in default config",                check_5_tcn_lr_scale),
    ("lambda_gate_entropy is 0.05 in default config",        check_6_lambda_gate_entropy),
    ("All existing tests still pass (regression)",           check_7_existing_tests),
]


if __name__ == "__main__":
    print("\n=== pre_flight_fix.py — fix-session-01 verification ===\n")
    results = [check(name, fn) for name, fn in CHECKS]
    n_pass  = sum(results)
    n_fail  = len(results) - n_pass

    print(f"\n{'='*54}")
    print(f"  {n_pass}/{len(results)} checks passed", end="")
    if n_fail == 0:
        print("  — ALL CLEAR\n")
        sys.exit(0)
    else:
        print(f"  — {n_fail} FAILED\n")
        sys.exit(1)
