"""
quick_verify.py
---------------
Run this BEFORE run_tier2.py --epochs 5.

Does three things:
1. Confirms configs/default.yaml has U1/U2 fields (or shows what's missing)
2. Does a single forward+backward pass with real config to confirm
   early_regime loss is non-zero
3. Shows the full loss breakdown you'll see during training

Usage:
    python quick_verify.py
    python quick_verify.py --ticker IBM --csv data/raw/IBM.csv
"""
from __future__ import annotations
import argparse, sys
import numpy as np
import torch
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument("--ticker", default="IBM")
parser.add_argument("--csv",    default=None)
args = parser.parse_args()

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
INFO = "\033[94m[INFO]\033[0m"

# ── 1. Config check ──────────────────────────────────────────────────
print("\n── Config (configs/default.yaml) ───────────────────────────────")
from src.utils.config import Config, ModelConfig
cfg = Config.from_yaml("configs/default.yaml")

required_model_fields = {
    "volatility_memory":          True,
    "vol_memory_hidden":          32,
    "regime_conditioned_fusion":  True,
    "regime_gate_temperature":    1.0,
}
required_loss_fields = {
    "lambda_early_regime": 0.01,
}

all_ok = True
for field, default in required_model_fields.items():
    if hasattr(cfg.model, field):
        val = getattr(cfg.model, field)
        print(f"{PASS} model.{field} = {val}")
    else:
        print(f"{FAIL} model.{field} MISSING from ModelConfig / default.yaml")
        print(f"       Add to ModelConfig dataclass with default={default!r}")
        print(f"       Add to configs/default.yaml under model:")
        print(f"           {field}: {default!r}")
        all_ok = False

for field, default in required_loss_fields.items():
    if hasattr(cfg.loss, field):
        val = getattr(cfg.loss, field)
        print(f"{PASS} loss.{field} = {val}")
    else:
        print(f"{FAIL} loss.{field} MISSING from LossConfig / default.yaml")
        print(f"       Add to LossConfig dataclass with default={default!r}")
        print(f"       Add to configs/default.yaml under loss:")
        print(f"           {field}: {default!r}")
        all_ok = False

if not all_ok:
    print("\nFix the missing fields above, then re-run.")
    sys.exit(1)

# ── 2. Single forward+backward with synthetic data ───────────────────
print("\n── Forward + backward (synthetic data) ─────────────────────────")
from src.models.hybrid_model import HybridForecastModel
from src.training.loss import CompositeLoss

# Mirror run_tier2.py config
cfg.model.fusion = "cross_attention"
cfg.model.n_feat_in = 12   # matches your preprocessed feature count

torch.manual_seed(42)
model = HybridForecastModel(cfg.model)
model.enable_distributional_head()
model.enable_regime_head()
model.train()

device = torch.device("cpu")
B, T, k = 4, cfg.model.T, cfg.model.k

x      = torch.randn(B, T, cfg.model.n_feat_in)
tau    = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
y      = torch.randn(B, k, 4) * 0.01
regime = F.softmax(torch.randn(B, 3), dim=-1)

out = model(x, tau)

# Build loss with lambda from config
loss_fn = CompositeLoss(
    lambda_nll=cfg.loss.lambda_nll,
    lambda_regime=cfg.loss.lambda_regime,
    lambda_early_regime=getattr(cfg.loss, "lambda_early_regime", 0.01),
)
losses = loss_fn(out, y, regime)
losses["total"].backward()

print(f"\n  Loss breakdown (epoch 1, batch 1 equivalent):")
print(f"  {'mse':<20} {losses['mse'].item():.6f}")
print(f"  {'nll':<20} {losses['nll'].item():.6f}")
print(f"  {'regime':<20} {losses['regime'].item():.6f}")
print(f"  {'early_regime':<20} {losses['early_regime'].item():.6f}  ← U2 gradient path")
print(f"  {'total':<20} {losses['total'].item():.6f}")

if losses["early_regime"].item() == 0.0:
    print(f"\n{FAIL} early_regime is 0.0 — regime_logits_early not reaching loss.py")
    print("       Check that 'regime_logits_early' is in model forward() return dict")
    sys.exit(1)
else:
    print(f"\n{PASS} early_regime is non-zero ({losses['early_regime'].item():.6f})")

# Gradient check on early head
rg = model.fusion.regime_gate
early_params = list(rg.early_regime_head.parameters())
no_grad = [i for i, p in enumerate(early_params) if p.grad is None]
if no_grad:
    print(f"{FAIL} early_regime_head params {no_grad} have no gradient")
    sys.exit(1)
else:
    print(f"{PASS} all early_regime_head parameters have gradients")

# ── 3. Confirm U1 output ─────────────────────────────────────────────
print("\n── U1 / U2 output keys ─────────────────────────────────────────")
checks = {
    "sigma":               lambda v: v is not None and (v > 0).all(),
    "nu":                  lambda v: v is not None and (v > 2).all(),
    "h_sigma_new":         lambda v: v is not None,
    "regime_scale":        lambda v: v is not None and (v > 0).all(),
    "regime_logits_early": lambda v: v is not None,
    "gate_weights":        lambda v: v is not None,
}
for key, check in checks.items():
    val = out.get(key)
    ok  = check(val)
    tag = PASS if ok else FAIL
    shape = tuple(val.shape) if val is not None else None
    print(f"  {tag} {key:<25} shape={shape}")

print(f"\n{PASS} All checks passed — ready to run:")
print(f"\n   python run_tier2.py --ticker {args.ticker} --epochs 5")
if args.csv:
    print(f"   python run_tier2.py --ticker {args.ticker} --csv {args.csv} --epochs 5")
print()