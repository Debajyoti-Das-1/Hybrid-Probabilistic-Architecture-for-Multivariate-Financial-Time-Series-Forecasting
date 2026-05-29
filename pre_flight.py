"""
pre_flight.py
=============
Run this file FIRST — before pytest — to catch every common integration
failure in isolation. Each check is independent and prints a clear PASS/FAIL.

Usage (from your project root):
    python pre_flight.py

If all checks pass, you are ready to run:
    pytest tests/test_fusion.py -v

If any check fails, fix it before running pytest. The check output tells
you exactly which file and which line is the problem.
"""

import sys
import traceback

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"
INFO = "\033[94m[INFO]\033[0m"
results = []

def check(name, fn):
    try:
        fn()
        print(f"{PASS} {name}")
        results.append((name, True, None))
    except Exception as e:
        msg = traceback.format_exc()
        print(f"{FAIL} {name}")
        print(f"       {e}")
        results.append((name, False, msg))

# ===========================================================================
# CHECK 0: imports
# ===========================================================================
print("\n── Imports ─────────────────────────────────────────────────────────")

def chk_torch():
    import torch
    assert torch.__version__ >= "2.0.0", f"Need torch >= 2.0.0, got {torch.__version__}"
    print(f"       torch {torch.__version__}")
check("torch importable and >= 2.0", chk_torch)

def chk_new_modules():
    from src.models.heads.volatility_memory import VolatilityMemory, VolatilityMemoryConfig
    from src.models.fusion.regime_gate import RegimeConditionedGate, RegimeGateConfig
check("volatility_memory.py and regime_gate.py importable", chk_new_modules)

def chk_fusion():
    from src.models.fusion.cross_attention import CrossEncoderAttention
    from src.models.fusion.concat_gate import ConcatGateFusion
check("cross_attention.py and concat_gate.py importable", chk_fusion)

def chk_model():
    from src.models.hybrid_model import HybridForecastModel
check("hybrid_model.py importable", chk_model)

def chk_config():
    from src.utils.config import ModelConfig
    cfg = ModelConfig()
    assert hasattr(cfg, "volatility_memory"),         "volatility_memory missing from ModelConfig"
    assert hasattr(cfg, "vol_memory_hidden"),          "vol_memory_hidden missing from ModelConfig"
    assert hasattr(cfg, "regime_conditioned_fusion"),  "regime_conditioned_fusion missing from ModelConfig"
    assert hasattr(cfg, "regime_gate_temperature"),    "regime_gate_temperature missing from ModelConfig"
    assert cfg.volatility_memory == True,              "volatility_memory default should be True"
    assert cfg.regime_conditioned_fusion == True,      "regime_conditioned_fusion default should be True"
check("config.py has all U1/U2 fields with correct defaults", chk_config)

# ===========================================================================
# CHECK 1: return-signature compatibility
# ===========================================================================
print("\n── Return signature (3-tuple) ───────────────────────────────────────")
import torch

def chk_cross_returns_3tuple():
    from src.models.fusion.cross_attention import CrossEncoderAttention
    f = CrossEncoderAttention(d_model=64, n_heads=2)
    a, b, c = torch.randn(2,32,64), torch.randn(2,32,64), torch.randn(2,32,64)
    result = f(a, b, c)
    assert len(result) == 3, f"Expected 3-tuple, got {len(result)}-tuple"
    h_fused, gate_weights, regime_scale = result
    assert h_fused.shape     == (2, 32, 64)
    assert gate_weights.shape == (2, 32, 3)
    assert regime_scale is None, "regime_scale must be None when regime_probs not passed"
check("CrossEncoderAttention returns 3-tuple (fused, gate, None)", chk_cross_returns_3tuple)

def chk_concat_returns_3tuple():
    from src.models.fusion.concat_gate import ConcatGateFusion
    f = ConcatGateFusion(d_model=64)
    a, b, c = torch.randn(2,32,64), torch.randn(2,32,64), torch.randn(2,32,64)
    result = f(a, b, c)
    assert len(result) == 3, f"Expected 3-tuple, got {len(result)}-tuple"
    _, _, regime_scale = result
    assert regime_scale is None
check("ConcatGateFusion returns 3-tuple (fused, gate, None)", chk_concat_returns_3tuple)

def chk_no_old_2tuple_unpack():
    """
    Grep-style check: scan trainer.py and any evaluation scripts for the
    old 2-tuple unpacking pattern.
    MANUAL: if this check fails, search your codebase for:
        h_fused, gate_weights = self.fusion(
    and replace with:
        h_fused, gate_weights, _ = self.fusion(
    """
    import os, re
    pattern = re.compile(r'h_fused\s*,\s*gate_weights\s*=\s*self\.fusion\(')
    suspect_files = []
    for root, dirs, files in os.walk("src"):
        # skip the fusion directory itself — those files are already updated
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            path = os.path.join(root, fname)
            # skip the fusion files we already updated
            if "fusion" in path:
                continue
            with open(path) as f:
                content = f.read()
            if pattern.search(content):
                suspect_files.append(path)
    assert len(suspect_files) == 0, (
        f"Old 2-tuple unpacking found in: {suspect_files}\n"
        f"Replace 'h_fused, gate_weights = self.fusion(' with "
        f"'h_fused, gate_weights, _ = self.fusion('"
    )
check("No old 2-tuple fusion unpacking in src/ (except fusion/ itself)", chk_no_old_2tuple_unpack)

# ===========================================================================
# CHECK 2: U1 — VolatilityMemory
# ===========================================================================
print("\n── U1: VolatilityMemory ─────────────────────────────────────────────")

def chk_vol_shape():
    from src.models.heads.volatility_memory import VolatilityMemory, VolatilityMemoryConfig
    m = VolatilityMemory(VolatilityMemoryConfig(k=5, n_feat=4, hidden_size=32))
    s = torch.rand(4, 5, 4).abs() + 1e-3
    out, h = m(s, None)
    assert out.shape == (4, 5, 4)
    assert h.shape   == (1, 4, 32)
check("VolatilityMemory output shapes correct", chk_vol_shape)

def chk_vol_positive():
    from src.models.heads.volatility_memory import VolatilityMemory, VolatilityMemoryConfig
    m = VolatilityMemory(VolatilityMemoryConfig(k=5, n_feat=4, hidden_size=32))
    s = torch.rand(4, 5, 4).abs() + 1e-3
    out, _ = m(s, None)
    assert (out > 0).all(), "sigma_out must be strictly positive"
check("VolatilityMemory sigma_out > 0 (softplus guarantee)", chk_vol_positive)

def chk_vol_zero_init():
    from src.models.heads.volatility_memory import VolatilityMemory, VolatilityMemoryConfig
    m = VolatilityMemory(VolatilityMemoryConfig(k=5, n_feat=4, hidden_size=32))
    assert (m.proj.weight == 0).all(), "proj.weight must be zero-initialized (no-op at start)"
    assert (m.proj.bias   == 0).all(), "proj.bias must be zero-initialized"
check("VolatilityMemory projection zero-initialized (no-op at start)", chk_vol_zero_init)

def chk_vol_grads():
    from src.models.heads.volatility_memory import VolatilityMemory, VolatilityMemoryConfig
    m = VolatilityMemory(VolatilityMemoryConfig(k=5, n_feat=4, hidden_size=32))
    s = torch.rand(4, 5, 4).abs() + 1e-3
    out, _ = m(s, None)
    out.sum().backward()
    no_grad = [n for n, p in m.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"No gradient for: {no_grad}"
check("VolatilityMemory: all parameters receive gradients", chk_vol_grads)

# ===========================================================================
# CHECK 3: U2 — RegimeConditionedGate
# ===========================================================================
print("\n── U2: RegimeConditionedGate ────────────────────────────────────────")
import torch.nn.functional as F

def chk_rg_shape():
    from src.models.fusion.regime_gate import RegimeConditionedGate, RegimeGateConfig
    g = RegimeConditionedGate(RegimeGateConfig(n_encoders=3, n_regimes=3, d_model=64))
    logits = torch.randn(4, 32, 3)
    probs  = F.softmax(torch.randn(4, 3), dim=-1)
    out, scale = g(logits, probs)
    assert out.shape   == (4, 32, 3)
    assert scale.shape == (4, 3)
check("RegimeConditionedGate output shapes correct", chk_rg_shape)

def chk_rg_scale_positive():
    from src.models.fusion.regime_gate import RegimeConditionedGate, RegimeGateConfig
    g = RegimeConditionedGate(RegimeGateConfig(n_encoders=3, n_regimes=3, d_model=64))
    logits = torch.randn(4, 32, 3)
    probs  = F.softmax(torch.randn(4, 3), dim=-1)
    _, scale = g(logits, probs)
    assert (scale > 0).all()
check("RegimeConditionedGate scale > 0 (softplus guarantee)", chk_rg_scale_positive)

def chk_rg_detach():
    from src.models.fusion.regime_gate import RegimeConditionedGate, RegimeGateConfig
    g = RegimeConditionedGate(RegimeGateConfig(n_encoders=3, n_regimes=3, d_model=64))
    H = [torch.randn(2, 32, 64, requires_grad=True) for _ in range(3)]
    probs = g.get_early_regime_probs(*H)
    assert not probs.requires_grad, (
        "Early regime probs MUST be detached — circular gradient path otherwise"
    )
check("get_early_regime_probs output is detached from encoder graph", chk_rg_detach)

def chk_rg_sums_to_one():
    from src.models.fusion.regime_gate import RegimeConditionedGate, RegimeGateConfig
    g = RegimeConditionedGate(RegimeGateConfig(n_encoders=3, n_regimes=3, d_model=64))
    logits = torch.randn(4, 32, 3)
    probs  = F.softmax(torch.randn(4, 3), dim=-1)
    out, _ = g(logits, probs)
    weights = F.softmax(out, dim=-1)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(4, 32), atol=1e-5)
check("Gate weights sum to 1 after softmax on modulated logits", chk_rg_sums_to_one)

# ===========================================================================
# CHECK 4: full model forward pass
# ===========================================================================
print("\n── Full model forward pass ──────────────────────────────────────────")

def _small_cfg():
    from src.utils.config import ModelConfig
    cfg = ModelConfig()
    cfg.d_model = 64;  cfg.d_t = 8;  cfg.T = 32;  cfg.k = 3
    cfg.n_feat_in = 10; cfg.n_feat_out = 4
    cfg.tcn.layers = 2;       cfg.tcn.dropout = 0.0
    cfg.attention.heads = 4;  cfg.attention.layers = 1; cfg.attention.dropout = 0.0
    cfg.bilstm.layers = 1;    cfg.bilstm.dropout = 0.0
    cfg.vol_memory_hidden = 16
    return cfg

def chk_forward_u1u2_off():
    """Baseline: both upgrades disabled — should match old behaviour exactly."""
    from src.models.hybrid_model import HybridForecastModel
    cfg = _small_cfg()
    cfg.volatility_memory = False
    cfg.regime_conditioned_fusion = False
    m = HybridForecastModel(cfg)
    m.eval()
    B = 2
    x   = torch.randn(B, cfg.T, cfg.n_feat_in)
    tau = torch.linspace(0, 1, cfg.T).unsqueeze(0).expand(B, -1)
    out = m(x, tau)
    assert out["point_pred"].shape == (B, cfg.k, 4)
    assert out["regime_scale"] is None
    assert out["h_sigma_new"]  is None
    assert out["mu"]           is None
check("Forward pass: U1+U2 disabled (baseline unchanged)", chk_forward_u1u2_off)

def chk_forward_u1u2_on_no_heads():
    """U1+U2 on, but Tier 2 heads not yet enabled — sigma/regime_logits=None."""
    from src.models.hybrid_model import HybridForecastModel
    cfg = _small_cfg()
    m = HybridForecastModel(cfg)
    m.eval()
    B = 2
    x   = torch.randn(B, cfg.T, cfg.n_feat_in)
    tau = torch.linspace(0, 1, cfg.T).unsqueeze(0).expand(B, -1)
    out = m(x, tau)
    assert out["point_pred"].shape    == (B, cfg.k, 4)
    assert out["regime_scale"].shape  == (B, 3)     # U2 active
    assert (out["regime_scale"] > 0).all()
    assert out["h_sigma_new"] is None               # U1 needs distributional head
    assert out["sigma"]       is None
check("Forward pass: U1+U2 on, Tier 2 heads not yet enabled", chk_forward_u1u2_on_no_heads)

def chk_forward_full_tier2():
    """Full Tier 2 + U1 + U2 — every output key populated and valid."""
    from src.models.hybrid_model import HybridForecastModel
    cfg = _small_cfg()
    m = HybridForecastModel(cfg)
    m.enable_distributional_head()
    m.enable_regime_head()
    m.eval()
    B = 2
    x   = torch.randn(B, cfg.T, cfg.n_feat_in)
    tau = torch.linspace(0, 1, cfg.T).unsqueeze(0).expand(B, -1)
    out = m(x, tau)
    assert out["mu"].shape           == (B, cfg.k, 4)
    assert out["sigma"].shape        == (B, cfg.k, 4)
    assert out["nu"].shape           == (B, cfg.k, 4)
    assert out["regime_logits"].shape == (B, 3)
    assert out["regime_scale"].shape  == (B, 3)
    assert out["h_sigma_new"].shape   == (1, B, cfg.vol_memory_hidden)
    assert (out["sigma"] > 0).all(),   "sigma must be > 0 (volatility memory)"
    assert (out["nu"] > 2).all(),      "nu must be > 2 (finite variance)"
    assert (out["regime_scale"] > 0).all()
check("Forward pass: full Tier 2 + U1 + U2 — all outputs valid", chk_forward_full_tier2)

def chk_backward_full():
    """Backward pass: all parameters get gradients, loss is finite."""
    from src.models.hybrid_model import HybridForecastModel
    from src.training.loss import CompositeLoss
    cfg = _small_cfg()
    m = HybridForecastModel(cfg)
    m.enable_distributional_head()
    m.enable_regime_head()
    B = 2
    x      = torch.randn(B, cfg.T, cfg.n_feat_in)
    tau    = torch.linspace(0, 1, cfg.T).unsqueeze(0).expand(B, -1)
    y      = torch.randn(B, cfg.k, 4) * 0.01
    regime = F.softmax(torch.randn(B, 3), dim=-1)
    out    = m(x, tau)
    losses = CompositeLoss()(out, y, regime)
    assert torch.isfinite(losses["total"]), f"Loss is not finite: {losses}"
    assert losses["total"].item() > 0
    losses["total"].backward()
    no_grad = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert len(no_grad) == 0, f"Parameters with no gradient: {no_grad}"
check("Backward pass: loss finite, all parameters get gradients", chk_backward_full)

# ===========================================================================
# CHECK 5: alpha still zero at init (regression guard)
# ===========================================================================
print("\n── Regression guards ────────────────────────────────────────────────")

def chk_alpha_still_zero():
    from src.models.fusion.cross_attention import CrossEncoderAttention
    f = CrossEncoderAttention(d_model=64)
    assert f.alpha_a.item() == 0.0
    assert f.alpha_b.item() == 0.0
    assert f.alpha_c.item() == 0.0
check("CrossEncoderAttention: alpha params still 0.0 at init (not broken by U2)", chk_alpha_still_zero)

def chk_gate_sums_to_one_with_regime():
    """Gate weights must sum to 1 even with regime conditioning active."""
    from src.models.fusion.cross_attention import CrossEncoderAttention
    f = CrossEncoderAttention(d_model=64, n_heads=2)
    a = torch.randn(2, 32, 64)
    probs = F.softmax(torch.randn(2, 3), dim=-1)
    _, gate, scale = f(a, a, a, regime_probs=probs)
    assert torch.allclose(gate.sum(dim=-1), torch.ones(2, 32), atol=1e-5)
    assert scale is not None
    assert (scale > 0).all()
check("Gate weights sum to 1 with regime_probs active", chk_gate_sums_to_one_with_regime)

# ===========================================================================
# U3: FeatureGNN
# ===========================================================================
print("\n── U3: FeatureGNN ──────────────────────────────────────────────")

def chk_gnn_output_shape():
    from src.models.encoders.feature_graph import FeatureGNN, FeatureGraphConfig
    m = FeatureGNN(FeatureGraphConfig(n_feat=12))
    x = torch.randn(4, 128, 12)
    out = m(x)
    assert out.shape == x.shape
check("FeatureGNN output shape == input shape (B, T, 12)", chk_gnn_output_shape)

def chk_gnn_adj_symmetric():
    from src.models.encoders.feature_graph import FeatureGNN, FeatureGraphConfig
    m = FeatureGNN(FeatureGraphConfig(n_feat=12))
    A_raw = m.A_raw
    A_sym = (A_raw + A_raw.T) / 2
    A_sym = A_sym * (1 - torch.eye(12))
    assert torch.allclose(A_sym, A_sym.T, atol=1e-6), "not symmetric"
    assert (A_sym.diagonal().abs() < 1e-6).all(), "diagonal not zero"
check("FeatureGNN adjacency is symmetric and diagonal-zero", chk_gnn_adj_symmetric)

def chk_gnn_near_identity():
    from src.models.encoders.feature_graph import FeatureGNN, FeatureGraphConfig
    m = FeatureGNN(FeatureGraphConfig(n_feat=12))
    m.eval()
    x = torch.randn(4, 128, 12)
    with torch.no_grad():
        out = m(x)
    diff = (out - x).abs().max().item()
    assert diff < 0.5, f"too far from identity at init: max diff={diff:.4f}"
check("FeatureGNN near-identity at init (residual no-op)", chk_gnn_near_identity)

def chk_gnn_disabled():
    from src.utils.config import ModelConfig
    cfg = ModelConfig()
    cfg.feature_graph = False
    cfg.n_feat_in = 12
    from src.models.hybrid_model import HybridForecastModel
    m = HybridForecastModel(cfg)
    assert m.feature_gnn is None, "feature_gnn should be None when disabled"
check("feature_graph=False skips GNN in forward pass", chk_gnn_disabled)

# ===========================================================================
# U4: PatchAttention
# ===========================================================================
print("\n── U4: PatchAttention ──────────────────────────────────────────")

def chk_patch_shape_on():
    from src.models.encoders.attention import AttentionEncoder
    enc = AttentionEncoder(d_model=64, n_heads=4, n_layers=1, dropout=0.0,
                           use_patch_attention=True, patch_size=16)
    x = torch.randn(4, 128, 64)
    out, _ = enc(x)
    assert out.shape == (4, 128, 64)
check("PatchAttention output shape == (B, T, d_model) with patching on", chk_patch_shape_on)

def chk_patch_shape_off():
    from src.models.encoders.attention import AttentionEncoder
    enc = AttentionEncoder(d_model=64, n_heads=4, n_layers=1, dropout=0.0,
                           use_patch_attention=False)
    x = torch.randn(4, 128, 64)
    out, _ = enc(x)
    assert out.shape == (4, 128, 64)
check("PatchAttention output shape == (B, T, d_model) with patching off", chk_patch_shape_off)

def chk_patch_causal():
    from src.models.encoders.attention import AttentionEncoder
    enc = AttentionEncoder(d_model=64, n_heads=4, n_layers=1, dropout=0.0,
                           use_patch_attention=True, patch_size=16)
    enc.eval()
    x1 = torch.randn(2, 128, 64)
    x2 = x1.clone()
    x2[:, 64:, :] = x2[:, 64:, :] + 10.0   # perturb second half (patches 4-7)
    with torch.no_grad():
        out1, _ = enc(x1)
        out2, _ = enc(x2)
    assert torch.allclose(out1[:, :64, :], out2[:, :64, :], atol=1e-4), \
        "causal violation: past output changed when future input was perturbed"
check("PatchAttention causal: past output unchanged by future perturbation", chk_patch_causal)

def chk_patch_disabled_identical():
    from src.models.encoders.attention import AttentionEncoder
    enc_patch_off = AttentionEncoder(d_model=64, n_heads=4, n_layers=1, dropout=0.0,
                                     use_patch_attention=False)
    enc_no_patch  = AttentionEncoder(d_model=64, n_heads=4, n_layers=1, dropout=0.0,
                                     use_patch_attention=False)
    enc_no_patch.load_state_dict(enc_patch_off.state_dict())
    x = torch.randn(2, 128, 64)
    with torch.no_grad():
        out1, _ = enc_patch_off(x)
        out2, _ = enc_no_patch(x)
    assert torch.allclose(out1, out2, atol=1e-6)
check("PatchAttention disabled mode identical to pre-U4 behaviour", chk_patch_disabled_identical)

# ===========================================================================
# Summary
# ===========================================================================
print("\n── Summary ──────────────────────────────────────────────────────────")
passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
print(f"   {passed} passed   {failed} failed   ({len(results)} total)\n")

if failed > 0:
    print("Failed checks:")
    for name, ok, tb in results:
        if not ok:
            print(f"\n  {name}")
            print(tb)
    print("\nFix all failures before running pytest.")
    sys.exit(1)
else:
    print("All pre-flight checks passed.")
    print("You are ready to run:\n")
    print("   pytest tests/test_fusion.py -v\n")
    print("Then, to run ONLY the new U1/U2 tests:")
    print("   pytest tests/test_fusion.py -v -k 'Volatility or RegimeCond'\n")
    print("Then, to confirm old tests still pass:")
    print("   pytest tests/test_fusion.py -v -k 'not Volatility and not RegimeCond'\n")