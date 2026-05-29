"""
pre_flight_u3.py
================
Standalone verification script for U3 (Feature Dependency GNN).

Run this file FIRST — before pytest — to catch every common integration
failure for U3 in isolation.  Each check is independent and prints a clear
PASS/FAIL with a short explanation.

Usage (from your project root):
    python pre_flight_u3.py

If all checks pass, you are ready to run:
    pytest tests/test_encoders.py -v -k TestFeatureGNN

If any check fails, fix it before running pytest.  The check output tells
you exactly which file and which property is the problem.

Format mirrors pre_flight.py exactly.
"""

import sys
import traceback
import torch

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

import torch
import torch.nn.functional as F


def chk_torch():
    assert torch.__version__ >= "2.0.0", (
        f"Need torch >= 2.0.0, got {torch.__version__}"
    )
    print(f"       torch {torch.__version__}")


check("torch importable and >= 2.0", chk_torch)


def chk_feature_graph_importable():
    from src.models.encoders.feature_graph import FeatureGNN, FeatureGraphConfig


check("feature_graph.py importable (FeatureGNN, FeatureGraphConfig)", chk_feature_graph_importable)


def chk_config_has_u3_fields():
    from src.utils.config import ModelConfig
    cfg = ModelConfig()
    assert hasattr(cfg, "feature_graph"), \
        "feature_graph missing from ModelConfig"
    assert hasattr(cfg, "feature_graph_dropout"), \
        "feature_graph_dropout missing from ModelConfig"
    assert cfg.feature_graph is True, \
        f"feature_graph default should be True, got {cfg.feature_graph}"
    assert cfg.feature_graph_dropout == 0.1, \
        f"feature_graph_dropout default should be 0.1, got {cfg.feature_graph_dropout}"
    print(f"       feature_graph={cfg.feature_graph}, "
          f"feature_graph_dropout={cfg.feature_graph_dropout}")


check("config.py has U3 fields with correct defaults", chk_config_has_u3_fields)


def chk_hybrid_model_importable():
    from src.models.hybrid_model import HybridForecastModel


check("hybrid_model.py still importable after U3 changes", chk_hybrid_model_importable)


# ===========================================================================
# CHECK 1: FeatureGNN shape
# ===========================================================================
print("\n── Shape invariance (B, T, F) ───────────────────────────────────────")

from src.models.encoders.feature_graph import FeatureGNN, FeatureGraphConfig


def chk_shape_12():
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    x = torch.randn(4, 128, 12)
    out = gnn(x)
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"


check("FeatureGNN output shape == input shape (n_feat=12)", chk_shape_12)


def chk_shape_20():
    """n_feat_in=20 is the current ModelConfig default after preprocessing."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=20, dropout=0.0))
    x = torch.randn(4, 128, 20)
    out = gnn(x)
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"


check("FeatureGNN output shape == input shape (n_feat=20)", chk_shape_20)


def chk_shape_batch1():
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    x = torch.randn(1, 1, 12)
    out = gnn(x)
    assert out.shape == x.shape


check("FeatureGNN output shape == input shape (B=1, T=1)", chk_shape_batch1)


# ===========================================================================
# CHECK 2: Adjacency matrix properties
# ===========================================================================
print("\n── Adjacency matrix (symmetric, zero-diagonal) ─────────────────────")


def chk_adjacency_symmetric():
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    A = gnn.get_adjacency()
    assert torch.allclose(A, A.t(), atol=1e-6), (
        f"A not symmetric: max asymmetry = {(A - A.t()).abs().max().item():.2e}"
    )


check("Adjacency matrix is symmetric at init", chk_adjacency_symmetric)


def chk_adjacency_zero_diagonal():
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    A = gnn.get_adjacency()
    diag = A.diagonal()
    assert torch.allclose(diag, torch.zeros_like(diag), atol=1e-8), (
        f"Non-zero diagonal: {diag.tolist()}"
    )


check("Adjacency matrix diagonal is zero (no self-loops)", chk_adjacency_zero_diagonal)


def chk_diagonal_poison_neutralised():
    """Even if A_raw diagonal is set to large values, masking must zero it."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    with torch.no_grad():
        gnn.A_raw.data.fill_diagonal_(99.9)
    A = gnn.get_adjacency()
    diag = A.diagonal()
    assert torch.allclose(diag, torch.zeros_like(diag), atol=1e-8), (
        "Diagonal masking failed after A_raw diagonal was set to 99.9"
    )


check("Diagonal masking holds even when A_raw diagonal is non-zero", chk_diagonal_poison_neutralised)


def chk_domain_edges_nonzero():
    """Domain-knowledge edges (0,1), (6,7), (4,11) etc. should be > 0 at init."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    A = gnn.get_adjacency()
    domain_pairs = [
        (0, 1), (0, 3), (6, 7), (6, 8), (4, 11), (10, 3), (5, 3),
    ]
    for i, j in domain_pairs:
        val = A[i, j].item()
        assert val > 0, (
            f"Domain edge ({i},{j}) expected > 0 at init, got {val:.4f}"
        )
    print(f"       Sample edge weights — (0,1)={A[0,1].item():.4f}  "
          f"(6,7)={A[6,7].item():.4f}  (4,11)={A[4,11].item():.4f}")


check("Domain-knowledge edges are non-zero at init", chk_domain_edges_nonzero)


def chk_non_domain_edges_zero():
    """Non-domain pairs should remain 0.0 at init (no spurious connections)."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    A = gnn.get_adjacency()
    non_domain = [(0, 4), (0, 5), (0, 6), (1, 4), (3, 6), (9, 0)]
    for i, j in non_domain:
        val = A[i, j].item()
        assert val == 0.0, (
            f"Non-domain edge ({i},{j}) expected 0.0 at init, got {val:.4f}"
        )


check("Non-domain edges are 0.0 at init", chk_non_domain_edges_zero)


def chk_adjacency_stays_symmetric_after_grad():
    """Symmetry must hold after A_raw has been updated via backward pass."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    with torch.no_grad():
        gnn.W.weight.data += 0.01 * torch.randn_like(gnn.W.weight)

    x = torch.randn(2, 16, 12)
    gnn(x).sum().backward()

    with torch.no_grad():
        # simulate an optimizer step that modifies A_raw asymmetrically
        gnn.A_raw.data += 0.1 * torch.randn_like(gnn.A_raw)

    A = gnn.get_adjacency()
    assert torch.allclose(A, A.t(), atol=1e-6), (
        "Symmetry lost after A_raw update"
    )


check("Adjacency stays symmetric after A_raw gradient update", chk_adjacency_stays_symmetric_after_grad)


# ===========================================================================
# CHECK 3: Near-identity at initialisation
# ===========================================================================
print("\n── Near-identity at init (W=0 residual guarantee) ──────────────────")


def chk_near_identity_eval():
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    gnn.eval()
    torch.manual_seed(42)
    x = torch.randn(4, 32, 12)
    with torch.no_grad():
        out = gnn(x)
    max_diff = (out - x).abs().max().item()
    assert max_diff < 1e-5, (
        f"Module is not near-identity at init (eval mode): max_diff={max_diff:.2e}"
    )
    print(f"       max |output - input| at init = {max_diff:.2e}")


check("Module is near-identity at init (eval mode)", chk_near_identity_eval)


def chk_near_identity_train_no_dropout():
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    gnn.train()
    torch.manual_seed(42)
    x = torch.randn(4, 32, 12)
    with torch.no_grad():
        out = gnn(x)
    max_diff = (out - x).abs().max().item()
    assert max_diff < 1e-5, (
        f"Module is not near-identity at init (train, dropout=0): max_diff={max_diff:.2e}"
    )


check("Module is near-identity at init (train mode, dropout=0)", chk_near_identity_train_no_dropout)


def chk_W_zero_at_init():
    """Explicit check that W.weight and W.bias are zero at construction."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12))
    assert (gnn.W.weight == 0).all(), "W.weight must be zero-initialized"
    assert (gnn.W.bias == 0).all(),   "W.bias must be zero-initialized"


check("W.weight and W.bias are zero-initialized", chk_W_zero_at_init)


# ===========================================================================
# CHECK 4: Gradient flow
# ===========================================================================
print("\n── Gradient flow ────────────────────────────────────────────────────")


def chk_all_params_receive_gradients():
    """All parameters (A_raw, W.weight, W.bias) must receive gradients."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    # Perturb W so GCN output is non-zero (necessary for W grad)
    with torch.no_grad():
        gnn.W.weight.data += 0.01 * torch.randn_like(gnn.W.weight)

    x = torch.randn(4, 32, 12)
    out = gnn(x)
    out.sum().backward()

    no_grad = [name for name, p in gnn.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"No gradient for: {no_grad}"
    print(f"       Params with grad: "
          f"A_raw={gnn.A_raw.grad is not None}, "
          f"W.weight={gnn.W.weight.grad is not None}, "
          f"W.bias={gnn.W.bias.grad is not None}")


check("All FeatureGNN parameters receive gradients", chk_all_params_receive_gradients)


def chk_a_raw_grad_non_zero():
    """A_raw gradient must be non-zero so the adjacency can actually learn."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    with torch.no_grad():
        gnn.W.weight.data += 0.01 * torch.randn_like(gnn.W.weight)

    x = torch.randn(4, 32, 12)
    gnn(x).sum().backward()

    grad_norm = gnn.A_raw.grad.abs().sum().item()
    assert grad_norm > 0, (
        f"A_raw gradient is all-zero — adjacency cannot be learned"
    )
    print(f"       A_raw grad L1 norm = {grad_norm:.4f}")


check("A_raw receives non-zero gradients (adjacency is learnable)", chk_a_raw_grad_non_zero)


# ===========================================================================
# CHECK 5: Backward compatibility — feature_graph=False
# ===========================================================================
print("\n── Backward compatibility (feature_graph=False) ─────────────────────")


def _small_cfg_no_gnn():
    from src.utils.config import ModelConfig
    cfg = ModelConfig()
    cfg.feature_graph = False
    cfg.d_model = 64
    cfg.d_t = 8
    cfg.T = 16
    cfg.k = 3
    cfg.n_feat_in = 12
    cfg.n_feat_out = 4
    cfg.tcn.layers = 2
    cfg.tcn.dropout = 0.0
    cfg.attention.heads = 4
    cfg.attention.layers = 1
    cfg.attention.dropout = 0.0
    cfg.bilstm.layers = 1
    cfg.bilstm.dropout = 0.0
    cfg.vol_memory_hidden = 16
    return cfg


def chk_feature_gnn_is_none_when_disabled():
    from src.models.hybrid_model import HybridForecastModel
    cfg = _small_cfg_no_gnn()
    cfg.volatility_memory = False
    cfg.regime_conditioned_fusion = False
    m = HybridForecastModel(cfg)
    assert m.feature_gnn is None, (
        "feature_gnn must be None when config.feature_graph=False"
    )


check("feature_gnn is None when config.feature_graph=False", chk_feature_gnn_is_none_when_disabled)


def chk_forward_passes_with_gnn_off():
    from src.models.hybrid_model import HybridForecastModel
    cfg = _small_cfg_no_gnn()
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


check("Forward pass succeeds with feature_graph=False (baseline unchanged)", chk_forward_passes_with_gnn_off)


# ===========================================================================
# CHECK 6: Full model forward — feature_graph=True
# ===========================================================================
print("\n── Full model forward pass with FeatureGNN ──────────────────────────")


def _small_cfg_with_gnn():
    from src.utils.config import ModelConfig
    cfg = ModelConfig()
    cfg.feature_graph = True
    cfg.feature_graph_dropout = 0.0
    cfg.d_model = 64
    cfg.d_t = 8
    cfg.T = 16
    cfg.k = 3
    cfg.n_feat_in = 12
    cfg.n_feat_out = 4
    cfg.tcn.layers = 2
    cfg.tcn.dropout = 0.0
    cfg.attention.heads = 4
    cfg.attention.layers = 1
    cfg.attention.dropout = 0.0
    cfg.bilstm.layers = 1
    cfg.bilstm.dropout = 0.0
    cfg.vol_memory_hidden = 16
    return cfg


def chk_feature_gnn_instantiated():
    from src.models.hybrid_model import HybridForecastModel
    from src.models.encoders.feature_graph import FeatureGNN
    cfg = _small_cfg_with_gnn()
    cfg.volatility_memory = False
    cfg.regime_conditioned_fusion = False
    m = HybridForecastModel(cfg)
    assert m.feature_gnn is not None, (
        "feature_gnn should be instantiated when config.feature_graph=True"
    )
    assert isinstance(m.feature_gnn, FeatureGNN)
    print(f"       {m.feature_gnn}")


check("HybridForecastModel instantiates FeatureGNN when feature_graph=True", chk_feature_gnn_instantiated)


def chk_forward_with_gnn_on_no_tier2():
    from src.models.hybrid_model import HybridForecastModel
    cfg = _small_cfg_with_gnn()
    cfg.volatility_memory = False
    cfg.regime_conditioned_fusion = False
    m = HybridForecastModel(cfg)
    m.eval()
    B = 2
    x   = torch.randn(B, cfg.T, cfg.n_feat_in)
    tau = torch.linspace(0, 1, cfg.T).unsqueeze(0).expand(B, -1)
    out = m(x, tau)
    assert out["point_pred"].shape == (B, cfg.k, 4)
    assert out["mu"] is None
    assert out["sigma"] is None


check("Forward pass with feature_graph=True, Tier 2 heads disabled", chk_forward_with_gnn_on_no_tier2)


def chk_forward_with_gnn_u1u2_on():
    from src.models.hybrid_model import HybridForecastModel
    cfg = _small_cfg_with_gnn()
    m = HybridForecastModel(cfg)
    m.enable_distributional_head()
    m.enable_regime_head()
    m.eval()
    B = 2
    x   = torch.randn(B, cfg.T, cfg.n_feat_in)
    tau = torch.linspace(0, 1, cfg.T).unsqueeze(0).expand(B, -1)
    out = m(x, tau)
    assert out["point_pred"].shape    == (B, cfg.k, 4)
    assert out["mu"].shape            == (B, cfg.k, 4)
    assert out["sigma"].shape         == (B, cfg.k, 4)
    assert out["nu"].shape            == (B, cfg.k, 4)
    assert out["regime_logits"].shape == (B, 3)
    assert out["regime_scale"].shape  == (B, 3)
    assert out["h_sigma_new"].shape   == (1, B, cfg.vol_memory_hidden)
    assert (out["sigma"] > 0).all(),   "sigma must be > 0"
    assert (out["nu"] > 2).all(),      "nu must be > 2 (finite variance)"


check("Forward pass: feature_graph=True + U1 + U2 + full Tier 2 — all outputs valid", chk_forward_with_gnn_u1u2_on)


def chk_backward_with_gnn():
    """Backward pass: loss finite, all parameters receive gradients (incl. A_raw)."""
    from src.models.hybrid_model import HybridForecastModel
    from src.training.loss import CompositeLoss
    cfg = _small_cfg_with_gnn()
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
    no_grad = [
        name for name, p in m.named_parameters()
        if p.requires_grad and p.grad is None
    ]
    assert len(no_grad) == 0, f"Parameters with no gradient: {no_grad}"
    # Specifically verify A_raw got a gradient
    assert m.feature_gnn.A_raw.grad is not None, "A_raw has no gradient"
    print(f"       A_raw grad L1 norm = "
          f"{m.feature_gnn.A_raw.grad.abs().sum().item():.4f}")


check("Backward pass with FeatureGNN: loss finite, all params get gradients", chk_backward_with_gnn)


# ===========================================================================
# CHECK 7: Near-identity at init — full model output comparison
# ===========================================================================
print("\n── Full model near-identity (GNN on vs off at init) ─────────────────")


def chk_model_near_identity_gnn_on_vs_off():
    """With shared weights, model+GNN output ≈ model-only output at init."""
    from src.models.hybrid_model import HybridForecastModel

    def _make_cfg(gnn_on):
        cfg = _small_cfg_with_gnn()
        cfg.feature_graph = gnn_on
        cfg.feature_graph_dropout = 0.0
        cfg.volatility_memory = False
        cfg.regime_conditioned_fusion = False
        return cfg

    torch.manual_seed(42)
    m_off = HybridForecastModel(_make_cfg(False))

    torch.manual_seed(42)
    m_on  = HybridForecastModel(_make_cfg(True))

    # Copy all shared (non-GNN) weights from m_off → m_on BY NAME.
    # model_on has extra feature_gnn entries; zip() would misalign all
    # subsequent parameters — use state_dict for a name-keyed copy instead.
    with torch.no_grad():
        sd_off = m_off.state_dict()
        sd_on  = m_on.state_dict()
        for name in sd_on:
            if "feature_gnn" not in name and name in sd_off:
                sd_on[name].copy_(sd_off[name])
        m_on.load_state_dict(sd_on)

    B = 2
    torch.manual_seed(0)
    x   = torch.randn(B, 16, 12)
    tau = torch.linspace(0, 1, 16).unsqueeze(0).expand(B, -1)

    m_off.eval(); m_on.eval()
    with torch.no_grad():
        diff = (
            m_off(x, tau)["point_pred"] - m_on(x, tau)["point_pred"]
        ).abs().max().item()

    assert diff < 1e-4, (
        f"Full model output differs too much with GNN on vs off at init: {diff:.2e}"
    )
    print(f"       max |output_gnn_off - output_gnn_on| at init = {diff:.2e}")


check("Full model output ≈ identical with GNN on vs off at init", chk_model_near_identity_gnn_on_vs_off)


# ===========================================================================
# CHECK 8: extra_repr and get_adjacency helpers
# ===========================================================================
print("\n── Module helpers ───────────────────────────────────────────────────")


def chk_extra_repr():
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.1))
    r = repr(gnn)
    assert "n_feat=12" in r
    assert "domain_edges=" in r
    print(f"       extra_repr: {gnn.extra_repr()}")


check("extra_repr contains expected fields", chk_extra_repr)


def chk_get_adjacency_returns_clone():
    """get_adjacency() must return a detached clone — modifications must not affect A_raw."""
    gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
    A = gnn.get_adjacency()
    A_before = gnn.A_raw.data.clone()
    A += 999.9              # modify the returned tensor
    A_after = gnn.A_raw.data.clone()
    assert torch.allclose(A_before, A_after), (
        "get_adjacency() returned a view into A_raw — modifications affected the parameter"
    )


check("get_adjacency() returns a detached clone (not a view)", chk_get_adjacency_returns_clone)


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
    print("All U3 pre-flight checks passed.")
    print("You are ready to run:\n")
    print("   pytest tests/test_encoders.py -v -k TestFeatureGNN\n")
    print("Then, to confirm old encoder tests still pass:")
    print("   pytest tests/test_encoders.py -v -k 'not TestFeatureGNN'\n")
    print("Then, to run the full test suite:")
    print("   pytest tests/ -v\n")
    print("And to check the original pre-flight script still passes:")
    print("   python pre_flight.py\n")
