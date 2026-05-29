"""Tests for fusion mechanisms and full model assembly.

Critical:
- Cross-attention alpha initialized to 0
- Fusion output: (batch, T, d_model)
- Gate weights sum to 1 per timestep
- Full forward pass: correct output shapes
- Loss: finite and > 0
- Gradient flow: all parameters get gradients

U1 additions:
- TestVolatilityMemory: shape, positivity, gradient flow, hidden state threading

U2 additions:
- TestRegimeConditionedGate: shape, positivity, regime differentiation,
  early_regime_probs detach guarantee
"""
import torch
import torch.nn.functional as F
import pytest

from src.models.fusion.concat_gate import ConcatGateFusion
from src.models.fusion.cross_attention import CrossEncoderAttention
from src.models.fusion.regime_gate import RegimeConditionedGate, RegimeGateConfig
from src.models.heads.volatility_memory import VolatilityMemory, VolatilityMemoryConfig
from src.models.hybrid_model import HybridForecastModel, Time2Vec
from src.training.loss import CompositeLoss
from src.utils.config import ModelConfig


@pytest.fixture
def encoder_outputs():
    """Three encoder outputs: (batch=4, T=32, d=64)."""
    torch.manual_seed(42)
    B, T, d = 4, 32, 64
    return torch.randn(B, T, d), torch.randn(B, T, d), torch.randn(B, T, d)


# ======================================================================
# Original Tier 1 tests (UNCHANGED — must still pass)
# ======================================================================

class TestConcatGateFusion:
    def test_output_shape(self, encoder_outputs):
        # ConcatGateFusion now returns 3-tuple: (fused, gate, regime_scale)
        h_fused, gate, _ = ConcatGateFusion(64)(*encoder_outputs)
        assert h_fused.shape == (4, 32, 64)
        assert gate.shape == (4, 32, 3)

    def test_gate_sums_to_one(self, encoder_outputs):
        _, gate, _ = ConcatGateFusion(64)(*encoder_outputs)
        torch.testing.assert_close(
            gate.sum(dim=-1), torch.ones(4, 32), atol=1e-5, rtol=1e-5,
        )

    def test_regime_scale_none_when_no_probs(self, encoder_outputs):
        """Without regime_probs, regime_scale must be None."""
        _, _, regime_scale = ConcatGateFusion(64)(*encoder_outputs)
        assert regime_scale is None


# ======================================================================
# Original Tier 1.5 tests (UNCHANGED — must still pass)
# ======================================================================

class TestCrossEncoderAttention:
    def test_alpha_init_zero(self):
        """Alpha parameters MUST be initialized to 0."""
        fusion = CrossEncoderAttention(d_model=64, n_heads=2)
        assert fusion.alpha_a.item() == 0.0
        assert fusion.alpha_b.item() == 0.0
        assert fusion.alpha_c.item() == 0.0

    def test_output_shape(self, encoder_outputs):
        # CrossEncoderAttention now returns 3-tuple: (fused, gate, regime_scale)
        h_fused, gate, _ = CrossEncoderAttention(64, 2)(*encoder_outputs)
        assert h_fused.shape == (4, 32, 64)
        assert gate.shape == (4, 32, 3)

    def test_gate_sums_to_one(self, encoder_outputs):
        _, gate, _ = CrossEncoderAttention(64, 2)(*encoder_outputs)
        torch.testing.assert_close(
            gate.sum(dim=-1), torch.ones(4, 32), atol=1e-5, rtol=1e-5,
        )

    def test_identity_at_init(self, encoder_outputs):
        """With alpha=0, output should be finite (identity behavior)."""
        h_fused, _, _ = CrossEncoderAttention(64, 2)(*encoder_outputs)
        assert torch.isfinite(h_fused).all()

    def test_regime_scale_none_when_no_probs(self, encoder_outputs):
        """Without regime_probs, regime_scale must be None."""
        _, _, regime_scale = CrossEncoderAttention(64, 2)(*encoder_outputs)
        assert regime_scale is None


# ======================================================================
# U1: Volatility Memory tests (NEW)
# ======================================================================

class TestVolatilityMemory:
    @pytest.fixture
    def vol_cfg(self):
        return VolatilityMemoryConfig(k=5, n_feat=4, hidden_size=32)

    def test_output_shape(self, vol_cfg):
        """sigma_out and h_sigma_new must have correct shapes."""
        model = VolatilityMemory(vol_cfg)
        sigma_raw = torch.rand(4, 5, 4).abs() + 1e-3   # (B=4, k=5, n_feat=4)
        sigma_out, h_new = model(sigma_raw, h_sigma=None)

        assert sigma_out.shape == (4, 5, 4),  f"sigma_out shape: {sigma_out.shape}"
        assert h_new.shape == (1, 4, 32),     f"h_new shape: {h_new.shape}"

    def test_sigma_strictly_positive(self, vol_cfg):
        """softplus guarantee: all outputs must be > 0."""
        model = VolatilityMemory(vol_cfg)
        sigma_raw = torch.rand(4, 5, 4).abs() + 1e-3
        sigma_out, _ = model(sigma_raw, h_sigma=None)
        assert (sigma_out > 0).all(), "softplus guarantee violated — sigma_out has non-positive values"

    def test_gradient_flow(self, vol_cfg):
        """All VolatilityMemory parameters must receive gradients."""
        model = VolatilityMemory(vol_cfg)
        sigma_raw = torch.rand(4, 5, 4).abs() + 1e-3
        sigma_out, _ = model(sigma_raw, h_sigma=None)
        sigma_out.sum().backward()

        no_grad = [n for n, p in model.named_parameters() if p.grad is None]
        assert len(no_grad) == 0, f"Parameters with no gradient: {no_grad}"

    def test_hidden_state_preserved(self, vol_cfg):
        """h_sigma_new shape must match h_sigma_prev (threading across steps)."""
        model = VolatilityMemory(vol_cfg)
        B = 4
        h_prev = model.init_hidden(B, device=torch.device("cpu"))
        sigma_raw = torch.rand(B, 5, 4).abs() + 1e-3

        _, h_new = model(sigma_raw, h_sigma=h_prev)
        assert h_new.shape == h_prev.shape, (
            f"Hidden state shape changed: {h_prev.shape} → {h_new.shape}"
        )

    def test_init_hidden_zeros(self, vol_cfg):
        """init_hidden must return a zero tensor of correct shape."""
        model = VolatilityMemory(vol_cfg)
        h0 = model.init_hidden(batch_size=8, device=torch.device("cpu"))
        assert h0.shape == (1, 8, 32)
        assert (h0 == 0).all(), "init_hidden must return zeros"

    def test_projection_zero_at_init(self, vol_cfg):
        """Projection layer must be zero-initialized (no-op at start)."""
        model = VolatilityMemory(vol_cfg)
        assert (model.proj.weight == 0).all(), "proj.weight must be zero at init"
        assert (model.proj.bias == 0).all(),   "proj.bias must be zero at init"

    def test_hidden_state_sequential(self, vol_cfg):
        """Threading h_sigma across two calls must change sigma output."""
        model = VolatilityMemory(vol_cfg)
        # One quick gradient step so the GRU learns non-trivial weights
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        s = torch.rand(2, 5, 4).abs() + 1e-3
        out, h1 = model(s, None)
        out.sum().backward()
        opt.step()
        opt.zero_grad()

        # Fresh call (h=None) vs. threaded call (h=h1)
        s2 = torch.rand(2, 5, 4).abs() + 1e-3
        out_fresh, _  = model(s2, None)
        out_threaded, _ = model(s2, h1.detach())
        assert not torch.allclose(out_fresh, out_threaded, atol=1e-5), (
            "Threading h_sigma should change sigma_out — GRU state has no effect"
        )


# ======================================================================
# U2: Regime-Conditioned Gate tests (NEW)
# ======================================================================

class TestRegimeConditionedGate:
    @pytest.fixture
    def gate_cfg(self):
        return RegimeGateConfig(n_encoders=3, n_regimes=3, d_model=64)

    @pytest.fixture
    def gate(self, gate_cfg):
        return RegimeConditionedGate(gate_cfg)

    def _bull_probs(self, B):
        return F.softmax(torch.tensor([[3.0, 0.5, 0.5]]).expand(B, -1), dim=-1)

    def _bear_probs(self, B):
        return F.softmax(torch.tensor([[0.5, 3.0, 0.5]]).expand(B, -1), dim=-1)

    def test_output_shape(self, gate):
        B, T = 4, 32
        logits = torch.randn(B, T, 3)
        probs  = self._bull_probs(B)
        logits_out, scale = gate(logits, probs)

        assert logits_out.shape == (B, T, 3), f"logits_out shape: {logits_out.shape}"
        assert scale.shape == (B, 3),          f"scale shape: {scale.shape}"

    def test_scale_strictly_positive(self, gate):
        """softplus guarantee: regime scale must be > 0 for all encoders."""
        B, T = 4, 32
        logits = torch.randn(B, T, 3)
        _, scale = gate(logits, self._bull_probs(B))
        assert (scale > 0).all(), "regime_scale has non-positive values"

    def test_gate_weights_sum_to_one_after_softmax(self, gate):
        """After softmax on modulated logits, weights must sum to 1."""
        B, T = 4, 32
        logits = torch.randn(B, T, 3)
        logits_out, _ = gate(logits, self._bull_probs(B))
        weights = torch.softmax(logits_out, dim=-1)
        torch.testing.assert_close(
            weights.sum(dim=-1), torch.ones(B, T), atol=1e-5, rtol=1e-5,
        )

    def test_init_is_near_identity(self, gate):
        """At init, regime_scale ≈ 1.0 (near-identity — no initial preference)."""
        B = 8
        logits = torch.randn(B, 32, 3)
        _, scale = gate(logits, self._bull_probs(B))
        # softplus(0.541) ≈ 1.0, so scale should be close to 1 at init
        assert scale.mean().item() == pytest.approx(1.0, abs=0.15), (
            f"Expected scale ≈ 1.0 at init, got {scale.mean().item():.4f}"
        )

    def test_regime_differentiates_after_gradient_step(self, gate):
        """After one SGD step, bull and bear should produce different gate weights."""
        B, T = 4, 32
        logits = torch.randn(B, T, 3)
        opt = torch.optim.SGD(gate.parameters(), lr=1.0)

        lb, _ = gate(logits, self._bull_probs(B))
        lbe, _ = gate(logits, self._bear_probs(B))
        (lb - lbe).abs().mean().backward()
        opt.step()

        lb2, _  = gate(logits.detach(), self._bull_probs(B))
        lbe2, _ = gate(logits.detach(), self._bear_probs(B))
        wb  = torch.softmax(lb2,  dim=-1).mean(dim=(0, 1))
        wbe = torch.softmax(lbe2, dim=-1).mean(dim=(0, 1))

        assert not torch.allclose(wb, wbe, atol=1e-3), (
            "Regime gate failed to differentiate between bull and bear after training"
        )

    def test_early_regime_probs_shape_and_sums(self, gate):
        """get_early_regime_probs must return (B, 3) that sums to 1."""
        B, T, d = 4, 32, 64
        H_tcn  = torch.randn(B, T, d)
        H_attn = torch.randn(B, T, d)
        H_lstm = torch.randn(B, T, d)
        probs = gate.get_early_regime_probs(H_tcn, H_attn, H_lstm)

        assert probs.shape == (B, 3), f"early probs shape: {probs.shape}"
        torch.testing.assert_close(
            probs.sum(dim=-1), torch.ones(B), atol=1e-4, rtol=1e-4,
        )

    def test_early_regime_probs_detached(self, gate):
        """get_early_regime_probs output must NOT require grad (detached)."""
        B, T, d = 4, 32, 64
        H_tcn  = torch.randn(B, T, d, requires_grad=True)
        H_attn = torch.randn(B, T, d, requires_grad=True)
        H_lstm = torch.randn(B, T, d, requires_grad=True)
        probs = gate.get_early_regime_probs(H_tcn, H_attn, H_lstm)

        assert not probs.requires_grad, (
            "Early regime probs MUST be detached — otherwise gradients flow "
            "back into encoders through the gate, creating a circular path"
        )


# ======================================================================
# Existing model tests — updated for new return signatures
# ======================================================================

class TestTime2Vec:
    def test_shape(self):
        tau = torch.linspace(0, 1, 32).unsqueeze(0).expand(4, -1)
        out = Time2Vec(d_t=16)(tau)
        assert out.shape == (4, 32, 16)


class TestHybridModel:
    @pytest.fixture
    def small_config(self):
        cfg = ModelConfig()
        cfg.d_model = 64
        cfg.d_t = 8
        cfg.T = 32
        cfg.k = 3
        cfg.n_feat_in = 10
        cfg.n_feat_out = 4
        cfg.tcn.layers = 2
        cfg.tcn.dropout = 0.0
        cfg.attention.heads = 4
        cfg.attention.layers = 1
        cfg.attention.dropout = 0.0
        cfg.bilstm.layers = 1
        cfg.bilstm.dropout = 0.0
        # U1 / U2 — enabled by default, use small hidden for speed
        cfg.volatility_memory = True
        cfg.vol_memory_hidden = 16
        cfg.regime_conditioned_fusion = True
        cfg.regime_gate_temperature = 1.0
        return cfg

    def test_forward_pass_tier1(self, small_config):
        """No error, correct output shapes — Tier 1 (no distributional/regime head)."""
        small_config.volatility_memory = False          # U1 off for Tier 1
        small_config.regime_conditioned_fusion = False  # U2 off for Tier 1
        model = HybridForecastModel(small_config)
        model.eval()
        B = 4
        x   = torch.randn(B, small_config.T, small_config.n_feat_in)
        tau = torch.linspace(0, 1, small_config.T).unsqueeze(0).expand(B, -1)

        out = model(x, tau)
        assert out["point_pred"].shape == (B, small_config.k, 4)
        assert out["gate_weights"].shape == (B, small_config.T, 3)
        assert out["fused"].shape == (B, small_config.T, small_config.d_model)
        assert out["mu"] is None
        assert out["regime_logits"] is None
        assert out["regime_scale"] is None    # U2 off
        assert out["h_sigma_new"] is None     # U1 off

    def test_forward_pass_full(self, small_config):
        """Full Tier 2 + U1 + U2: correct shapes, valid ranges."""
        model = HybridForecastModel(small_config)
        model.enable_distributional_head()
        model.enable_regime_head()
        model.eval()

        B = 4
        x   = torch.randn(B, small_config.T, small_config.n_feat_in)
        tau = torch.linspace(0, 1, small_config.T).unsqueeze(0).expand(B, -1)

        out = model(x, tau)
        assert out["mu"].shape    == (B, small_config.k, 4)
        assert out["sigma"].shape == (B, small_config.k, 4)
        assert out["nu"].shape    == (B, small_config.k, 4)
        assert out["regime_logits"].shape == (B, 3)
        assert (out["sigma"] > 0).all(),  "sigma must be > 0"
        assert (out["nu"] > 2).all(),     "nu must be > 2"
        # U1
        assert out["h_sigma_new"].shape == (1, B, small_config.vol_memory_hidden)
        # U2
        assert out["regime_scale"].shape == (B, 3)
        assert (out["regime_scale"] > 0).all()

    def test_loss_finite(self, small_config):
        """All loss terms finite and > 0."""
        model = HybridForecastModel(small_config)
        model.enable_distributional_head()
        model.enable_regime_head()

        B = 4
        x      = torch.randn(B, small_config.T, small_config.n_feat_in)
        tau    = torch.linspace(0, 1, small_config.T).unsqueeze(0).expand(B, -1)
        y      = torch.randn(B, small_config.k, 4) * 0.01
        regime = torch.softmax(torch.randn(B, 3), dim=-1)

        out    = model(x, tau)
        losses = CompositeLoss()(out, y, regime)
        assert torch.isfinite(losses["total"])
        assert losses["total"].item() > 0

    def test_gradient_flow(self, small_config):
        """ALL parameters must receive gradients after backward."""
        model = HybridForecastModel(small_config)
        model.enable_distributional_head()
        model.enable_regime_head()

        B = 4
        x      = torch.randn(B, small_config.T, small_config.n_feat_in)
        tau    = torch.linspace(0, 1, small_config.T).unsqueeze(0).expand(B, -1)
        y      = torch.randn(B, small_config.k, 4) * 0.01
        regime = torch.softmax(torch.randn(B, 3), dim=-1)

        out    = model(x, tau)
        losses = CompositeLoss()(out, y, regime)
        losses["total"].backward()

        no_grad = [
            name for name, p in model.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        assert len(no_grad) == 0, f"Parameters with no gradient: {no_grad}"

    # ------------------------------------------------------------------
    # Original test preserved (renamed to clarify it tests old signature)
    # ------------------------------------------------------------------
    def test_forward_with_tier2_original(self, small_config):
        """Backward-compat: Tier 2 heads produce correct shapes, valid ranges."""
        model = HybridForecastModel(small_config)
        model.enable_distributional_head()
        model.enable_regime_head()
        model.eval()

        B = 4
        x   = torch.randn(B, small_config.T, small_config.n_feat_in)
        tau = torch.linspace(0, 1, small_config.T).unsqueeze(0).expand(B, -1)

        out = model(x, tau)
        assert out["mu"].shape    == (B, small_config.k, 4)
        assert out["sigma"].shape == (B, small_config.k, 4)
        assert out["nu"].shape    == (B, small_config.k, 4)
        assert out["regime_logits"].shape == (B, 3)
        assert (out["sigma"] > 0).all(), "sigma must be > 0"
        assert (out["nu"] > 2).all(),    "nu must be > 2"