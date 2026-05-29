"""Tests for all three encoders and the FeatureGNN (U3).

Critical:
- TCN causality: output at t depends only on inputs ≤ t
- Attention causality: same via causal mask
- BiLSTM shape: (batch, T, d_model)
- ALL encoders produce the SAME shape — fusion depends on this
- FeatureGNN: shape-preserving, symmetric A, zero diagonal, near-identity at init
"""
import torch
import pytest

from src.models.encoders.tcn import TCNEncoder
from src.models.encoders.attention import AttentionEncoder
from src.models.encoders.bilstm import BiLSTMEncoder
from src.models.encoders.feature_graph import FeatureGNN, FeatureGraphConfig


@pytest.fixture
def dummy_input():
    """(batch=4, T=32, d_model=64)"""
    torch.manual_seed(42)
    return torch.randn(4, 32, 64)


class TestTCNCausality:
    def test_output_depends_only_on_past(self):
        """Perturb future input → past output must not change."""
        torch.manual_seed(42)
        encoder = TCNEncoder(d_model=64, kernel_size=3, n_layers=3, dropout=0.0)
        encoder.eval()

        x = torch.randn(1, 32, 64)
        out_orig = encoder(x).detach()

        t = 15
        x_pert = x.clone()
        x_pert[0, t + 1:, :] += 100.0
        out_pert = encoder(x_pert).detach()

        diff_past = (out_orig[0, :t + 1] - out_pert[0, :t + 1]).abs().max()
        assert diff_past < 1e-5, f"TCN causality violated: diff={diff_past:.6f}"

        diff_future = (out_orig[0, t + 1:] - out_pert[0, t + 1:]).abs().max()
        assert diff_future > 0.1, "Perturbation had no effect"

    def test_shape(self, dummy_input):
        out = TCNEncoder(d_model=64, kernel_size=3, n_layers=3)(dummy_input)
        assert out.shape == dummy_input.shape


class TestAttentionCausality:
    def test_causal_mask(self):
        """With causal mask, future perturbation must not affect past output."""
        torch.manual_seed(42)
        encoder = AttentionEncoder(d_model=64, n_heads=4, n_layers=1, dropout=0.0)
        encoder.eval()

        x = torch.randn(1, 32, 64)
        out_orig, _ = encoder(x)

        t = 15
        x_pert = x.clone()
        x_pert[0, t + 1:, :] += 100.0
        out_pert, _ = encoder(x_pert)

        diff = (out_orig[0, :t + 1] - out_pert[0, :t + 1]).abs().max()
        assert diff < 1e-4, f"Attention causality violated: diff={diff:.6f}"

    def test_shape(self, dummy_input):
        out, attn_w = AttentionEncoder(d_model=64, n_heads=4, n_layers=2)(dummy_input)
        assert out.shape == dummy_input.shape
        assert len(attn_w) == 2


class TestBiLSTM:
    def test_shape(self, dummy_input):
        out = BiLSTMEncoder(d_model=64, n_layers=2)(dummy_input)
        assert out.shape == dummy_input.shape


class TestAllEncodersSameShape:
    def test_matching_shapes(self, dummy_input):
        """All three encoders MUST produce identical shapes."""
        d = 64
        out_tcn = TCNEncoder(d_model=d, kernel_size=3, n_layers=3)(dummy_input)
        out_attn, _ = AttentionEncoder(d_model=d, n_heads=4, n_layers=2)(dummy_input)
        out_lstm = BiLSTMEncoder(d_model=d, n_layers=2)(dummy_input)

        assert out_tcn.shape == out_attn.shape == out_lstm.shape == dummy_input.shape


class TestFeatureGNN:
    """Tests for the U3 Feature Dependency GNN module.

    Covers all six requirements from the spec:
      1. Output shape == input shape
      2. Adjacency matrix is symmetric after forward pass
      3. Diagonal of A is zero (no self-loops)
      4. Module is near-identity at init (output ≈ input before any gradient step)
      5. Gradient flows to all parameters
      6. Feature graph disabled (config.feature_graph=False) leaves pipeline unchanged
    """

    @pytest.fixture
    def gnn_no_dropout(self):
        """FeatureGNN with 12 features and dropout=0 for deterministic tests."""
        return FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))

    @pytest.fixture
    def raw_input(self):
        """(B=4, T=32, n_feat=12) — matches canonical 12-feature input."""
        torch.manual_seed(0)
        return torch.randn(4, 32, 12)

    # ------------------------------------------------------------------
    # Test 1: Output shape == input shape
    # ------------------------------------------------------------------

    def test_output_shape_equals_input_shape(self, gnn_no_dropout, raw_input):
        """GNN must preserve (B, T, n_feat) shape — rest of pipeline unchanged."""
        out = gnn_no_dropout(raw_input)
        assert out.shape == raw_input.shape, (
            f"Shape mismatch: expected {raw_input.shape}, got {out.shape}"
        )

    def test_output_shape_with_dropout(self, raw_input):
        """Shape preserved even with dropout enabled."""
        gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.1))
        out = gnn(raw_input)
        assert out.shape == raw_input.shape

    def test_output_shape_non_standard_n_feat(self):
        """Shape preserved for n_feat != 12 (e.g. n_feat_in=20 after preprocessing)."""
        gnn = FeatureGNN(FeatureGraphConfig(n_feat=20, dropout=0.0))
        x = torch.randn(2, 16, 20)
        out = gnn(x)
        assert out.shape == x.shape

    # ------------------------------------------------------------------
    # Test 2: Adjacency matrix is symmetric
    # ------------------------------------------------------------------

    def test_adjacency_is_symmetric_at_init(self, gnn_no_dropout):
        """A = (A_raw + A_raw^T)/2 ⊙ mask must be symmetric before any training."""
        A = gnn_no_dropout.get_adjacency()
        assert torch.allclose(A, A.t(), atol=1e-6), (
            "Adjacency matrix is not symmetric at initialisation"
        )

    def test_adjacency_stays_symmetric_after_update(self, gnn_no_dropout, raw_input):
        """Symmetry must hold after a gradient step that modifies A_raw."""
        # Simulate one gradient step so A_raw changes
        out = gnn_no_dropout(raw_input)
        out.sum().backward()
        with torch.no_grad():
            # manually perturb A_raw asymmetrically (as an optimizer would)
            gnn_no_dropout.A_raw.data += 0.1 * torch.randn_like(gnn_no_dropout.A_raw)

        # get_adjacency() enforces symmetry, so result must still be symmetric
        A = gnn_no_dropout.get_adjacency()
        assert torch.allclose(A, A.t(), atol=1e-6), (
            "Adjacency matrix lost symmetry after A_raw was updated"
        )

    # ------------------------------------------------------------------
    # Test 3: Diagonal of A is zero (no self-loops)
    # ------------------------------------------------------------------

    def test_adjacency_diagonal_is_zero_at_init(self, gnn_no_dropout):
        """No self-loops: A[i,i] = 0 for all i."""
        A = gnn_no_dropout.get_adjacency()
        diag = A.diagonal()
        assert torch.allclose(diag, torch.zeros_like(diag), atol=1e-8), (
            f"Non-zero diagonal in adjacency matrix: {diag}"
        )

    def test_adjacency_diagonal_stays_zero_after_update(self, gnn_no_dropout):
        """Diagonal remains zero even if A_raw diagonal becomes non-zero via gradient."""
        with torch.no_grad():
            # Directly poison A_raw diagonal — the masking must nullify it
            gnn_no_dropout.A_raw.data.fill_diagonal_(99.9)

        A = gnn_no_dropout.get_adjacency()
        diag = A.diagonal()
        assert torch.allclose(diag, torch.zeros_like(diag), atol=1e-8), (
            "Diagonal masking failed: self-loop entries leaked into A"
        )

    # ------------------------------------------------------------------
    # Test 4: Near-identity at initialisation
    # ------------------------------------------------------------------

    def test_near_identity_at_init(self, gnn_no_dropout, raw_input):
        """output ≈ input at init: W=0 → ReLU(0)=0 → output = 0 + x = x.

        This holds regardless of A_raw domain-edge values because the full
        computation is ReLU(W(x @ A_norm)) + x = ReLU(0) + x = x when W=0.
        """
        gnn_no_dropout.eval()
        with torch.no_grad():
            out = gnn_no_dropout(raw_input)
        assert torch.allclose(out, raw_input, atol=1e-5), (
            f"Module is not near-identity at init: max diff = "
            f"{(out - raw_input).abs().max().item():.2e}"
        )

    def test_near_identity_holds_in_train_mode(self, raw_input):
        """With dropout=0 the near-identity property holds in train mode too."""
        gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
        gnn.train()
        with torch.no_grad():
            out = gnn(raw_input)
        assert torch.allclose(out, raw_input, atol=1e-5)

    # ------------------------------------------------------------------
    # Test 5: Gradient flows to all parameters
    # ------------------------------------------------------------------

    def test_gradient_flows_to_all_parameters(self, gnn_no_dropout, raw_input):
        """A_raw, W.weight, and W.bias must all receive non-None gradients.

        Without gradient flow to A_raw the adjacency matrix cannot be learned.
        Without gradient flow to W.weight/bias the feature transform is static.
        """
        gnn_no_dropout.train()
        out = gnn_no_dropout(raw_input)
        # Use a non-trivial loss so W's zero-weight gradient is non-zero
        # We perturb W slightly first so that the output is non-zero
        with torch.no_grad():
            gnn_no_dropout.W.weight.data += 0.01 * torch.randn_like(
                gnn_no_dropout.W.weight
            )

        # Fresh forward with non-zero W
        out = gnn_no_dropout(raw_input)
        out.sum().backward()

        no_grad_params = [
            name for name, p in gnn_no_dropout.named_parameters()
            if p.grad is None
        ]
        assert len(no_grad_params) == 0, (
            f"Parameters with no gradient: {no_grad_params}"
        )

    def test_a_raw_gradient_is_non_zero_after_perturbation(self, raw_input):
        """A_raw must receive meaningful (non-zero) gradients when W is non-zero."""
        gnn = FeatureGNN(FeatureGraphConfig(n_feat=12, dropout=0.0))
        with torch.no_grad():
            gnn.W.weight.data += 0.01 * torch.randn_like(gnn.W.weight)

        out = gnn(raw_input)
        out.sum().backward()

        assert gnn.A_raw.grad is not None
        assert gnn.A_raw.grad.abs().sum().item() > 0, (
            "A_raw received an all-zero gradient — adjacency cannot be learned"
        )

    # ------------------------------------------------------------------
    # Test 6: config.feature_graph=False leaves pipeline unchanged
    # ------------------------------------------------------------------

    def test_feature_graph_disabled_pipeline_unchanged(self):
        """When feature_graph=False, HybridForecastModel must not use FeatureGNN."""
        from src.models.hybrid_model import HybridForecastModel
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
        cfg.volatility_memory = False
        cfg.regime_conditioned_fusion = False

        model = HybridForecastModel(cfg)
        assert model.feature_gnn is None, (
            "feature_gnn should be None when config.feature_graph=False"
        )

        B = 2
        x = torch.randn(B, cfg.T, cfg.n_feat_in)
        tau = torch.linspace(0, 1, cfg.T).unsqueeze(0).expand(B, -1)
        model.eval()
        with torch.no_grad():
            out = model(x, tau)
        assert out["point_pred"].shape == (B, cfg.k, 4)

    def test_feature_graph_enabled_model_runs(self):
        """When feature_graph=True, HybridForecastModel instantiates FeatureGNN."""
        from src.models.hybrid_model import HybridForecastModel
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
        cfg.volatility_memory = False
        cfg.regime_conditioned_fusion = False

        model = HybridForecastModel(cfg)
        assert model.feature_gnn is not None, (
            "feature_gnn should be instantiated when config.feature_graph=True"
        )
        assert isinstance(model.feature_gnn, FeatureGNN)

        B = 2
        x = torch.randn(B, cfg.T, cfg.n_feat_in)
        tau = torch.linspace(0, 1, cfg.T).unsqueeze(0).expand(B, -1)
        model.eval()
        with torch.no_grad():
            out = model(x, tau)
        assert out["point_pred"].shape == (B, cfg.k, 4)

    def test_output_near_identical_enabled_vs_disabled_at_init(self):
        """At init, enabling feature_graph should produce ≈ same output as disabling it.

        The near-identity property of FeatureGNN means the full model output
        should be nearly unchanged right after construction (before any training).
        """
        from src.models.hybrid_model import HybridForecastModel
        from src.utils.config import ModelConfig

        def _make_cfg(feature_graph: bool) -> ModelConfig:
            cfg = ModelConfig()
            cfg.feature_graph = feature_graph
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
            cfg.volatility_memory = False
            cfg.regime_conditioned_fusion = False
            return cfg

        torch.manual_seed(99)
        model_off = HybridForecastModel(_make_cfg(False))
        # Share all parameters except feature_gnn to isolate the GNN effect
        torch.manual_seed(99)
        model_on = HybridForecastModel(_make_cfg(True))

        # Copy all shared parameters from model_off to model_on
        # so the only difference is the GNN (which is identity at init)
        # Copy by name (not zip) — model_on has extra feature_gnn params at the
        # front, so zip would misalign all subsequent parameters.
        with torch.no_grad():
            sd_off = model_off.state_dict()
            sd_on  = model_on.state_dict()
            for name in sd_on:
                if "feature_gnn" not in name and name in sd_off:
                    sd_on[name].copy_(sd_off[name])
            model_on.load_state_dict(sd_on)

        B = 2
        torch.manual_seed(7)
        x = torch.randn(B, 16, 12)
        tau = torch.linspace(0, 1, 16).unsqueeze(0).expand(B, -1)

        model_off.eval()
        model_on.eval()
        with torch.no_grad():
            out_off = model_off(x, tau)["point_pred"]
            out_on = model_on(x, tau)["point_pred"]

        max_diff = (out_off - out_on).abs().max().item()
        assert max_diff < 1e-4, (
            f"Model output differs too much with feature_graph on vs off at init: "
            f"max_diff={max_diff:.2e}  (expected < 1e-4 due to near-identity GNN)"
        )


class TestPatchAttention:
    """Tests for the U4 Multi-Scale Temporal Patching upgrade.

    Covers all six requirements from the U4 spec:
      1. Output shape still (B, T, d_model) with patching enabled
      2. Output shape still (B, T, d_model) with patching disabled
      3. Causal property preserved at patch level (patch i cannot see patch j > i)
      4. T not divisible by patch_size raises AssertionError with clear message
      5. Gradient flows to patch embedding and positional encoding parameters
      6. use_patch_attention=False output is identical to pre-U4 attention encoder

    Fixture note: we use d_model=64, T=32, patch_size=8 (4 patches) or
    patch_size=16 (2 patches) throughout to keep tests fast while exercising
    the full code path.
    """

    # ------------------------------------------------------------------
    # Shared fixtures
    # ------------------------------------------------------------------

    @pytest.fixture
    def enc_patch(self):
        """AttentionEncoder with patching enabled: T=32, P=8 → 4 patches."""
        torch.manual_seed(0)
        return AttentionEncoder(
            d_model=64, n_heads=4, n_layers=2, dropout=0.0,
            use_patch_attention=True, patch_size=8, seq_len=32,
        )

    @pytest.fixture
    def enc_nopatch(self):
        """AttentionEncoder with patching disabled (pre-U4 mode)."""
        torch.manual_seed(0)
        return AttentionEncoder(
            d_model=64, n_heads=4, n_layers=2, dropout=0.0,
            use_patch_attention=False,
        )

    @pytest.fixture
    def x32(self):
        """(B=4, T=32, d_model=64) input."""
        torch.manual_seed(7)
        return torch.randn(4, 32, 64)

    # ------------------------------------------------------------------
    # Test 1: Output shape with patching enabled
    # ------------------------------------------------------------------

    def test_output_shape_patching_enabled(self, enc_patch, x32):
        """Patch path must honour (B, T, d_model) output contract."""
        out, attn_w = enc_patch(x32)
        assert out.shape == x32.shape, (
            f"Expected {x32.shape}, got {out.shape}"
        )
        assert len(attn_w) == 2, "Must return one weight tensor per layer"

    def test_attn_weight_shape_is_patch_level(self, enc_patch, x32):
        """With P=8 and T=32, attention weights must be (B, 4, 4) per layer."""
        _, attn_w = enc_patch(x32)
        n_patches = 32 // 8  # = 4
        for i, w in enumerate(attn_w):
            assert w.shape == (x32.size(0), n_patches, n_patches), (
                f"Layer {i}: expected ({x32.size(0)}, {n_patches}, {n_patches}), "
                f"got {w.shape}"
            )

    def test_output_shape_various_patch_sizes(self):
        """P=8, 16, 32 all preserve (B, T, d_model) for T=128."""
        x = torch.randn(2, 128, 64)
        for P in (8, 16, 32):
            enc = AttentionEncoder(
                d_model=64, n_heads=4, n_layers=1,
                use_patch_attention=True, patch_size=P, seq_len=128,
            )
            out, _ = enc(x)
            assert out.shape == x.shape, (
                f"patch_size={P}: expected {x.shape}, got {out.shape}"
            )

    # ------------------------------------------------------------------
    # Test 2: Output shape with patching disabled
    # ------------------------------------------------------------------

    def test_output_shape_patching_disabled(self, enc_nopatch, x32):
        """Per-timestep mode must also honour (B, T, d_model) contract."""
        out, attn_w = enc_nopatch(x32)
        assert out.shape == x32.shape, (
            f"Expected {x32.shape}, got {out.shape}"
        )
        assert len(attn_w) == 2

    def test_attn_weight_shape_is_timestep_level(self, enc_nopatch, x32):
        """With patching disabled, attention weights must be (B, T, T)."""
        _, attn_w = enc_nopatch(x32)
        T = x32.size(1)
        for i, w in enumerate(attn_w):
            assert w.shape == (x32.size(0), T, T), (
                f"Layer {i}: expected ({x32.size(0)}, {T}, {T}), got {w.shape}"
            )

    # ------------------------------------------------------------------
    # Test 3: Causal property at patch level
    # ------------------------------------------------------------------

    def test_causal_property_at_patch_level(self):
        """Perturbing patch j must not affect the output of patch i < j.

        Setup: P=8, T=32 → 4 patches.  We perturb all timesteps from
        patch 1 onwards (timesteps [8, 32)) and verify that the output
        for patch 0 (timesteps [0, 8)) is bit-exact.
        """
        torch.manual_seed(42)
        enc = AttentionEncoder(
            d_model=64, n_heads=4, n_layers=2, dropout=0.0,
            use_patch_attention=True, patch_size=8, seq_len=32,
        )
        enc.eval()

        x = torch.randn(1, 32, 64)
        with torch.no_grad():
            out_orig, _ = enc(x)

        # Perturb ALL timesteps from patch 1 onwards
        split = 8  # first timestep of patch 1
        x_pert = x.clone()
        x_pert[0, split:, :] += 100.0

        with torch.no_grad():
            out_pert, _ = enc(x_pert)

        # Patch 0 output must be bit-exact (causal mask blocks patch 0 → patch 1+)
        diff_patch0 = (out_orig[0, :split] - out_pert[0, :split]).abs().max()
        assert diff_patch0 < 1e-4, (
            f"Patch-level causality violated: patch 0 output changed "
            f"when patch 1+ inputs were perturbed (max diff={diff_patch0:.6f})"
        )

        # Later patches must be affected (sanity check)
        diff_later = (out_orig[0, split:] - out_pert[0, split:]).abs().max()
        assert diff_later > 0.1, (
            "Perturbation had no effect on later patches — test is vacuous"
        )

    def test_causal_property_intermediate_patch(self):
        """Patch 2 can attend to patches 0 and 1, but not 3 — spot-check patch 1."""
        torch.manual_seed(99)
        enc = AttentionEncoder(
            d_model=64, n_heads=4, n_layers=1, dropout=0.0,
            use_patch_attention=True, patch_size=8, seq_len=32,
        )
        enc.eval()

        x = torch.randn(1, 32, 64)
        with torch.no_grad():
            out_orig, _ = enc(x)

        # Perturb only patch 3 (timesteps [24, 32))
        x_pert = x.clone()
        x_pert[0, 24:, :] += 100.0
        with torch.no_grad():
            out_pert, _ = enc(x_pert)

        # Patches 0, 1, 2 (timesteps [0, 24)) must be unchanged
        diff_early = (out_orig[0, :24] - out_pert[0, :24]).abs().max()
        assert diff_early < 1e-4, (
            f"Causal violation: patches 0-2 affected by patch 3 perturbation "
            f"(max diff={diff_early:.6f})"
        )

    # ------------------------------------------------------------------
    # Test 4: AssertionError for non-divisible T
    # ------------------------------------------------------------------

    def test_nondivisible_seq_len_raises_at_init(self):
        """seq_len not divisible by patch_size must raise AssertionError at __init__."""
        with pytest.raises(AssertionError, match="divisible"):
            AttentionEncoder(
                d_model=64, n_heads=4, n_layers=1,
                use_patch_attention=True, patch_size=16, seq_len=30,
            )

    def test_nondivisible_T_raises_at_forward(self):
        """T not divisible by patch_size must raise AssertionError in forward()."""
        # seq_len=32 is fine at init (32 % 16 == 0), but we forward with T=30
        enc = AttentionEncoder(
            d_model=64, n_heads=4, n_layers=1,
            use_patch_attention=True, patch_size=16, seq_len=32,
        )
        x_bad = torch.randn(1, 30, 64)
        with pytest.raises(AssertionError, match="divisible"):
            enc(x_bad)

    def test_error_message_contains_patch_size(self):
        """AssertionError must mention patch_size so the user knows what to fix."""
        with pytest.raises(AssertionError) as exc_info:
            AttentionEncoder(
                d_model=64, n_heads=4, n_layers=1,
                use_patch_attention=True, patch_size=16, seq_len=30,
            )
        assert "16" in str(exc_info.value), (
            "Error message must include the patch_size value for debugging"
        )

    # ------------------------------------------------------------------
    # Test 5: Gradient flows to patch embedding and positional encoding
    # ------------------------------------------------------------------

    def test_gradient_flows_to_patch_proj(self, enc_patch, x32):
        """Gradients must reach PatchEmbedding.proj (weight and bias)."""
        enc_patch.train()
        out, _ = enc_patch(x32)
        out.sum().backward()

        assert enc_patch.patch_embed.proj.weight.grad is not None, \
            "No gradient in patch_embed.proj.weight"
        assert enc_patch.patch_embed.proj.weight.grad.abs().sum() > 0, \
            "Zero gradient in patch_embed.proj.weight"

        assert enc_patch.patch_embed.proj.bias.grad is not None, \
            "No gradient in patch_embed.proj.bias"

    def test_gradient_flows_to_patch_pos_enc(self, enc_patch, x32):
        """Gradients must reach PatchEmbedding.pos_enc (learnable PE)."""
        enc_patch.train()
        out, _ = enc_patch(x32)
        out.sum().backward()

        assert enc_patch.patch_embed.pos_enc.grad is not None, \
            "No gradient in patch_embed.pos_enc"
        # Only the first n_patches=4 rows receive gradient; the rest are not
        # used in forward and will have zero grad — that is expected.
        n_patches = x32.size(1) // enc_patch.patch_size  # 32 // 8 = 4
        active_grad = enc_patch.patch_embed.pos_enc.grad[:n_patches]
        assert active_grad.abs().sum() > 0, \
            "Active patch pos_enc rows received zero gradient"

    def test_gradient_flows_to_all_parameters(self, enc_patch, x32):
        """Every named parameter must receive a gradient after backward()."""
        enc_patch.train()
        out, _ = enc_patch(x32)
        out.sum().backward()

        # pos_enc rows beyond n_patches are unused in this forward pass and
        # will legitimately have None / zero grad — exclude them.
        n_patches = x32.size(1) // enc_patch.patch_size
        max_n = enc_patch.patch_embed.max_n_patches
        unused_pe_rows = max_n - n_patches  # 0 here since seq_len=32=T

        no_grad = [
            name for name, p in enc_patch.named_parameters()
            if p.grad is None
        ]
        # pos_enc is a single Parameter; its grad is not None (checked above)
        assert len(no_grad) == 0, (
            f"Parameters with no gradient after backward: {no_grad}"
        )

    # ------------------------------------------------------------------
    # Test 6: Disabled mode identical to pre-U4 behaviour
    # ------------------------------------------------------------------

    def test_disabled_mode_produces_timestep_level_attention(self, enc_nopatch, x32):
        """use_patch_attention=False must operate on T tokens → (B, T, T) attn."""
        _, attn_w = enc_nopatch(x32)
        T = x32.size(1)
        assert attn_w[0].shape[-1] == T, (
            f"Expected T={T} in attn weight dim, got {attn_w[0].shape[-1]}"
        )

    def test_disabled_mode_is_deterministic(self, enc_nopatch, x32):
        """Same input must produce identical output in disabled mode (no dropout)."""
        enc_nopatch.eval()
        with torch.no_grad():
            out1, _ = enc_nopatch(x32)
            out2, _ = enc_nopatch(x32)
        assert torch.allclose(out1, out2), \
            "Disabled mode is not deterministic (check dropout is off)"

    def test_disabled_mode_matches_fresh_encoder_same_seed(self):
        """Two encoders built with same seed and use_patch_attention=False must agree.

        This verifies that the disabled branch is a clean per-timestep Transformer
        with no patching artefacts: if they produce identical output it means
        no patch-related state leaks into the disabled path.
        """
        torch.manual_seed(42)
        enc_a = AttentionEncoder(
            d_model=64, n_heads=4, n_layers=2, dropout=0.0,
            use_patch_attention=False,
        )
        torch.manual_seed(42)
        enc_b = AttentionEncoder(
            d_model=64, n_heads=4, n_layers=2, dropout=0.0,
            use_patch_attention=False,
        )

        torch.manual_seed(1)
        x = torch.randn(2, 32, 64)

        enc_a.eval()
        enc_b.eval()
        with torch.no_grad():
            out_a, _ = enc_a(x)
            out_b, _ = enc_b(x)

        assert torch.allclose(out_a, out_b, atol=0.0), (
            "Two identically-seeded disabled-mode encoders produce different output"
        )

    def test_patched_and_unpatched_outputs_differ(self):
        """Patching changes the representation — outputs must not be identical.

        We copy Transformer layer weights from patched → unpatched so that
        any difference is purely due to the patch embedding, not weight
        initialisation.  This confirms the PatchEmbedding is actually active.
        """
        torch.manual_seed(5)
        enc_p = AttentionEncoder(
            d_model=64, n_heads=4, n_layers=1, dropout=0.0,
            use_patch_attention=True, patch_size=8, seq_len=32,
        )
        enc_np = AttentionEncoder(
            d_model=64, n_heads=4, n_layers=1, dropout=0.0,
            use_patch_attention=False,
        )

        # Copy shared Transformer weights so layers are identical
        with torch.no_grad():
            for lp, lnp in zip(enc_p.layers, enc_np.layers):
                lnp.load_state_dict(lp.state_dict())
            enc_np.final_ln.load_state_dict(enc_p.final_ln.state_dict())

        torch.manual_seed(3)
        x = torch.randn(2, 32, 64)

        enc_p.eval()
        enc_np.eval()
        with torch.no_grad():
            out_p, _ = enc_p(x)
            out_np, _ = enc_np(x)

        assert not torch.allclose(out_p, out_np), (
            "Patched and unpatched outputs are identical — "
            "patch embedding appears to have no effect"
        )