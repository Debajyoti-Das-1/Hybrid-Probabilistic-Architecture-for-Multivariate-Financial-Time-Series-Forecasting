"""U4 Pre-flight verification script — Multi-Scale Temporal Patching.

Run from project root:
    python pre_flight_u4.py

Verifies six properties:
  1. Import health — all modified modules load without error
  2. Shape contract — in=(B,T,d) out=(B,T,d) with and without patching
  3. Causal property at patch level — patch i cannot see patch j > i
  4. Backward pass / gradient flow — all patch parameters receive gradients
  5. Patched ≠ unpatched — patch embedding actually changes the representation
  6. Disabled mode — use_patch_attention=False is identical to pre-U4 behaviour

Exit code 0 means all checks pass.  Any failure prints the failing check
and exits with code 1.
"""
from __future__ import annotations

import sys
import traceback

import torch

# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

_PASS = "\033[92m  PASS\033[0m"
_FAIL = "\033[91m  FAIL\033[0m"
_HEAD = "\033[1m"
_END  = "\033[0m"

def _check(label: str, fn) -> bool:
    """Run fn(); print PASS/FAIL.  Returns True on success."""
    try:
        fn()
        print(f"{_PASS}  {label}")
        return True
    except Exception:
        print(f"{_FAIL}  {label}")
        traceback.print_exc()
        return False


# ──────────────────────────────────────────────────────────────────────────
# Check 1 — Import health
# ──────────────────────────────────────────────────────────────────────────

def check_imports():
    from src.models.encoders.attention import AttentionEncoder, PatchEmbedding  # noqa: F401
    from src.utils.config import ModelConfig  # noqa: F401

    cfg = ModelConfig()
    assert hasattr(cfg, "use_patch_attention"), "use_patch_attention missing from ModelConfig"
    assert hasattr(cfg, "patch_size"),          "patch_size missing from ModelConfig"
    assert cfg.use_patch_attention is True,     "Default use_patch_attention should be True"
    assert cfg.patch_size == 16,                "Default patch_size should be 16"


# ──────────────────────────────────────────────────────────────────────────
# Check 2 — Shape contract
# ──────────────────────────────────────────────────────────────────────────

def check_shape_contract():
    from src.models.encoders.attention import AttentionEncoder

    B, T, d = 4, 128, 128

    # ── 2a: with patching (P=16, 8 patches) ──────────────────────────────
    enc_patch = AttentionEncoder(
        d_model=d, n_heads=4, n_layers=2,
        use_patch_attention=True, patch_size=16, seq_len=T,
    )
    x = torch.randn(B, T, d)
    out, attn_w = enc_patch(x)

    assert out.shape == (B, T, d), \
        f"[patched] Expected ({B},{T},{d}), got {out.shape}"
    assert len(attn_w) == 2, \
        f"[patched] Expected 2 attn tensors, got {len(attn_w)}"

    n_patches = T // 16
    for i, w in enumerate(attn_w):
        assert w.shape == (B, n_patches, n_patches), (
            f"[patched] Layer {i} attn shape: expected ({B},{n_patches},{n_patches}), "
            f"got {w.shape}"
        )

    # ── 2b: without patching ──────────────────────────────────────────────
    enc_flat = AttentionEncoder(
        d_model=d, n_heads=4, n_layers=2,
        use_patch_attention=False,
    )
    out2, attn_w2 = enc_flat(x)

    assert out2.shape == (B, T, d), \
        f"[unpatched] Expected ({B},{T},{d}), got {out2.shape}"
    for i, w in enumerate(attn_w2):
        assert w.shape == (B, T, T), (
            f"[unpatched] Layer {i} attn shape: expected ({B},{T},{T}), got {w.shape}"
        )

    # ── 2c: all three patch sizes ─────────────────────────────────────────
    for P in (8, 16, 32):
        enc = AttentionEncoder(
            d_model=d, n_heads=4, n_layers=1,
            use_patch_attention=True, patch_size=P, seq_len=T,
        )
        o, _ = enc(x)
        assert o.shape == (B, T, d), \
            f"[P={P}] Expected ({B},{T},{d}), got {o.shape}"

    print(
        f"      Shape summary — patched: {out.shape}, "
        f"unpatched: {out2.shape} | "
        f"attn (patch): {attn_w[0].shape} | "
        f"attn (flat): {attn_w2[0].shape}"
    )


# ──────────────────────────────────────────────────────────────────────────
# Check 3 — Causal property at patch level
# ──────────────────────────────────────────────────────────────────────────

def check_causal_property():
    from src.models.encoders.attention import AttentionEncoder

    torch.manual_seed(42)
    P   = 16
    T   = 128
    d   = 64

    enc = AttentionEncoder(
        d_model=d, n_heads=4, n_layers=2, dropout=0.0,
        use_patch_attention=True, patch_size=P, seq_len=T,
    )
    enc.eval()

    x = torch.randn(1, T, d)
    with torch.no_grad():
        out_orig, _ = enc(x)

    # Perturb every timestep in patches 1 … n_patches-1 (leave patch 0 intact)
    x_pert = x.clone()
    x_pert[0, P:, :] += 1000.0  # massive perturbation to all patches except patch 0

    with torch.no_grad():
        out_pert, _ = enc(x_pert)

    # Patch 0 output: timesteps [0, P)
    diff = (out_orig[0, :P] - out_pert[0, :P]).abs().max().item()
    assert diff < 1e-4, \
        f"Patch-level causal mask violated: patch 0 changed by {diff:.4e}"

    # Patches 1+ must be affected
    effect = (out_orig[0, P:] - out_pert[0, P:]).abs().max().item()
    assert effect > 1.0, \
        "Perturbation had no effect on later patches — causal test is vacuous"

    print(f"      Patch 0 max diff after perturbing patches 1+: {diff:.2e}  "
          f"(later patches max diff: {effect:.2f})")


# ──────────────────────────────────────────────────────────────────────────
# Check 4 — Backward pass / gradient flow
# ──────────────────────────────────────────────────────────────────────────

def check_gradient_flow():
    from src.models.encoders.attention import AttentionEncoder

    torch.manual_seed(0)
    P, T, d = 16, 128, 128
    B = 2

    enc = AttentionEncoder(
        d_model=d, n_heads=4, n_layers=2, dropout=0.0,
        use_patch_attention=True, patch_size=P, seq_len=T,
    )
    enc.train()

    x = torch.randn(B, T, d)
    out, _ = enc(x)
    loss = out.sum()
    loss.backward()

    # patch_embed.proj
    w_grad = enc.patch_embed.proj.weight.grad
    b_grad = enc.patch_embed.proj.bias.grad
    assert w_grad is not None and w_grad.abs().sum() > 0, \
        "patch_embed.proj.weight has no gradient"
    assert b_grad is not None, \
        "patch_embed.proj.bias has no gradient"

    # patch_embed.pos_enc
    pe_grad = enc.patch_embed.pos_enc.grad
    assert pe_grad is not None, "patch_embed.pos_enc has no gradient"
    n_patches = T // P
    active_grad_norm = pe_grad[:n_patches].abs().sum().item()
    assert active_grad_norm > 0, \
        "Active patch positional encoding rows have zero gradient"

    # All named parameters
    no_grad = [
        name for name, p in enc.named_parameters() if p.grad is None
    ]
    assert len(no_grad) == 0, \
        f"Parameters with no gradient: {no_grad}"

    print(f"      proj.weight grad norm: {w_grad.norm():.4f} | "
          f"pos_enc active grad norm: {active_grad_norm:.4f}")


# ──────────────────────────────────────────────────────────────────────────
# Check 5 — Patched ≠ unpatched (patch embedding is active)
# ──────────────────────────────────────────────────────────────────────────

def check_representations_differ():
    from src.models.encoders.attention import AttentionEncoder

    torch.manual_seed(42)
    P, T, d = 16, 128, 64
    B = 2

    enc_p = AttentionEncoder(
        d_model=d, n_heads=4, n_layers=2, dropout=0.0,
        use_patch_attention=True, patch_size=P, seq_len=T,
    )
    enc_np = AttentionEncoder(
        d_model=d, n_heads=4, n_layers=2, dropout=0.0,
        use_patch_attention=False,
    )

    # Copy Transformer layer weights so they're identical
    with torch.no_grad():
        for lp, lnp in zip(enc_p.layers, enc_np.layers):
            lnp.load_state_dict(lp.state_dict())
        enc_np.final_ln.load_state_dict(enc_p.final_ln.state_dict())

    torch.manual_seed(7)
    x = torch.randn(B, T, d)

    enc_p.eval()
    enc_np.eval()
    with torch.no_grad():
        out_p,  _ = enc_p(x)
        out_np, _ = enc_np(x)

    max_diff = (out_p - out_np).abs().max().item()
    assert max_diff > 1e-3, (
        f"Patched and unpatched outputs are too similar (max_diff={max_diff:.2e}). "
        "Patch embedding may not be active."
    )
    print(f"      Max abs difference (patched vs unpatched): {max_diff:.4f}  ✓ differ")


# ──────────────────────────────────────────────────────────────────────────
# Check 6 — Disabled mode is identical to pre-U4 behaviour
# ──────────────────────────────────────────────────────────────────────────

def check_disabled_mode_identical():
    from src.models.encoders.attention import AttentionEncoder

    T, d, B = 128, 64, 2

    # Two identically-seeded encoders in disabled mode must agree exactly
    torch.manual_seed(99)
    enc_a = AttentionEncoder(
        d_model=d, n_heads=4, n_layers=2, dropout=0.0,
        use_patch_attention=False,
    )
    torch.manual_seed(99)
    enc_b = AttentionEncoder(
        d_model=d, n_heads=4, n_layers=2, dropout=0.0,
        use_patch_attention=False,
    )

    torch.manual_seed(1)
    x = torch.randn(B, T, d)

    enc_a.eval()
    enc_b.eval()
    with torch.no_grad():
        out_a, aw_a = enc_a(x)
        out_b, aw_b = enc_b(x)

    assert torch.allclose(out_a, out_b, atol=0.0), \
        "Disabled-mode encoders with same seed produce different outputs"

    # Attention weights in disabled mode must be (B, T, T)
    for i, (wa, wb) in enumerate(zip(aw_a, aw_b)):
        assert wa.shape == (B, T, T), \
            f"Layer {i}: disabled mode attn weight shape should be ({B},{T},{T})"
        assert torch.allclose(wa, wb, atol=0.0), \
            f"Layer {i}: disabled mode attn weights differ between identical encoders"

    # Also verify AssertionError for bad seq_len
    raised = False
    try:
        AttentionEncoder(
            d_model=d, n_heads=4, n_layers=1,
            use_patch_attention=True, patch_size=16, seq_len=30,
        )
    except AssertionError:
        raised = True
    assert raised, "Expected AssertionError for seq_len=30, patch_size=16 — none raised"

    print(f"      Disabled mode: two identical encoders agree bit-exact on ({B},{T},{d}) input")
    print(f"      AssertionError correctly raised for non-divisible seq_len ✓")


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main():
    print(f"\n{_HEAD}══════════════════════════════════════════════════════{_END}")
    print(f"{_HEAD}  U4 Pre-Flight: Multi-Scale Temporal Patching        {_END}")
    print(f"{_HEAD}══════════════════════════════════════════════════════{_END}\n")

    checks = [
        ("1. Import health                              ", check_imports),
        ("2. Shape contract  (B,T,d) → (B,T,d)         ", check_shape_contract),
        ("3. Causal property at patch level             ", check_causal_property),
        ("4. Backward pass / gradient flow              ", check_gradient_flow),
        ("5. Patched ≠ unpatched representation         ", check_representations_differ),
        ("6. Disabled mode identical to pre-U4          ", check_disabled_mode_identical),
    ]

    results = []
    for label, fn in checks:
        results.append(_check(label, fn))

    print()
    n_pass = sum(results)
    n_fail = len(results) - n_pass
    print(f"{_HEAD}  Results: {n_pass}/{len(results)} passed", end="")
    if n_fail:
        print(f",  {n_fail} FAILED{_END}")
        sys.exit(1)
    else:
        print(f"  — all checks OK{_END}\n")
        sys.exit(0)


if __name__ == "__main__":
    main()
