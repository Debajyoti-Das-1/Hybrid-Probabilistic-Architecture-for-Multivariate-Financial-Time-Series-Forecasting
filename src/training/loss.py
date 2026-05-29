"""Composite loss function for the Hybrid Probabilistic Forecasting Architecture.

L_total = L_MSE + lambda_nll * L_NLL + lambda_regime * L_regime
                + lambda_early_regime * L_early_regime          ← U2 addition
                - lambda_gate_entropy * H(gate)                 ← fix-session-01 addition
                + lambda_sigma_reg * max(sigma_floor - sigma, 0) ← fix-session-02 addition

L_MSE:          MSE between point_pred and target OHLC log-returns.
L_NLL:          Negative log-likelihood under Student-t distribution.
                Forces the model to learn calibrated uncertainty.
                Uses torch.distributions.StudentT(loc=mu, scale=sigma, df=nu).
L_regime:       Cross-entropy between regime_logits (full head on H_fused)
                and soft regime labels. Primary regime supervision.
L_early_regime: Cross-entropy between regime_logits_early (early head on
                raw encoder pool) and the SAME soft regime labels.
                This is the U2 fix — gives the early_regime_head a direct
                gradient signal so its 4 parameters are no longer grad-dead.
                lambda_early_regime is intentionally small (0.1 * lambda_regime)
                because the early head is a helper, not a primary objective.

IMPORTANT notes:
- ν is clamped to (2.01, 100) before constructing the StudentT distribution
  to prevent numerical issues at the boundary (ν must be > 2 for finite variance).
- label_smoothing=0.0 in CrossEntropyLoss — smoothing is already in the
  soft labels (τ=0.1); double-smoothing would over-regularise.
- All three primary losses are logged separately for diagnostic monitoring.
- regime_logits_early and L_early_regime are skipped silently if
  regime_logits_early is None (i.e., when regime_conditioned_fusion=False
  or the regime head is not yet enabled).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CompositeLoss(nn.Module):
    """Composite training loss.

    Parameters
    ----------
    lambda_nll : float
        Weight for Student-t NLL loss. Default 0.5.
        Set to 0.0 to reproduce MSE-only (Tier 1) behaviour.
    lambda_regime : float
        Weight for full regime CE loss. Default 0.1.
        Ablation A4 showed 0.5 reduces MSE by 15% — consider tuning.
    lambda_early_regime : float
        Weight for early regime auxiliary CE loss (U2 fix). Default 0.01.
        Kept small — early head is a routing helper, not a prediction target.
    lambda_reg : float
        L2 regularisation weight (applied externally via AdamW weight_decay,
        but included here for completeness / manual use). Default 1e-5.
    lambda_gate_entropy : float
        Weight for the gate entropy BONUS (Intervention 2 / fix-session-01).
        Entropy H(gate) = -sum(p * log(p)) is maximised at log(3) ≈ 1.099
        (uniform gate, all encoders contribute equally) and minimised at 0
        (one encoder monopolises the gate).  We SUBTRACT this from the total
        loss so that higher entropy = lower total loss = model is rewarded for
        diversity.  0.05 is chosen to be meaningful without overwhelming the
        primary MSE/NLL objectives.  Set to 0.0 to disable.
    lambda_sigma_reg : float
        Weight for the sigma floor penalty (fix-session-02).
        Even with a balanced gate, the Student-t head learns overconfident
        σ ≈ 0.007 because narrow CIs reduce NLL when point predictions are
        close to targets.  This penalty adds a one-sided hinge loss that
        pushes σ above sigma_floor (0.010, the baseline σ mean), preventing
        calibration collapse without constraining σ from above.
        L_sigma_reg = mean(max(sigma_floor - sigma, 0))
        Set to 0.0 to disable.  Default 2.0 chosen so that a σ deficit of
        0.003 (0.010 - 0.007) contributes ~0.006 to total loss — comparable
        to the MSE term and strong enough to be noticed by the optimiser.
    """

    def __init__(
        self,
        lambda_nll: float = 1.0,           # raised from 0.5 — calibration matters as much as MSE
        lambda_regime: float = 0.1,
        lambda_early_regime: float = 0.01,
        lambda_reg: float = 1e-5,
        lambda_gate_entropy: float = 0.05,
        lambda_sigma_reg: float = 2.0,     # sigma floor penalty (fix-session-02)
        sigma_floor: float = 0.010,        # baseline sigma mean — don't go below this
    ):
        super().__init__()
        self.lambda_nll           = lambda_nll
        self.lambda_regime        = lambda_regime
        self.lambda_early_regime  = lambda_early_regime
        self.lambda_reg           = lambda_reg
        self.lambda_gate_entropy  = lambda_gate_entropy
        self.lambda_sigma_reg     = lambda_sigma_reg
        self.sigma_floor          = sigma_floor
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=0.0)

    def forward(
        self,
        model_output: Dict[str, Optional[torch.Tensor]],
        y_true: torch.Tensor,
        regime_labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute all loss components.

        Parameters
        ----------
        model_output : dict
            Output dict from HybridForecastModel.forward(). Expected keys:
                'point_pred'          : (B, k, n_feat)
                'mu'                  : (B, k, n_feat) or None
                'sigma'               : (B, k, n_feat) or None
                'nu'                  : (B, k, n_feat) or None
                'regime_logits'       : (B, 3) or None
                'regime_logits_early' : (B, 3) or None   ← U2
        y_true : Tensor (B, k, n_feat)
            Target OHLC log-returns (denormalized before metric computation,
            but loss is computed in normalized space — consistent with training).
        regime_labels : Tensor (B, 3)
            Soft one-hot regime labels (already label-smoothed with τ=0.1).

        Returns
        -------
        dict with keys:
            'total'         : scalar — weighted sum of all active losses
            'mse'           : scalar
            'nll'           : scalar or 0.0 if distributional head inactive
            'regime'        : scalar or 0.0 if regime head inactive
            'early_regime'  : scalar or 0.0 if early head inactive / U2 off
            'gate_entropy'  : scalar — entropy of mean gate distribution (always present)
            'sigma_reg'     : scalar — sigma floor penalty (always present, 0 if sigma >= floor)
        """
        losses: Dict[str, torch.Tensor] = {}

        # ── L_MSE ────────────────────────────────────────────────────────
        point_pred = model_output["point_pred"]
        losses["mse"] = F.mse_loss(point_pred, y_true)

        # ── L_NLL (Student-t) ────────────────────────────────────────────
        mu    = model_output.get("mu")
        sigma = model_output.get("sigma")
        nu    = model_output.get("nu")

        if mu is not None and sigma is not None and nu is not None:
            # Clamp nu to (2.01, 100) — prevents numerical instability
            # at boundary (nu=2 → infinite variance; nu→∞ → Gaussian)
            nu_clamped = nu.clamp(min=2.01, max=100.0)

            # Defensive asserts — catch NaN/inf early during debugging
            assert (sigma > 0).all(), "sigma must be > 0 before NLL computation"
            assert torch.isfinite(mu).all(),    "mu contains NaN/inf"
            assert torch.isfinite(sigma).all(), "sigma contains NaN/inf"

            dist  = torch.distributions.StudentT(
                df=nu_clamped, loc=mu, scale=sigma
            )
            losses["nll"] = -dist.log_prob(y_true).mean()
        else:
            losses["nll"] = torch.tensor(0.0, device=point_pred.device)

        # ── L_regime (full head on H_fused) ──────────────────────────────
        regime_logits = model_output.get("regime_logits")

        if regime_logits is not None:
            # regime_labels are soft (already smoothed) — use KL-style CE:
            # CE(soft_label, logits) = -sum(soft_label * log_softmax(logits))
            log_probs = F.log_softmax(regime_logits, dim=-1)       # (B, 3)
            losses["regime"] = -(regime_labels * log_probs).sum(dim=-1).mean()
        else:
            losses["regime"] = torch.tensor(0.0, device=point_pred.device)

        # ── L_early_regime (early head on raw encoder pool) — U2 fix ─────
        # This is the ONLY gradient path into early_regime_head.
        # Without this term, those 4 parameters receive no gradient at all.
        # lambda_early_regime is small (0.01) — the early head is a routing
        # helper; we do not want it to dominate the training signal.
        regime_logits_early = model_output.get("regime_logits_early")

        if regime_logits_early is not None:
            log_probs_early = F.log_softmax(regime_logits_early, dim=-1)
            losses["early_regime"] = (
                -(regime_labels * log_probs_early).sum(dim=-1).mean()
            )
        else:
            losses["early_regime"] = torch.tensor(0.0, device=point_pred.device)

        # ── Total (primary terms) ──────────────────────────────────────────
        losses["total"] = (
            losses["mse"]
            + self.lambda_nll          * losses["nll"]
            + self.lambda_regime       * losses["regime"]
            + self.lambda_early_regime * losses["early_regime"]
        )

        # ── Gate entropy bonus (Intervention 2 / fix-session-01) ──────────
        #
        # Purpose: prevent one encoder (typically TCN after U3+U4) from
        # monopolising the fusion gate.  The gate produces a (B, T, 3) weight
        # tensor where the 3 values sum to 1 per timestep (softmax output from
        # ConcatGateFusion / CrossEncoderAttention).
        #
        # We compute the MEAN gate distribution across batch and time to get
        # a single 3-vector p, then compute its Shannon entropy H(p).
        #
        # H(p) = -sum(p_i * log(p_i))
        #   Maximum: log(3) ≈ 1.099  (uniform: all encoders contribute equally)
        #   Minimum: 0               (degenerate: one encoder takes all weight)
        #
        # We SUBTRACT lambda_gate_entropy * H(p) from the total loss, so:
        #   Higher entropy → lower total loss → model is rewarded for diversity.
        #
        # The +1e-8 guard prevents log(0) without meaningfully distorting the
        # gradient (adds ≈ 0 to probabilities that are already near-zero).
        #
        # gate_weights is always present in HybridForecastModel output (Stage 4),
        # but we guard with `is not None` for safety in unit tests that may mock
        # the model output dict.
        gate_weights = model_output.get("gate_weights")
        if gate_weights is not None and self.lambda_gate_entropy > 0:
            # mean gate distribution: (B, T, 3) → (3,)
            mean_gate   = gate_weights.mean(dim=(0, 1))
            # Shannon entropy: scalar in [0, log(3)]
            gate_entropy = -(mean_gate * (mean_gate + 1e-8).log()).sum()
            losses["gate_entropy"] = gate_entropy
            # Subtract: higher entropy = lower total loss = encoder diversity rewarded
            losses["total"] = losses["total"] - self.lambda_gate_entropy * gate_entropy
        else:
            losses["gate_entropy"] = torch.tensor(
                0.0, device=model_output["point_pred"].device
            )

        # ── Sigma floor penalty (fix-session-02) ──────────────────────────
        #
        # Problem: Even with a balanced gate, the Student-t head learns
        # overconfident σ ≈ 0.007 (baseline was σ ≈ 0.011).  The NLL loss
        # alone does not prevent this because narrow CIs reduce NLL whenever
        # point predictions are close to targets — the model exploits this.
        #
        # Fix: one-sided hinge loss that penalises σ < sigma_floor.
        #   L_sigma_reg = mean(max(sigma_floor - sigma, 0))
        #
        # This is strictly one-sided: σ above the floor is free (no upper
        # constraint), σ below the floor pays a linear cost proportional to
        # the deficit.  sigma_floor = 0.010 is the baseline σ mean, chosen
        # as the minimum acceptable uncertainty level for IBM daily log-returns.
        #
        # With lambda_sigma_reg = 2.0: a deficit of 0.003 (0.010 - 0.007, the
        # observed collapse) contributes 2.0 * 0.003 = 0.006 to total loss —
        # comparable to the MSE term, strong enough to resist collapse.
        if sigma is not None and self.lambda_sigma_reg > 0:
            sigma_penalty = torch.clamp(self.sigma_floor - sigma, min=0.0).mean()
            losses["sigma_reg"] = sigma_penalty
            losses["total"]     = losses["total"] + self.lambda_sigma_reg * sigma_penalty
        else:
            losses["sigma_reg"] = torch.tensor(
                0.0, device=model_output["point_pred"].device
            )

        return losses