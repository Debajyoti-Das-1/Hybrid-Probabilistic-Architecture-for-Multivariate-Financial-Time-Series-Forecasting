"""Training Engine.

Protocol:
- Optimizer: AdamW(lr=1e-3, weight_decay=1e-5)
- LR Schedule: Linear warmup (5 epochs) → Cosine annealing to 1e-5
- Gradient clipping: max_norm=1.0 every step
- Early stopping: patience=10 on validation MSE (point prediction, not NLL)
- Checkpoint: best model (lowest val MSE) + last model
- Mixed precision: CUDA only (MPS and CPU run in float32)
- Logging: loss breakdown, LR, gradient norm — every epoch

U1/U2 changes (3 surgical edits — nothing else touched):

  FIX 1 — CompositeLoss instantiation (line ~55):
    OLD: self.criterion = CompositeLoss(config.loss)
    NEW: self.criterion = CompositeLoss(
             lambda_nll=config.loss.lambda_nll,
             lambda_regime=config.loss.lambda_regime,
             lambda_early_regime=getattr(config.loss, 'lambda_early_regime', 0.01),
         )
    WHY: CompositeLoss.__init__ takes individual float kwargs, not a LossConfig
         object. Passing the dataclass directly would raise TypeError on the
         first training step. getattr(..., 0.01) is a safe fallback for any
         checkpoint that predates the lambda_early_regime field.

  FIX 2 — running dict in train_one_epoch (line ~70):
    OLD: running = {"total": 0.0, "mse": 0.0, "nll": 0.0, "regime": 0.0}
    NEW: running = {"total": 0.0, "mse": 0.0, "nll": 0.0,
                    "regime": 0.0, "early_regime": 0.0}
    WHY: early_regime is a key in the losses dict returned by CompositeLoss.
         Without it in running, the line `running[k] += losses[k].item()`
         would KeyError, or if we iterated losses.keys() instead, it would
         be silently excluded from logging. Including it here also adds it
         to the per-epoch console log and JSONL log automatically.

  FIX 3 — running dict in validate() (line ~105):
    Same change as FIX 2 — validate() has its own independent running dict.
    WHY: validate() calls self.criterion() which also returns early_regime.
         Without this key, validate() would raise KeyError on the first
         validation batch when U2 is enabled.
"""
from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from src.models.hybrid_model import HybridForecastModel
from src.training.loss import CompositeLoss
from src.utils.config import Config
from src.utils.logging import log_metrics, setup_logger

logger = logging.getLogger("hybrid_ts.training")


class Trainer:
    """Training engine for the hybrid forecast model."""

    def __init__(
        self,
        model: HybridForecastModel,
        config: Config,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        checkpoint_dir: str | Path = "outputs/checkpoints",
        log_dir: str | Path = "outputs/logs",
    ):
        self.model = model.to(device)
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # ── FIX 1: pass individual floats, not the LossConfig object ──────
        # CompositeLoss.__init__(lambda_nll, lambda_regime, lambda_early_regime, ...)
        # getattr fallbacks handle checkpoints predating the respective fields.
        self.criterion = CompositeLoss(
            lambda_nll=config.loss.lambda_nll,
            lambda_regime=config.loss.lambda_regime,
            lambda_early_regime=getattr(config.loss, "lambda_early_regime", 0.01),
            lambda_reg=config.loss.lambda_reg,
            # Intervention 2: gate entropy bonus — getattr for backward compat
            lambda_gate_entropy=getattr(config.loss, "lambda_gate_entropy", 0.05),
        )

        tc = config.training

        # ── Intervention 1: encoder-specific learning rates ───────────────
        #
        # Root cause of TCN dominance: the TCN (dilated causal convolutions)
        # converges faster than BiLSTM/Attention on local patterns, monopolises
        # the fusion gate early in training, and the other encoders never
        # recover traction.
        #
        # Fix: give the TCN encoder a LOWER learning rate (tc.lr * tcn_lr_scale)
        # while all other parameters use tc.lr.  This directly slows the TCN's
        # convergence without changing its architecture or adding parameters.
        #
        # Default: tcn_lr_scale=0.3 → TCN LR=3e-4, others LR=1e-3.
        #
        # Scheduler note: both LinearLR and CosineAnnealingLR in SequentialLR
        # apply independently to every param group using each group's base_lr
        # (captured at scheduler-creation time).  No per-group scheduler is
        # needed — PyTorch's _LRScheduler base class iterates param_groups.
        #
        #   Warmup start: group0 = tc.lr * tcn_lr_scale * 0.01 = 3e-6
        #                 group1 = tc.lr * 0.01              = 1e-5
        #   Warmup end  : group0 = tc.lr * tcn_lr_scale      = 3e-4
        #                 group1 = tc.lr                      = 1e-3
        #   Cosine floor: both → eta_min = 1e-5
        tcn_lr_scale = getattr(tc, "tcn_lr_scale", 0.3)

        if hasattr(model, "tcn_encoder") and tcn_lr_scale != 1.0:
            # HybridForecastModel: give TCN a lower LR to prevent gate dominance.
            # StandaloneEncoderModel (ablations in run_tier3.py) does NOT have
            # tcn_encoder, so we fall back to a single param group for those.
            tcn_params    = list(model.tcn_encoder.parameters())
            tcn_param_ids = {id(p) for p in tcn_params}
            other_params  = [p for p in model.parameters() if id(p) not in tcn_param_ids]
            self.optimizer = AdamW(
                [
                    {"params": tcn_params,   "lr": tc.lr * tcn_lr_scale},  # slower
                    {"params": other_params, "lr": tc.lr},                  # normal
                ],
                weight_decay=tc.weight_decay,
            )
        else:
            # Ablation models or tcn_lr_scale=1.0: single param group, standard LR
            self.optimizer = AdamW(
                model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay,
            )

        # LR Schedule: linear warmup → cosine annealing
        # Applies to BOTH param groups simultaneously via base_lrs captured
        # at construction time (group0 base = tc.lr*tcn_lr_scale,
        # group1 base = tc.lr).  The ratio is preserved throughout warmup;
        # cosine decay then brings both groups down to eta_min=1e-5.
        warmup_sched = LinearLR(
            self.optimizer, start_factor=0.01, end_factor=1.0,
            total_iters=tc.warmup_epochs,
        )
        cosine_epochs = max(tc.max_epochs - tc.warmup_epochs, 1)
        cosine_sched = CosineAnnealingLR(
            self.optimizer,
            T_max=cosine_epochs,
            eta_min=1e-5,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[min(tc.warmup_epochs, tc.max_epochs - 1)],
        )

        # Mixed precision (unchanged)
        self.use_amp = device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # Early stopping state (unchanged)
        self.best_val_mse = float("inf")
        self.patience_counter = 0
        self.best_model_state = None

        # Logger (unchanged)
        self.train_logger = setup_logger("hybrid_ts.train", log_dir=log_dir)

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch. Returns average losses."""
        self.model.train()

        # ── FIX 2: add early_regime to running dict ───────────────────────
        # gate_entropy added (Intervention 2): always present in CompositeLoss
        # output so including it here gives free JSONL logging with no extra code.
        running = {
            "total": 0.0, "mse": 0.0, "nll": 0.0,
            "regime": 0.0, "early_regime": 0.0, "gate_entropy": 0.0,
        }
        n_batches = 0
        last_grad_norm = 0.0

        for batch in self.train_loader:
            x            = batch["x"].to(self.device)
            tau          = batch["tau"].to(self.device)
            y            = batch["y"].to(self.device)
            regime_label = batch["regime_label"].to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(x, tau)
                    losses  = self.criterion(outputs, y, regime_label)
                self.scaler.scale(losses["total"]).backward()
                self.scaler.unscale_(self.optimizer)
                gn = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.training.grad_clip,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(x, tau)
                losses  = self.criterion(outputs, y, regime_label)
                losses["total"].backward()
                gn = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.training.grad_clip,
                )
                self.optimizer.step()

            for k in running:
                running[k] += losses[k].item()
            last_grad_norm = gn.item() if isinstance(gn, torch.Tensor) else gn
            n_batches += 1

        avg = {k: v / max(n_batches, 1) for k, v in running.items()}
        avg["lr"]        = self.optimizer.param_groups[0]["lr"]
        avg["grad_norm"] = last_grad_norm
        return avg

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation. Returns average losses."""
        self.model.eval()

        # ── FIX 3: add early_regime to running dict ───────────────────────
        # gate_entropy added (Intervention 2): mirrors train_one_epoch running dict.
        running = {
            "total": 0.0, "mse": 0.0, "nll": 0.0,
            "regime": 0.0, "early_regime": 0.0, "gate_entropy": 0.0,
        }
        n_batches = 0

        for batch in self.val_loader:
            x            = batch["x"].to(self.device)
            tau          = batch["tau"].to(self.device)
            y            = batch["y"].to(self.device)
            regime_label = batch["regime_label"].to(self.device)

            outputs = self.model(x, tau)
            losses  = self.criterion(outputs, y, regime_label)

            for k in running:
                running[k] += losses[k].item()
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in running.items()}

    def train(self, tier_name: str = "tier1") -> Dict[str, float]:
        """Full training loop with early stopping. Returns best val metrics."""
        tc = self.config.training
        logger.info(f"Starting training: {tier_name}, max_epochs={tc.max_epochs}")
        best_metrics = {}

        for epoch in range(1, tc.max_epochs + 1):
            t0       = time.time()
            train_m  = self.train_one_epoch(epoch)
            val_m    = self.validate()
            self.scheduler.step()
            elapsed  = time.time() - t0

            # Structured JSONL log — includes early_regime (U2) and gate_entropy (I2)
            all_m = {
                "epoch":              epoch,
                "train_loss":         train_m["total"],
                "train_mse":          train_m["mse"],
                "train_nll":          train_m["nll"],
                "train_regime":       train_m["regime"],
                "train_early_regime": train_m["early_regime"],    # U2
                "train_gate_entropy": train_m["gate_entropy"],    # Intervention 2
                "val_loss":           val_m["total"],
                "val_mse":            val_m["mse"],
                "val_nll":            val_m["nll"],
                "val_regime":         val_m["regime"],
                "val_early_regime":   val_m["early_regime"],      # U2
                "val_gate_entropy":   val_m["gate_entropy"],      # Intervention 2
                "lr":                 train_m["lr"],
                "grad_norm":          train_m["grad_norm"],
                "epoch_time":         elapsed,
            }
            log_metrics(self.train_logger, epoch, all_m)

            # Console log — show early_regime + gate_entropy for first 5 epochs
            # gate_entropy: monitors Intervention 2 effectiveness.
            # At init expect ~1.0 (near-uniform gate); healthy training should
            # stay in 0.8–1.1 range rather than collapsing toward 0.
            if epoch % 10 == 0 or epoch <= 5:
                extra = (
                    f"early_regime={train_m['early_regime']:.6f} | "
                    f"gate_ent={train_m['gate_entropy']:.4f} | "
                    if epoch <= 5
                    else ""
                )
                logger.info(
                    f"Epoch {epoch:3d}/{tc.max_epochs} | "
                    f"train_mse={train_m['mse']:.6f} | "
                    f"val_mse={val_m['mse']:.6f} | "
                    f"{extra}"
                    f"lr={train_m['lr']:.2e} | {elapsed:.1f}s"
                )

            # Early stopping on val MSE (unchanged)
            if val_m["mse"] < self.best_val_mse:
                self.best_val_mse   = val_m["mse"]
                self.patience_counter = 0
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                best_metrics = val_m.copy()
                self._save_checkpoint(
                    self.checkpoint_dir / f"{tier_name}_best.pt", epoch, val_m,
                )
            else:
                self.patience_counter += 1

            if self.patience_counter >= tc.early_stopping_patience:
                logger.info(
                    f"Early stopping at epoch {epoch}. "
                    f"Best val MSE: {self.best_val_mse:.6f}"
                )
                break

        # Save last + restore best (unchanged)
        self._save_checkpoint(
            self.checkpoint_dir / f"{tier_name}_last.pt", epoch, val_m,
        )
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info(f"Restored best model (val MSE={self.best_val_mse:.6f})")

        return best_metrics

    def _save_checkpoint(
        self, path: Path, epoch: int, metrics: Dict[str, float],
    ) -> None:
        torch.save(
            {
                "epoch":                epoch,
                "model_state_dict":     self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "config":               self.config,
                "metrics":              metrics,
            },
            path,
        )