"""Hyperparameter configuration using dataclasses.

All hyperparameters are defined here — no magic numbers in model code.
Loads from configs/default.yaml or can be overridden programmatically.

U1 fields added to ModelConfig:
    volatility_memory    : bool  — enable gated volatility memory GRU
    vol_memory_hidden    : int   — GRU hidden size (~8K params at 32)

U2 fields added to ModelConfig:
    regime_conditioned_fusion : bool  — enable regime gate on fusion logits
    regime_gate_temperature   : float — softmax temperature for regime scale
                                        lower = sharper per-regime routing

U3 fields added to ModelConfig:
    feature_graph         : bool  — enable FeatureGNN before input projection
                                    set False to reproduce pre-U3 results exactly
    feature_graph_dropout : float — dropout on GCN branch before residual add

U4 fields added to ModelConfig:
    use_patch_attention   : bool  — enable PatchTST-style temporal patching in
                                    the Attention encoder; set False to reproduce
                                    pre-U4 per-timestep results exactly
    patch_size            : int   — timesteps per patch; T must be divisible by
                                    this value.  Valid choices for T=128:
                                      8  → 16 patches (fine-grained, ~2 weeks)
                                      16 → 8 patches  (default, ~1 month)
                                      32 → 4 patches  (coarse, ~6 weeks)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class TCNConfig:
    layers: int = 4
    kernel_size: int = 3
    # Intervention 3: increased from 0.2 → 0.35 to reduce TCN gate dominance.
    # Higher TCN dropout makes the TCN less reliable during training, so the
    # gate is pushed to allocate more weight to BiLSTM and Attention.
    # BiLSTM/Attention dropout (0.2 / 0.1) is deliberately left unchanged so
    # the asymmetry is in TCN's direction only.
    dropout: float = 0.35


@dataclass
class AttentionConfig:
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1


@dataclass
class BiLSTMConfig:
    layers: int = 2
    hidden_size: int = 64   # d_model // 2 per direction
    dropout: float = 0.2


@dataclass
class ModelConfig:
    # --- Core dimensions (unchanged) ---
    d_model: int = 128
    d_t: int = 16           # Time2Vec dimensions
    T: int = 128            # Lookback window
    k: int = 5              # Forecast horizon
    n_feat_out: int = 4     # OHLC outputs
    n_feat_in: int = 20     # Set dynamically after preprocessing

    # --- Sub-configs (unchanged) ---
    tcn: TCNConfig = field(default_factory=TCNConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    bilstm: BiLSTMConfig = field(default_factory=BiLSTMConfig)

    # --- Fusion (unchanged keys) ---
    fusion: str = "cross_attention"     # "concat_gate" | "cross_attention"
    cross_attention_heads: int = 2

    # --- U1: Gated volatility memory ---
    # Set volatility_memory=False to reproduce pre-U1 results exactly.
    volatility_memory: bool = True
    vol_memory_hidden: int = 32         # GRU hidden size; ~8K params

    # --- U2: Regime-conditioned fusion ---
    # Set regime_conditioned_fusion=False to reproduce pre-U2 results exactly.
    regime_conditioned_fusion: bool = True
    regime_gate_temperature: float = 1.0    # 1.0 = neutral; 0.5 = sharper routing

    # --- U3: Feature Dependency GNN ---
    # Set feature_graph=False to reproduce pre-U3 results exactly.
    # When True, a single GCN layer is inserted BEFORE input_proj (Stage 1).
    # The GCN learns a feature adjacency matrix initialised with domain-knowledge
    # edges (OHLC, MACD, ATR, OBV, RSI relationships) and enriches the 12 raw
    # features before they are projected to d_model.
    feature_graph: bool = True
    feature_graph_dropout: float = 0.1     # dropout on GCN branch

    # --- U4: Multi-Scale Temporal Patching (Attention Encoder only) ---
    # Set use_patch_attention=False to reproduce pre-U4 results exactly.
    # When True, the Attention encoder partitions T timesteps into
    # non-overlapping patches of patch_size timesteps each, projects each
    # patch to a single d_model token, and runs the Transformer on
    # n_patches = T // patch_size tokens instead of T tokens.
    # The output is upsampled back to (B, T, d_model) via repeat_interleave
    # before reaching the fusion layer — the external interface is unchanged.
    # patch_size must divide T evenly; for T=128 valid values are 8, 16, 32.
    use_patch_attention: bool = True
    patch_size: int = 16                   # default: 8 patches of 16 days


@dataclass
class LossConfig:
    lambda_nll: float = 0.5
    lambda_regime: float = 0.1
    lambda_reg: float = 1e-5
    lambda_early_regime: float = 0.01
    # Intervention 2: gate entropy bonus weight.
    # Rewards the model for using all three encoders uniformly (max entropy
    # = log(3) ≈ 1.099 at uniform gate; 0 at collapsed/degenerate gate).
    # Added as a BONUS (subtracted from total loss) to discourage TCN dominance.
    lambda_gate_entropy: float = 0.05
    lambda_sigma_reg: float = 2.0
    sigma_floor: float = 0.010


@dataclass
class TrainingConfig:
    batch_size: int = 64
    max_epochs: int = 150
    lr: float = 1e-3
    weight_decay: float = 1e-5
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    early_stopping_patience: int = 10
    # Intervention 1: TCN learning-rate scale factor.
    # TCN LR = lr * tcn_lr_scale; all other parameters use lr.
    # The TCN converges faster on local patterns (dilated causal convolutions)
    # than BiLSTM/Attention, monopolising the gate early in training.
    # Slowing its LR directly addresses the root cause without adding params.
    # 0.3 → TCN LR = 3e-4, others = 1e-3.
    tcn_lr_scale: float = 0.3


@dataclass
class DataConfig:
    ticker: str = "^NSEI"
    start_date: str = "2015-01-01"
    end_date: str = "2024-12-31"
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    regime_threshold: float = 0.05
    regime_lookahead: int = 20


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    walk_forward_folds: int = 5

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Load config from a YAML file."""
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        model_raw = raw.get("model", {})
        tcn_cfg    = TCNConfig(**model_raw.pop("tcn", {}))
        attn_cfg   = AttentionConfig(**model_raw.pop("attention", {}))
        bilstm_cfg = BiLSTMConfig(**model_raw.pop("bilstm", {}))
        model_cfg  = ModelConfig(
            tcn=tcn_cfg, attention=attn_cfg, bilstm=bilstm_cfg, **model_raw
        )

        training_cfg = TrainingConfig(**raw.get("training", {}))
        loss_cfg     = LossConfig(**raw.get("loss", {}))
        data_cfg     = DataConfig(**raw.get("data", {}))

        return cls(
            model=model_cfg,
            training=training_cfg,
            loss=loss_cfg,
            data=data_cfg,
            walk_forward_folds=raw.get("walk_forward_folds", 5),
        )


def get_default_config() -> Config:
    """Return default config, loading from YAML if available."""
    yaml_path = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
    if yaml_path.exists():
        return Config.from_yaml(yaml_path)
    return Config()