"""Baseline Models for Comparison.

All baselines use the SAME data pipeline, preprocessing, and evaluation code.
Implemented: Naive, standalone LSTM, standalone TCN, standalone Transformer.
ARIMA and TFT are optional stretch goals.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from src.models.encoders.tcn import TCNEncoder
from src.models.encoders.attention import AttentionEncoder
from src.models.encoders.bilstm import BiLSTMEncoder
from src.models.heads.point_head import PointForecastHead
from src.models.hybrid_model import Time2Vec
from src.utils.config import ModelConfig


class StandaloneEncoderModel(nn.Module):
    """Single-encoder baseline with point prediction head.

    Used for: standalone LSTM, standalone TCN, standalone Transformer.
    Shares the same Time2Vec + input projection + point head as the hybrid.
    """

    def __init__(self, config: ModelConfig, encoder_type: str = "lstm"):
        super().__init__()
        self.config = config
        d = config.d_model

        self.time2vec = Time2Vec(config.d_t)
        self.input_proj = nn.Linear(config.n_feat_in + config.d_t, d)

        if encoder_type == "lstm":
            self.encoder = BiLSTMEncoder(
                d_model=d, n_layers=config.bilstm.layers,
                dropout=config.bilstm.dropout,
            )
        elif encoder_type == "tcn":
            self.encoder = TCNEncoder(
                d_model=d, kernel_size=config.tcn.kernel_size,
                n_layers=config.tcn.layers, dropout=config.tcn.dropout,
            )
        elif encoder_type == "transformer":
            self.encoder = AttentionEncoder(
                d_model=d, n_heads=config.attention.heads,
                n_layers=config.attention.layers, dropout=config.attention.dropout,
            )
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        self.encoder_type = encoder_type
        self.point_head = PointForecastHead(
            d_model=d, k=config.k, n_feat_out=config.n_feat_out,
        )

    def forward(
        self, x: torch.Tensor, tau: torch.Tensor
    ) -> Dict[str, Optional[torch.Tensor]]:
        t2v = self.time2vec(tau)
        h = self.input_proj(torch.cat([x, t2v], dim=-1))

        if self.encoder_type == "transformer":
            h_enc, attn_weights = self.encoder(h)
        else:
            h_enc = self.encoder(h)
            attn_weights = []

        h_last = h_enc[:, -1, :]
        point_pred = self.point_head(h_last)

        return {
            "point_pred": point_pred,
            "mu": None, "sigma": None, "nu": None,
            "regime_logits": None,
            "gate_weights": None,
            "fused": h_enc,
            "attn_weights": attn_weights,
        }


class NaiveBaseline:
    """Last-value-repeat baseline (no learning).

    For each forecast step, predict the last observed log-return.
    """

    @staticmethod
    def predict(x: torch.Tensor, k: int = 5) -> torch.Tensor:
        """
        x: (batch, T, n_features)
        Returns: (batch, k, 4) — repeat last OHLC log-return k times
        """
        last_val = x[:, -1, :4]  # (batch, 4) — last OHLC log-returns
        return last_val.unsqueeze(1).expand(-1, k, -1)