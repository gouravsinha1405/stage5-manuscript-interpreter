"""Small trainable candidate-context scorer that preserves all alternatives."""

from __future__ import annotations

import torch
from torch import nn


class ContextualCandidateScorer(nn.Module):
    def __init__(self, feature_dim: int, d_model: int = 64, heads: int = 4) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads.")
        self.projection = nn.Linear(feature_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=d_model * 2, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encoder(self.projection(features), src_key_padding_mask=padding_mask)).squeeze(-1)
