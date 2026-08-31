"""Small residual PyTorch refiner tethered to immutable visual CTC posteriors."""

from __future__ import annotations

import torch
from torch import nn


class ContextualPosteriorRefiner(nn.Module):
    def __init__(self, vocab_size: int, feature_dim: int, d_model: int = 128, layers: int = 3, heads: int = 4, d_symbol: int = 96, residual_scale: float = 0.10, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % heads or d_symbol < 1 or residual_scale <= 0:
            raise ValueError("d_model must divide heads; d_symbol and residual_scale must be positive.")
        self.residual_scale = residual_scale
        self.symbol_embedding = nn.Embedding(vocab_size, d_symbol)
        self.input_projection = nn.Linear(d_symbol + feature_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=heads, dim_feedforward=d_model * 4, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers, norm=nn.LayerNorm(d_model))
        self.correction_head = nn.Linear(d_model, vocab_size)
        self.reconstruction_head = nn.Linear(d_model, vocab_size)
        nn.init.zeros_(self.correction_head.weight)
        nn.init.zeros_(self.correction_head.bias)

    def probability_weighted_embedding(self, posterior: torch.Tensor) -> torch.Tensor:
        return posterior @ self.symbol_embedding.weight

    def forward(self, raw_posterior: torch.Tensor, features: torch.Tensor, padding_mask: torch.Tensor | None = None, embedding_posterior: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if raw_posterior.ndim != 3 or raw_posterior.shape[-1] != self.symbol_embedding.num_embeddings:
            raise ValueError("raw_posterior must have shape [B, T, vocab_size].")
        if features.shape[:2] != raw_posterior.shape[:2]:
            raise ValueError("features must share [B, T] with raw_posterior.")
        if padding_mask is not None and padding_mask.shape != raw_posterior.shape[:2]:
            raise ValueError("padding_mask must have shape [B, T].")
        if embedding_posterior is not None and embedding_posterior.shape != raw_posterior.shape:
            raise ValueError("embedding_posterior must have shape [B, T, vocab_size].")
        embedding = self.probability_weighted_embedding(raw_posterior if embedding_posterior is None else embedding_posterior)
        projected = self.input_projection(torch.cat((embedding, features), dim=-1))
        if padding_mask is not None:
            projected = projected.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        contextual = self.encoder(projected, src_key_padding_mask=padding_mask)
        delta_logits = self.correction_head(contextual)
        masked_reconstruction_posterior = torch.softmax(self.reconstruction_head(contextual), dim=-1)
        refined_logits = torch.log(raw_posterior.clamp_min(1e-8)) + self.residual_scale * torch.tanh(delta_logits)
        refined_posterior = torch.softmax(refined_logits, dim=-1)
        if not torch.allclose(refined_posterior.sum(-1), torch.ones_like(refined_posterior.sum(-1)), atol=1e-5):
            raise RuntimeError("Refined posterior rows are not normalized.")
        return {"symbol_embedding": embedding, "projected_features": projected, "contextual_embedding": contextual, "delta_logits": delta_logits, "masked_reconstruction_posterior": masked_reconstruction_posterior, "refined_posterior": refined_posterior}

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
