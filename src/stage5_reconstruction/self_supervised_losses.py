"""Inspectable self-supervised distribution losses for contextual refinement."""

from __future__ import annotations

import torch
from torch.nn import functional as functional


def posterior_kl_loss(prediction: torch.Tensor, target: torch.Tensor, include: torch.Tensor | None = None) -> torch.Tensor:
    """KL(target || prediction) over retained valid positions."""
    per_position = functional.kl_div(torch.log(prediction.clamp_min(1e-8)), target, reduction="none").sum(-1)
    if include is None:
        return per_position.mean()
    weights = include.to(per_position.dtype)
    return (per_position * weights).sum() / weights.sum().clamp_min(1.0)


def corrupt_posterior_input(raw: torch.Tensor, padding_mask: torch.Tensor, mask_probability: float = 0.15, span_length: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask short valid spans while retaining a valid uniform distribution at masked inputs."""
    if not 0 <= mask_probability <= 1 or span_length < 1:
        raise ValueError("Invalid masking configuration.")
    masked = torch.zeros_like(padding_mask)
    for batch in range(raw.shape[0]):
        for timestep in range(raw.shape[1]):
            if not padding_mask[batch, timestep] and torch.rand(()) < mask_probability:
                masked[batch, timestep : min(raw.shape[1], timestep + span_length)] |= ~padding_mask[batch, timestep : min(raw.shape[1], timestep + span_length)]
    corrupted = raw.clone()
    corrupted[masked] = 1.0 / raw.shape[-1]
    return corrupted, masked


def visual_tether_loss(refined: torch.Tensor, raw: torch.Tensor, branch_indicator: torch.Tensor, padding_mask: torch.Tensor, ambiguous_weight: float = 0.25) -> torch.Tensor:
    """Penalize drift from raw visual posteriors, less strongly at preserved branches."""
    if not 0 <= ambiguous_weight <= 1:
        raise ValueError("ambiguous_weight must be between zero and one.")
    weights = torch.where(branch_indicator.bool(), ambiguous_weight, 1.0)
    return posterior_kl_loss(refined, raw, include=weights * ~padding_mask)


def high_confidence_anchor_loss(refined: torch.Tensor, raw: torch.Tensor, top1_probability: torch.Tensor, branch_indicator: torch.Tensor, padding_mask: torch.Tensor, threshold: float = 0.90) -> torch.Tensor:
    """Use stable Paddle areas as non-ground-truth drift anchors."""
    include = (top1_probability >= threshold) & ~branch_indicator.bool() & ~padding_mask
    return posterior_kl_loss(refined, raw, include=include)


def multiview_consistency_loss(left: torch.Tensor, right: torch.Tensor, aligned: torch.Tensor) -> torch.Tensor:
    """Compare explicitly coordinate-aligned correlated views without probability fusion."""
    if left.shape != right.shape:
        raise ValueError("Aligned multi-view tensors must share shape.")
    squared = (left - right).square().mean(-1)
    return (squared * aligned).sum() / aligned.sum().clamp_min(1.0)
