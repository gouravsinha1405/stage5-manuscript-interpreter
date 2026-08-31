"""Load immutable CTC sidecars and derive posterior-weighted timestep features."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .symbol_metadata import CATEGORIES, category_index, vocabulary_metadata


DIAGNOSTIC_FEATURES = (
    "blank_probability",
    "existence_probability",
    "normalized_entropy",
    "top1_probability",
    "top1_top2_margin",
    "best_nonblank_probability",
    "blank_nonblank_gap",
    "normalized_source_x",
    "valid_content_fraction",
    "maps_to_padding",
    "is_branch_candidate",
    "is_probe_candidate",
    "weak_top1_probability",
    "small_top1_top2_margin",
    "blank_nonblank_competition",
    "unstable_symbol_existence",
    "competitive_identity_switch",
    "competitive_identity_reversal",
    "very_weak_top1_probability",
    "extremely_small_top1_top2_margin",
    "repeated_existence_indecision",
    "multiple_branch_signals",
)

POSITIONAL_FEATURES = ("normalized_timestep_position", "approximate_normalized_source_x_position")


def source_x_center(timestep: dict[str, Any], width: int, padding: bool) -> float:
    """Use approximate source-line X when recorded; recognizer-local X is a compatibility fallback."""
    if padding:
        return 1.0
    source_center = timestep.get("source_line_x_center_estimate")
    if source_center is not None:
        return float(source_center) / width
    local_center = timestep.get("x_center_estimate")
    if local_center is None:
        return 1.0
    return float(local_center) / width


@dataclass(frozen=True)
class ReconstructionFeatures:
    """Non-probabilistic context features and their separate evidence components."""

    feature_tensor: torch.Tensor
    diagnostic_features: torch.Tensor
    category_features: torch.Tensor
    positional_features: torch.Tensor
    padding_mask: torch.Tensor
    symbol_metadata: list[dict[str, Any]]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return (*DIAGNOSTIC_FEATURES, *CATEGORIES, *POSITIONAL_FEATURES)


def refinement_diagnostics(raw: torch.Tensor, refined: torch.Tensor, padding_mask: torch.Tensor, branch_indicator: torch.Tensor, blank_index: int) -> dict[str, float | int]:
    """Measure neural drift without interpreting any posterior as transcription correctness."""
    if raw.shape != refined.shape or raw.ndim != 2 or padding_mask.shape != raw.shape[:1] or branch_indicator.shape != raw.shape[:1]:
        raise ValueError("Raw/refined posteriors and timestep masks have incompatible shapes.")
    valid = ~padding_mask
    stable = valid & ~branch_indicator.bool()
    branch = valid & branch_indicator.bool()
    per_timestep_drift = (refined - raw).abs().mean(-1)
    raw_log = raw.clamp_min(1e-8).log()
    refined_log = refined.clamp_min(1e-8).log()
    kl_p_to_q = (raw * (raw_log - refined_log)).sum(-1)
    kl_q_to_p = (refined * (refined_log - raw_log)).sum(-1)

    def mean_or_zero(values: torch.Tensor, include: torch.Tensor) -> float:
        return max(0.0, float(values[include].mean())) if bool(include.any()) else 0.0

    raw_top1 = raw.argmax(-1)
    refined_top1 = refined.argmax(-1)
    return {
        "mean_kl_p_to_q": mean_or_zero(kl_p_to_q, valid),
        "mean_kl_q_to_p": mean_or_zero(kl_q_to_p, valid),
        "maximum_timestep_drift": float(per_timestep_drift[valid].max()) if bool(valid.any()) else 0.0,
        "mean_stable_region_drift": mean_or_zero(per_timestep_drift, stable),
        "mean_branch_region_drift": mean_or_zero(per_timestep_drift, branch),
        "top1_symbol_changes": int(((raw_top1 != refined_top1) & valid).sum()),
        "blank_existence_decision_changes": int((((raw_top1 == blank_index) != (refined_top1 == blank_index)) & valid).sum()),
    }


def save_reconstruction_feature_tensor(output_path: Path, evidence: dict[str, Any], evidence_path: Path, representation: ReconstructionFeatures, raw: torch.Tensor, model_outputs: dict[str, torch.Tensor], model_config: dict[str, Any]) -> None:
    """Persist P, non-probabilistic features, H, Q, and immutable Stage-5 provenance together."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema_version": "stage6a.reconstruction_feature_tensor.v1",
        "metadata": {
            "line_id": evidence["line_id"],
            "T": int(raw.shape[0]),
            "V": int(raw.shape[1]),
            "feature_dim": int(representation.feature_tensor.shape[1]),
            "diagnostic_feature_names": DIAGNOSTIC_FEATURES,
            "category_feature_names": CATEGORIES,
            "positional_feature_names": POSITIONAL_FEATURES,
            "dictionary_sha256": evidence["model"]["dictionary_sha256"],
            "blank_class_index": int(evidence["model"]["blank_class_index"]),
            "source_stage5_artifact": str(evidence_path.resolve()),
            "source_x_note": "Normalized source X remains approximate, not a glyph boundary.",
            "model_config": model_config,
        },
        "raw_posterior_reference": evidence["raw_posterior_tensor"],
        "raw_posterior": raw.detach().cpu().clone(),
        "symbol_metadata": representation.symbol_metadata,
        "timestep_evidence": evidence["timesteps"],
        "derived_features": representation.diagnostic_features.detach().cpu(),
        "category_features": representation.category_features.detach().cpu(),
        "positional_features": representation.positional_features.detach().cpu(),
        "feature_tensor": representation.feature_tensor.detach().cpu(),
        "padding_mask": representation.padding_mask.detach().cpu(),
        "contextual_embeddings": model_outputs["contextual_embedding"][0].detach().cpu(),
        "delta_logits": model_outputs["delta_logits"][0].detach().cpu(),
        "refined_posterior": model_outputs["refined_posterior"][0].detach().cpu(),
    }, output_path)


def load_evidence_tensor(evidence_path: Path) -> tuple[dict[str, Any], torch.Tensor]:
    """Load the mandatory raw posterior sidecar and validate its provenance metadata."""
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    descriptor = evidence.get("raw_posterior_tensor")
    if not descriptor or descriptor.get("storage") != "npy_sidecar":
        raise ValueError("Evidence lacks the required raw CTC posterior sidecar; rerun paddle_ctc_probe.py.")
    tensor_path = evidence_path.parent / str(descriptor["file"])
    if not tensor_path.is_file():
        raise FileNotFoundError(f"Raw CTC sidecar is missing: {tensor_path}")
    posterior = torch.from_numpy(np.load(tensor_path, allow_pickle=False)).to(torch.float32)
    expected_shape = tuple(int(value) for value in descriptor["shape"])
    if tuple(posterior.shape) != expected_shape:
        raise ValueError(f"CTC sidecar shape {tuple(posterior.shape)} does not match {expected_shape}.")
    if posterior.ndim != 2 or posterior.shape[1] != int(evidence["model"]["vocab_size"]):
        raise ValueError("CTC posterior must have shape [T, vocabulary].")
    if posterior.shape[0] != len(evidence.get("timesteps", [])):
        raise ValueError("CTC posterior timestep count does not match evidence.")
    if descriptor["dictionary_sha256"] != evidence["model"]["dictionary_sha256"]:
        raise ValueError("CTC sidecar dictionary hash does not match evidence metadata.")
    if int(descriptor["blank_class_index"]) != int(evidence["model"]["blank_class_index"]):
        raise ValueError("CTC sidecar blank class index does not match evidence metadata.")
    if not torch.allclose(posterior.sum(-1), torch.ones(posterior.shape[0]), atol=1e-4):
        raise ValueError("Raw CTC sidecar rows are not normalized posterior distributions.")
    return evidence, posterior


def build_reconstruction_features(evidence: dict[str, Any], posterior: torch.Tensor) -> ReconstructionFeatures:
    """Build named non-probabilistic context features from immutable full P and JSON evidence."""
    timesteps = evidence["timesteps"]
    if len(timesteps) != posterior.shape[0]:
        raise ValueError("Evidence timestep count does not match posterior tensor.")
    character_list = list(evidence["model"].get("character_list", []))
    if len(character_list) != posterior.shape[1]:
        raise ValueError("Full ordered vocabulary is required for reconstruction; rerun paddle_ctc_probe.py.")
    metadata = vocabulary_metadata(character_list, int(evidence["model"]["blank_class_index"]))
    category_classes = category_index(metadata)
    category_features = torch.stack(
        [posterior[:, category_classes.get(category, [])].sum(-1) if category_classes.get(category) else torch.zeros(posterior.shape[0]) for category in CATEGORIES],
        dim=-1,
    )
    width = max(1, int(evidence["image"]["original_width"]))
    diagnostic_rows: list[list[float]] = []
    positional_rows: list[list[float]] = []
    padding_mask = []
    for timestep in timesteps:
        padding = bool(timestep.get("maps_to_padding", False))
        branch_reasons = set(timestep.get("branch_reasons", []))
        probe_reasons = set(timestep.get("probe_reasons", []))
        reasons = branch_reasons | probe_reasons
        diagnostic_rows.append([
            float(timestep["blank_probability"]), float(timestep["existence_probability"]),
            float(timestep["normalized_entropy"]), float(timestep["top1_probability"]),
            float(timestep["top1_top2_margin"]), float(timestep.get("best_nonblank_probability", 0.0)),
            float(timestep["blank_nonblank_gap"]), source_x_center(timestep, width, padding),
            float(timestep.get("valid_content_fraction", 1.0)), float(padding),
            float(bool(timestep.get("is_branch_candidate"))), float(bool(timestep.get("is_probe_candidate"))),
            float("weak_top1_probability" in reasons), float("small_top1_top2_margin" in reasons),
            float("blank_nonblank_competition" in reasons), float("unstable_symbol_existence" in reasons),
            float("competitive_identity_switch" in reasons), float("competitive_identity_reversal" in reasons),
            float("very_weak_top1_probability" in reasons), float("extremely_small_top1_top2_margin" in reasons),
            float("repeated_existence_indecision" in reasons), float("multiple_branch_signals" in reasons),
        ])
        timestep_index = int(timestep.get("timestep", len(positional_rows)))
        positional_rows.append([timestep_index / max(1, len(timesteps) - 1), source_x_center(timestep, width, padding)])
        padding_mask.append(padding)
    diagnostics = torch.tensor(diagnostic_rows, dtype=torch.float32)
    positional = torch.tensor(positional_rows, dtype=torch.float32)
    return ReconstructionFeatures(torch.cat((diagnostics, category_features, positional), dim=-1), diagnostics, category_features, positional, torch.tensor(padding_mask, dtype=torch.bool), metadata)


def build_timestep_features(evidence: dict[str, Any], posterior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    """Compatibility wrapper returning the complete deterministic context representation."""
    features = build_reconstruction_features(evidence, posterior)
    return features.feature_tensor, features.padding_mask, features.symbol_metadata
