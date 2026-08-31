"""Line-level immutable-evidence reconstruction assembly before supervised calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .akshara_lattice import build_akshara_lattice, build_span_lattice
from .candidate_evidence import EvidenceScore
from .contextual_candidate_scorer import ContextualCandidateScorer
from .contextual_refiner import ContextualPosteriorRefiner
from .ctc_prefix_beam import ctc_prefix_beam_search
from .reconstruction_tensor import DIAGNOSTIC_FEATURES, build_reconstruction_features, refinement_diagnostics, save_reconstruction_feature_tensor, load_evidence_tensor
from .vidyut_evidence import VidyutEvidenceProvider


@dataclass(frozen=True)
class ReconstructionConfig:
    d_symbol: int = 96
    d_model: int = 128
    transformer_layers: int = 3
    attention_heads: int = 4
    residual_scale: float = 0.10
    beam_width: int = 16
    nbest: int = 8
    device: str = "cpu"
    checkpoint_path: Path | None = None


def validate_checkpoint_compatibility(checkpoint: dict[str, Any], *, raw: torch.Tensor, feature_dim: int, evidence: dict[str, Any], config: ReconstructionConfig) -> None:
    """Reject checkpoints that are not exactly compatible with this evidence/model contract."""
    expected = {
        "vocab_size": int(raw.shape[1]),
        "feature_dim": feature_dim,
        "d_symbol": config.d_symbol,
        "d_model": config.d_model,
        "transformer_layers": config.transformer_layers,
        "attention_heads": config.attention_heads,
        "dictionary_sha256": evidence["model"]["dictionary_sha256"],
        "blank_class_index": int(evidence["model"]["blank_class_index"]),
    }
    actual = checkpoint.get("contract")
    if not isinstance(actual, dict):
        raise ValueError("Checkpoint lacks Stage 6A contract metadata; retrain with the current 39-feature architecture.")
    mismatches = [f"{key}: checkpoint={actual.get(key)!r}, expected={value!r}" for key, value in expected.items() if actual.get(key) != value]
    if mismatches:
        raise ValueError("Checkpoint is incompatible with the current Stage 6A contract: " + "; ".join(mismatches))


def reconstruct_evidence_line(evidence_path: Path, config: ReconstructionConfig | None = None, grammar: VidyutEvidenceProvider | None = None, feature_output_path: Path | None = None) -> dict[str, Any]:
    """Produce alternatives from raw and near-identity refined posterior evidence."""
    active = config or ReconstructionConfig()
    evidence, raw = load_evidence_tensor(evidence_path)
    representation = build_reconstruction_features(evidence, raw)
    features, padding_mask, metadata = representation.feature_tensor, representation.padding_mask, representation.symbol_metadata
    device = torch.device(active.device)
    raw_batch = raw.unsqueeze(0).to(device)
    feature_batch = features.unsqueeze(0).to(device)
    mask_batch = padding_mask.unsqueeze(0).to(device)
    refiner = ContextualPosteriorRefiner(raw.shape[1], features.shape[1], active.d_model, active.transformer_layers, active.attention_heads, active.d_symbol, active.residual_scale).to(device)
    refinement_state = "untrained_zero_initialized"
    if active.checkpoint_path is not None:
        checkpoint = torch.load(active.checkpoint_path, map_location=device, weights_only=True)
        validate_checkpoint_compatibility(checkpoint, raw=raw, feature_dim=features.shape[1], evidence=evidence, config=active)
        refiner.load_state_dict(checkpoint["state_dict"])
        refinement_state = "trained_self_supervised_checkpoint"
    refiner.eval()
    with torch.no_grad():
        outputs = refiner(raw_batch, feature_batch, mask_batch)
    refined = outputs["refined_posterior"][0].cpu()
    diagnostics = refinement_diagnostics(raw, refined, padding_mask, representation.diagnostic_features[:, DIAGNOSTIC_FEATURES.index("is_branch_candidate")] > 0.5, int(evidence["model"]["blank_class_index"]))
    if feature_output_path is not None:
        save_reconstruction_feature_tensor(feature_output_path, evidence, evidence_path, representation, raw, outputs, {"d_symbol": active.d_symbol, "d_model": active.d_model, "transformer_layers": active.transformer_layers, "attention_heads": active.attention_heads, "residual_scale": active.residual_scale, "refinement_state": refinement_state, "parameter_count": refiner.parameter_count(), "device": str(device)})
    character_list = evidence["model"]["character_list"]
    raw_beams = ctc_prefix_beam_search(raw, character_list, blank_index=int(evidence["model"]["blank_class_index"]), beam_width=active.beam_width, nbest=active.nbest)
    refined_beams = ctc_prefix_beam_search(refined, character_list, blank_index=int(evidence["model"]["blank_class_index"]), beam_width=active.beam_width, nbest=active.nbest)
    for beam in raw_beams:
        beam["source_posterior"] = "raw_visual_model"
    for beam in refined_beams:
        beam["source_posterior"] = f"torch_contextual_refinement_{refinement_state}"
    raw_aksharas = build_akshara_lattice(raw_beams, evidence["timesteps"], posterior_kind="raw")
    refined_aksharas = build_akshara_lattice(refined_beams, evidence["timesteps"], posterior_kind="refined")
    spans = build_span_lattice([*raw_aksharas, *refined_aksharas])
    grammar_provider = grammar or VidyutEvidenceProvider()
    for span in spans:
        span["morphology_derivation_evidence"] = grammar_provider.assess(span["text"])
    scorer = ContextualCandidateScorer(4).to(device)
    scorer.eval()
    candidate_features = torch.tensor([[[float(span["visual_log_score"] or 0.0), float(len(span["text"])), float(span["boundary_interpretation"] == "no_space_interpretation"), float(span["morphology_derivation_evidence"]["engine_available"])] for span in spans]], device=device)
    with torch.no_grad():
        scores = scorer(candidate_features)[0].cpu().tolist() if spans else []
    for span, score in zip(spans, scores):
        span["contextual_candidate_score"] = score
        span["contextual_candidate_score_note"] = "Untrained zero-initialized score; retained for later calibration, not a ranking claim."
        span["evidence_score"] = EvidenceScore(
            raw_visual_score=span["visual_log_score"] if span["source_sequence_id"].startswith("raw-") else None,
            refined_visual_score=span["visual_log_score"] if span["source_sequence_id"].startswith("refined-") else None,
            akshara_structure_score=float(all(candidate["is_well_formed"] for candidate in [*raw_aksharas, *refined_aksharas] if candidate["candidate_id"] in span["akshara_candidate_ids"])),
            candidate_model_score=score,
        ).components()
    return {
        "schema_version": "stage5.evidence_preserving_reconstruction.v1",
        "source_evidence": str(evidence_path.resolve()),
        "raw_posterior_tensor": evidence["raw_posterior_tensor"],
        "reconstruction_feature_tensor": str(feature_output_path.resolve()) if feature_output_path is not None else None,
        "paddle_decoder_reference": evidence["decoded_reference"],
        "model": {"refiner": {"architecture": "probability-weighted embedding + residual Transformer posterior delta", "refinement_state": refinement_state, "d_symbol": active.d_symbol, "d_model": active.d_model, "transformer_layers": active.transformer_layers, "attention_heads": active.attention_heads, "residual_scale": active.residual_scale, "parameter_count": refiner.parameter_count(), "device": str(device), "input_shape": list(raw_batch.shape), "feature_shape": list(feature_batch.shape), "embedding_shape": list(outputs["symbol_embedding"].shape), "contextual_embedding_shape": list(outputs["contextual_embedding"].shape), "delta_logits_shape": list(outputs["delta_logits"].shape), "raw_refined_max_abs_drift": float((refined - raw).abs().max()), "raw_refined_mean_abs_drift": float((refined - raw).abs().mean()), **diagnostics}},
        "feature_contract": {"feature_dim": int(features.shape[1]), "diagnostic_feature_names": list(representation.feature_names[:len(representation.diagnostic_features[0])]), "category_feature_names": list(representation.feature_names[len(representation.diagnostic_features[0]):len(representation.diagnostic_features[0]) + len(representation.category_features[0])]), "positional_feature_names": list(representation.feature_names[-len(representation.positional_features[0]):])},
        "symbol_metadata": metadata,
        "raw_ctc_nbest": raw_beams,
        "refined_ctc_nbest": refined_beams,
        "akshara_lattice": {"raw": raw_aksharas, "refined": refined_aksharas},
        "span_lattice": spans,
        "diplomatic_reconstruction": {"candidate_text": raw_beams[0]["text"] if raw_beams else "", "source": "raw_visual_model_ctc_beam_rank_1", "is_final_transcription": False},
        "normalized_interpreted_reconstruction": {"candidate_text": None, "source": "not_generated_without_available_grammar_and_context_calibration", "separate_from_diplomatic": True},
        "scientific_limitations": ["Raw and refined posterior values are model beliefs, not correctness probabilities.", "CTC timestep and source-X alignments are approximate.", "The untrained refiner is intentionally initialized near identity.", "Vidyut evidence is reranking-only and unavailable evidence never deletes a visual candidate."],
    }