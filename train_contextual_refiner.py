"""Small inspectable self-supervised training experiment for CTC posterior refinement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_reconstruction.contextual_refiner import ContextualPosteriorRefiner
from stage5_reconstruction.reconstruction_tensor import DIAGNOSTIC_FEATURES, build_timestep_features, load_evidence_tensor
from stage5_reconstruction.self_supervised_losses import corrupt_posterior_input, high_confidence_anchor_loss, posterior_kl_loss, visual_tether_loss


CURRENT_STAGE6A_CONTRACT = {
    "feature_dim": 39,
    "d_symbol": 96,
    "d_model": 128,
    "transformer_layers": 3,
    "attention_heads": 4,
}


def train_step(model: ContextualPosteriorRefiner, optimizer: torch.optim.Optimizer, raw: torch.Tensor, features: torch.Tensor, padding_mask: torch.Tensor) -> dict[str, float]:
    corrupted, masked = corrupt_posterior_input(raw, padding_mask)
    masked_features = features.clone()
    masked_features[masked] = 0.0
    output = model(raw, masked_features, padding_mask, embedding_posterior=corrupted)
    refined = output["refined_posterior"]
    branch_indicator = features[:, :, DIAGNOSTIC_FEATURES.index("is_branch_candidate")] > 0.5
    top1_probability = features[:, :, 3]
    losses = {
        "masked_loss": posterior_kl_loss(output["masked_reconstruction_posterior"], raw, masked),
        "denoise_loss": posterior_kl_loss(refined, raw, ~padding_mask),
        "multiview_loss": refined.sum() * 0.0,
        "tether_loss": visual_tether_loss(refined, raw, branch_indicator, padding_mask),
        "anchor_loss": high_confidence_anchor_loss(refined, raw, top1_probability, branch_indicator, padding_mask),
    }
    total = losses["masked_loss"] + losses["denoise_loss"] + 0.5 * losses["tether_loss"] + 0.25 * losses["anchor_loss"] + losses["multiview_loss"]
    optimizer.zero_grad(); total.backward()
    gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    return {"total_loss": float(total.detach()), **{name: float(value.detach()) for name, value in losses.items()}, "gradient_norm": gradient_norm}


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-supervise a residual CTC refiner without transcription ground truth.")
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--d-symbol", type=int, default=96)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--residual-scale", type=float, default=0.10)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    paths = sorted(args.evidence_dir.rglob("ctc_evidence.json"))
    if not paths:
        raise FileNotFoundError("No evidence artifacts found.")
    device = torch.device(args.device)
    loaded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    vocab_size: int | None = None
    feature_dim: int | None = None
    first_evidence: dict[str, Any] | None = None
    for path in paths:
        evidence, posterior = load_evidence_tensor(path)
        features, padding_mask, _ = build_timestep_features(evidence, posterior)
        if vocab_size is None:
            vocab_size, feature_dim = posterior.shape[1], features.shape[1]
            first_evidence = evidence
        if posterior.shape[1] != vocab_size or features.shape[1] != feature_dim:
            raise ValueError("All training evidence must share Paddle vocabulary and feature dimensions.")
        if first_evidence is None:
            raise RuntimeError("Training evidence baseline was not initialized.")
        if evidence["model"]["dictionary_sha256"] != first_evidence["model"]["dictionary_sha256"] or int(evidence["model"]["blank_class_index"]) != int(first_evidence["model"]["blank_class_index"]):
            raise ValueError("All training evidence must share Paddle dictionary hash and blank class index.")
        loaded.append((posterior.unsqueeze(0).to(device), features.unsqueeze(0).to(device), padding_mask.unsqueeze(0).to(device)))
    requested_contract = {
        "feature_dim": feature_dim,
        "d_symbol": args.d_symbol,
        "d_model": args.d_model,
        "transformer_layers": args.layers,
        "attention_heads": args.heads,
    }
    if requested_contract != CURRENT_STAGE6A_CONTRACT:
        raise ValueError(f"This CLI trains only the current Stage 6A contract: {CURRENT_STAGE6A_CONTRACT}; got {requested_contract}.")
    model = ContextualPosteriorRefiner(vocab_size, feature_dim, args.d_model, args.layers, args.heads, args.d_symbol, args.residual_scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history: list[dict[str, Any]] = []
    model.train()
    for epoch in range(args.epochs):
        values = [train_step(model, optimizer, raw, features, mask) for raw, features, mask in loaded]
        history.append({"epoch": epoch + 1, **{key: sum(item[key] for item in values) / len(values) for key in values[0]}})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    contract = {
        "vocab_size": vocab_size,
        "feature_dim": feature_dim,
        "d_symbol": args.d_symbol,
        "d_model": args.d_model,
        "transformer_layers": args.layers,
        "attention_heads": args.heads,
        "dictionary_sha256": first_evidence["model"]["dictionary_sha256"],
        "blank_class_index": int(first_evidence["model"]["blank_class_index"]),
    }
    torch.save({"state_dict": model.state_dict(), "contract": contract, "config": checkpoint_config}, args.output_dir / "contextual_refiner.pt")
    (args.output_dir / "training_summary.json").write_text(json.dumps({"device": str(device), "parameter_count": model.parameter_count(), "contract": contract, "losses": history, "multiview_note": "No coordinate-aligned paired views supplied in this experiment; multiview_loss is recorded as zero, not fused.", "visual_tether_note": "Raw Paddle posterior remains immutable; tether penalizes avoidable deviation."}, indent=2), encoding="utf-8")
    print(f"Saved self-supervised refiner experiment: {args.output_dir}")


if __name__ == "__main__":
    main()