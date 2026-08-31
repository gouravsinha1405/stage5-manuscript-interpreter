"""Run evidence-preserving reconstruction for one raw CTC evidence artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_reconstruction.reconstruction_pipeline import ReconstructionConfig, reconstruct_evidence_line
from stage5_reconstruction.reconstruction_report import write_reconstruction_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a provenance-preserving raw/refined CTC reconstruction lattice.")
    parser.add_argument("--evidence-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--d-symbol", type=int, default=96)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--nbest", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--residual-scale", type=float, default=0.10)
    parser.add_argument("--checkpoint", type=Path, help="Optional self-supervised refiner checkpoint.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = reconstruct_evidence_line(args.evidence_json, ReconstructionConfig(d_symbol=args.d_symbol, d_model=args.d_model, transformer_layers=args.layers, attention_heads=args.heads, residual_scale=args.residual_scale, beam_width=args.beam_width, nbest=args.nbest, device=args.device, checkpoint_path=args.checkpoint), feature_output_path=args.output_dir / "reconstruction_features.pt")
    (args.output_dir / "reconstruction.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_reconstruction_report(result, args.output_dir / "report.html")
    print(f"Saved reconstruction lattice: {args.output_dir}")


if __name__ == "__main__":
    main()
