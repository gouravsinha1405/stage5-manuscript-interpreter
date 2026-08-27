from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_compare.paths import prepare_local_stage4_copy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run external Adaptive HTR against a local copy of Stage 4 crops."
    )
    parser.add_argument("--stage4-run", required=True, type=Path)
    parser.add_argument("--adaptive-root", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--provider", default="trocr_iast_baseline")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--n-best", type=int, default=3)
    parser.add_argument("--max-output-length", type=int, default=192)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = PROJECT_ROOT / "comparison_runs" / args.run_name
    adaptive_root = args.adaptive_root.resolve()
    if not (adaptive_root / "layers" / "layer5_htr.py").is_file():
        raise FileNotFoundError(f"Adaptive repository was not found: {adaptive_root}")

    prepare_local_stage4_copy(args.stage4_run, run_dir)
    sys.path.insert(0, str(adaptive_root))
    from core.artifact_store import ArtifactStore
    from layers.layer5_htr import run_layer5_htr

    store = ArtifactStore(str(run_dir / "adaptive"), "run")
    output = run_layer5_htr(
        store,
        provider_name=args.provider,
        device=args.device,
        num_beams=args.num_beams,
        n_best=args.n_best,
        max_output_length=args.max_output_length,
    )
    summary_path = run_dir / "adaptive" / "adaptive_run_summary.json"
    summary_path.write_text(
        json.dumps({"metrics": output.metrics, "lines": [asdict(line) for line in output.lines]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Adaptive HTR completed: {summary_path}")


if __name__ == "__main__":
    main()
