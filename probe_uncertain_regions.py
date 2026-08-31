"""Run overlapping visual probes only where preserved Paddle CTC evidence is uncertain."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from paddle_ctc_probe import build_artifact, write_overlay, write_report
from stage5_compare.microcrop import (
    crop_hypotheses,
    descriptive_view_agreement,
    selected_probe_regions,
)
from stage5_compare.paddle_ctc_adapter import DEFAULT_MODEL_NAME, PaddleCtcAdapter


SUPPORTED_PREPROCESSING = {
    "raw",
    "grayscale",
    "autocontrast",
    "clahe",
    "background-normalized",
    "mild-sharpen",
    "upscale",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe high-uncertainty CTC regions with overlapping visual crops."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evidence-json", type=Path)
    source.add_argument("--evidence-dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--entropy-threshold", type=float, default=0.67)
    parser.add_argument(
        "--selection-mode",
        choices=("probe", "branch", "compound", "entropy"),
        default="probe",
        help="Use severe probe states, cheaper branch states, or legacy entropy-only routing.",
    )
    parser.add_argument("--probe-merge-gap-timesteps", type=int, default=1)
    parser.add_argument("--min-crop-width", type=int, default=24)
    parser.add_argument("--max-regions", type=int, default=None)
    parser.add_argument(
        "--preprocessing",
        default="raw,grayscale,autocontrast,mild-sharpen",
        help="Comma-separated: " + ", ".join(sorted(SUPPORTED_PREPROCESSING)),
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--probability-mass", type=float, default=0.95)
    parser.add_argument("--max-candidates", type=int, default=16)
    return parser.parse_args()


def evidence_paths(args: argparse.Namespace) -> list[Path]:
    if args.evidence_json:
        return [args.evidence_json.resolve()]
    return sorted(args.evidence_dir.rglob("ctc_evidence.json"))


def apply_preprocessing(image: Image.Image, method: str) -> tuple[Image.Image, float]:
    image = image.convert("RGB")
    if method == "raw":
        return image, 1.0
    if method == "grayscale":
        return ImageOps.grayscale(image).convert("RGB"), 1.0
    if method == "autocontrast":
        return ImageOps.autocontrast(image), 1.0
    if method == "mild-sharpen":
        return image.filter(ImageFilter.UnsharpMask(radius=1, percent=125, threshold=3)), 1.0
    if method == "upscale":
        return image.resize((round(image.width * 1.5), round(image.height * 1.5)), Image.Resampling.LANCZOS), 1.5
    grayscale = np.asarray(ImageOps.grayscale(image))
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(f"{method} preprocessing requires OpenCV.") from error
    if method == "clahe":
        processed = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grayscale)
    elif method == "background-normalized":
        background = cv2.GaussianBlur(grayscale, (0, 0), sigmaX=15)
        processed = cv2.divide(grayscale, background, scale=255)
    else:
        raise ValueError(f"Unsupported preprocessing method: {method}")
    return Image.fromarray(processed).convert("RGB"), 1.0


def dominant_center_symbol(artifact: dict[str, Any]) -> str:
    timesteps = artifact["timesteps"]
    center = timesteps[len(timesteps) // 2]
    return str(center["candidates"][0]["symbol"])


def process_evidence(
    evidence_path: Path,
    output_dir: Path,
    adapter: PaddleCtcAdapter,
    args: argparse.Namespace,
    preprocessing: list[str],
) -> dict[str, Any]:
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    source_image = Path(evidence["source_image"])
    image = Image.open(source_image)
    regions, routing_method = selected_probe_regions(
        evidence["timesteps"],
        selection_mode=args.selection_mode,
        entropy_threshold=args.entropy_threshold,
        max_gap_timesteps=args.probe_merge_gap_timesteps,
    )
    if args.max_regions is not None:
        regions = regions[: args.max_regions]
    line_dir = output_dir / str(evidence["line_id"])
    line_dir.mkdir(parents=True, exist_ok=True)
    result_regions: list[dict[str, Any]] = []
    probe_args = SimpleNamespace(
        top_k=args.top_k,
        probability_mass=args.probability_mass,
        max_candidates=args.max_candidates,
        store_full_posterior=False,
        allow_reference_mismatch=False,
    )
    for region in regions:
        region_dir = line_dir / f"region_{region['region_index']:03d}"
        region_dir.mkdir(parents=True, exist_ok=True)
        observations: list[dict[str, Any]] = []
        for crop in crop_hypotheses(region, image.width, args.min_crop_width):
            cropped = image.crop((crop["x_start"], 0, crop["x_end"], image.height))
            for method in preprocessing:
                processed, scale = apply_preprocessing(cropped, method)
                view_id = f"{crop['hypothesis']}__{method}"
                view_dir = region_dir / view_id
                view_dir.mkdir(parents=True, exist_ok=True)
                crop_path = view_dir / "crop.png"
                processed.save(crop_path)
                artifact = build_artifact(
                    f"{evidence['line_id']}__r{region['region_index']:03d}__{view_id}",
                    crop_path,
                    {
                        "source_line": str(source_image),
                        "source_evidence": str(evidence_path.resolve()),
                        "uncertain_region": region,
                        "crop_coordinates_in_source_line": {
                            "x_start": crop["x_start"], "x_end": crop["x_end"], "y_start": 0, "y_end": image.height
                        },
                        "crop_hypothesis": crop["hypothesis"],
                        "preprocessing_method": method,
                        "scale_factor": scale,
                    },
                    adapter,
                    probe_args,
                    raw_posterior_path=view_dir / "raw_ctc_posterior.npy",
                )
                artifact_path = view_dir / "ctc_evidence.json"
                artifact_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
                write_overlay(crop_path, artifact["timesteps"], view_dir / "uncertainty_overlay.png")
                write_report(artifact, view_dir)
                observations.append(
                    {
                        "view_id": view_id,
                        "crop_path": str(crop_path.relative_to(output_dir)),
                        "ctc_evidence_path": str(artifact_path.relative_to(output_dir)),
                        "crop_coordinates_in_source_line": {"x_start": crop["x_start"], "x_end": crop["x_end"], "y_start": 0, "y_end": image.height},
                        "crop_hypothesis": crop["hypothesis"],
                        "preprocessing_method": method,
                        "scale_factor": scale,
                        "paddle_top1_text": artifact["decoded_reference"]["paddle_top1_text"],
                        "center_timestep_dominant_symbol": dominant_center_symbol(artifact),
                    }
                )
        region_result = {
            **region,
            "observations": observations,
            "multi_view_diagnostic": descriptive_view_agreement(
                [item["center_timestep_dominant_symbol"] for item in observations]
            ),
        }
        (region_dir / "region_summary.json").write_text(json.dumps(region_result, indent=2, ensure_ascii=False), encoding="utf-8")
        result_regions.append(region_result)
    return {
        "schema_version": "stage5.uncertainty_microcrop_probe.v1",
        "line_id": evidence["line_id"],
        "source_ctc_evidence": str(evidence_path.resolve()),
        "source_image": str(source_image),
        "selection_mode": args.selection_mode,
        "routing_method": routing_method,
        "probe_merge_gap_timesteps": args.probe_merge_gap_timesteps,
        "entropy_threshold": args.entropy_threshold,
        "preprocessing_methods": preprocessing,
        "regions": result_regions,
    }


def main() -> None:
    args = parse_args()
    preprocessing = [item.strip() for item in args.preprocessing.split(",") if item.strip()]
    unknown = set(preprocessing) - SUPPORTED_PREPROCESSING
    if unknown:
        raise ValueError(f"Unknown preprocessing methods: {', '.join(sorted(unknown))}")
    paths = evidence_paths(args)
    if not paths:
        raise FileNotFoundError("No ctc_evidence.json artifacts were found.")
    adapter = PaddleCtcAdapter(args.model_name)
    summaries = [process_evidence(path, args.output_dir, adapter, args, preprocessing) for path in paths]
    run = {
        "schema_version": "stage5.uncertainty_microcrop_run.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_count": len(summaries),
        "line_summaries": summaries,
        "non_fusion_policy": "Each crop is a correlated observation. No crop probability multiplication or automatic transcription selection is performed.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "microcrop_probe_summary.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved uncertainty-driven micro-crop evidence for {len(summaries)} line(s): {args.output_dir}")


if __name__ == "__main__":
    main()