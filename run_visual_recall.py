"""Run Stage 6B visual candidate recall on one immutable Stage-5 line evidence artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_compare.paddle_ctc_adapter import DEFAULT_MODEL_NAME, PaddleCtcAdapter
from stage5_reconstruction.ctc_prefix_beam import ctc_prefix_beam_search
from stage5_reconstruction.reconstruction_tensor import load_evidence_tensor
from stage6b_visual_recall.span_lattice import build_source_x_akshara_dag, build_visual_span_candidates
from stage6b_visual_recall.visual_recall import AdaptiveRetentionPolicy, adaptive_recall_summary, ambiguous_regions, candidate_observation, candidate_union, classify_local_regions, local_ctc_candidates, local_searches, overlapping_windows, recall_diagnostics, role_from_evidence, save_view_artifact, source_line_to_page_x, target_path_diagnostics, tight_line_bbox, view_recognition_comparison, write_visual_recall_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preserve high-resolution correlated visual alternatives before semantic reconstruction.")
    parser.add_argument("--evidence-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--window-width", type=int, default=1024)
    parser.add_argument("--overlap-fraction", type=float, default=0.50)
    parser.add_argument("--safety-padding", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--probability-mass", type=float, default=0.95)
    parser.add_argument("--max-candidates", type=int, default=16)
    parser.add_argument("--anchored-rescue-mode", choices=("disabled", "selective", "exhaustive"), default="selective")
    parser.add_argument("--compare-exhaustive-oracle", action="store_true")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evidence_path = args.evidence_json.resolve()
    original, raw = load_evidence_tensor(evidence_path)
    source_image = Path(original["source_image"])
    image = Image.open(source_image).convert("RGB")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter = PaddleCtcAdapter(args.model_name)
    probe_args = argparse.Namespace(top_k=args.top_k, probability_mass=args.probability_mass, max_candidates=args.max_candidates, store_full_posterior=False, allow_reference_mismatch=False)
    full_crop = {"x_start": 0, "x_end": image.width, "y_start": 0, "y_end": image.height, "used_full_line": True}
    common_metadata = {"original_stage5_evidence": str(evidence_path), "source_line_metadata": original.get("source_line_metadata", {})}
    full_started = perf_counter()
    full = save_view_artifact("full_line", image, args.output_dir / "full_line", source_image, full_crop, {**common_metadata, "view_type": "full_line"}, adapter, probe_args)
    full["recognition_runtime_milliseconds"] = round((perf_counter() - full_started) * 1000, 3)
    tight = tight_line_bbox(image, safety_padding=args.safety_padding)
    tight_image = image.crop((int(tight["x_start"]), 0, int(tight["x_end"]), image.height))
    tight_started = perf_counter()
    tight_view = save_view_artifact("tight_line", tight_image, args.output_dir / "tight_line", source_image, tight, {**common_metadata, "view_type": "tight_line", "tight_crop": tight}, adapter, probe_args)
    tight_view["recognition_runtime_milliseconds"] = round((perf_counter() - tight_started) * 1000, 3)
    windows = []
    for window in overlapping_windows(int(tight["x_end"]) - int(tight["x_start"]), window_width=args.window_width, overlap_fraction=args.overlap_fraction):
        crop = {"x_start": int(tight["x_start"]) + int(window["x_start"]), "x_end": int(tight["x_start"]) + int(window["x_end"]), "y_start": 0, "y_end": image.height}
        window_started = perf_counter()
        view = save_view_artifact(f"window_{int(window['window_index']):02d}", image.crop((crop["x_start"], 0, crop["x_end"], image.height)), args.output_dir / "windows" / f"window_{int(window['window_index']):02d}", source_image, crop, {**common_metadata, "view_type": "window", "window_geometry": window, "tight_crop": tight}, adapter, probe_args)
        view["recognition_runtime_milliseconds"] = round((perf_counter() - window_started) * 1000, 3)
        windows.append(view)
    regions = ambiguous_regions(full["ctc_evidence"]["timesteps"])
    full_beams = ctc_prefix_beam_search(raw, original["model"]["character_list"], blank_index=int(original["model"]["blank_class_index"]), beam_width=16, nbest=8)
    whole_line_beam_texts = [item["text"] for item in full_beams]
    retention_policy = AdaptiveRetentionPolicy()
    local_regions = []
    detailed_local_regions = []
    for region in regions:
        views = [full, tight_view, *windows]
        preliminary = [candidate for view in views for candidate in local_ctc_candidates(view, region, policy=retention_policy, anchored_rescue_mode="disabled")]
        multiview_symbol_support = {symbol: len({candidate["view_id"] for candidate in preliminary if symbol in candidate["unicode_sequence"]}) for symbol in {character for candidate in preliminary for character in candidate["unicode_sequence"]}}
        candidates = [candidate for view in views for candidate in local_ctc_candidates(view, region, policy=retention_policy, anchored_rescue_mode=args.anchored_rescue_mode, multiview_symbol_support=multiview_symbol_support)]
        diagnostic = recall_diagnostics(region, full, windows, candidates, whole_line_beam_texts)
        detailed_local_regions.append({"region": region, "candidate_union": candidate_union(candidates), "candidate_observations": candidates})
        local_regions.append({"region": region, "local_searches": local_searches(candidates), "candidate_union": candidate_union(candidates), "candidate_observations": [candidate_observation(candidate) for candidate in candidates], "recall_diagnostic": diagnostic})
    layout, streams = role_from_evidence(evidence_path)
    local_roles, local_streams = classify_local_regions(local_regions, line_width=image.width)
    dag = build_source_x_akshara_dag(detailed_local_regions, local_roles, line_width=image.width)
    spans = build_visual_span_candidates(dag)
    oracle_comparison = None
    if args.compare_exhaustive_oracle and args.anchored_rescue_mode == "selective":
        oracle_started = perf_counter()
        oracle_candidates = []
        for region in regions:
            candidates = [*local_ctc_candidates(full, region, policy=retention_policy, anchored_rescue_mode="exhaustive"), *local_ctc_candidates(tight_view, region, policy=retention_policy, anchored_rescue_mode="exhaustive")]
            for window in windows:
                candidates.extend(local_ctc_candidates(window, region, policy=retention_policy, anchored_rescue_mode="exhaustive"))
            oracle_candidates.extend(candidates)
        selective_sequences = {candidate["unicode_sequence"] for region in detailed_local_regions for candidate in region["candidate_observations"]}
        ordinary_sequences = {candidate["unicode_sequence"] for region in detailed_local_regions for candidate in region["candidate_observations"] if candidate["origin"] != "anchored_local_ctc_alternative"}
        oracle_sequences = {candidate["unicode_sequence"] for candidate in oracle_candidates}
        oracle_comparison = {"mode": "exhaustive_oracle_comparison", "oracle_runtime_milliseconds": round((perf_counter() - oracle_started) * 1000, 3), "selective_sequence_count": len(selective_sequences), "exhaustive_sequence_count": len(oracle_sequences), "selective_rescued_sequence_count": len(selective_sequences - ordinary_sequences), "candidates_missed_relative_to_exhaustive": sorted(oracle_sequences - selective_sequences), "missed_relative_to_exhaustive_count": len(oracle_sequences - selective_sequences)}
    source_metadata = original.get("source_line_metadata", {})
    view_summaries = []
    for view in [full, tight_view, *windows]:
        crop = view["crop_coordinates_in_source_line"]
        view_summaries.append({key: value for key, value in view.items() if key not in {"ctc_evidence", "artifact_path"}} | {"ctc_evidence_path": str(view["artifact_path"].relative_to(args.output_dir)), "page_x_start_estimate": source_line_to_page_x(float(crop["x_start"]), source_metadata), "page_x_end_estimate": source_line_to_page_x(float(crop["x_end"]), source_metadata), "page_mapping_is_exact": False})
    result = {"schema_version": "stage6b.visual_candidate_recall.v5", "source_stage5_evidence": str(evidence_path), "raw_posterior_reference": original["raw_posterior_tensor"], "anchored_rescue_mode": args.anchored_rescue_mode, "layout_region": layout, "layout_streams": streams, "local_region_roles": local_roles, "local_context_streams": local_streams, "tight_crop": {**tight, "source_line_to_page_x_start": source_line_to_page_x(float(tight["x_start"]), source_metadata), "source_line_to_page_x_end": source_line_to_page_x(float(tight["x_end"]), source_metadata), "page_mapping": "page_x = source_line_x - htr_padding_x + source_page_x", "page_mapping_is_exact": False}, "full_vs_tight_recognition": view_recognition_comparison(full, tight_view, detailed_local_regions), "views": view_summaries, "window_count": len(windows), "overlap_fraction": args.overlap_fraction, "whole_line_top8": full_beams, "adaptive_recall_summary": adaptive_recall_summary(detailed_local_regions, retention_policy, whole_line_beam_texts), "exhaustive_oracle_comparison": oracle_comparison, "requested_visual_target_diagnostics": target_path_diagnostics(detailed_local_regions, ("ॐ", "श्री")), "source_x_akshara_dag": dag, "visual_span_lattice": spans, "ambiguous_regions": local_regions, "candidate_provenance_policy": "Candidate observations and union entries reference detailed local search/retention evidence by local_search_id. Full local-search records are stored once per source-X region in local_searches.", "non_fusion_policy": "Full-line, tight-line, and overlapping window posteriors are correlated observations. They are retained separately and are never multiplied or fused by timestep index.", "semantic_context_policy": "Only LINGUISTIC_MAIN_TEXT_STREAM is eligible for later semantic context; AUXILIARY_MANUSCRIPT_STREAM remains preserved visual manuscript evidence."}
    (args.output_dir / "visual_recall.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_visual_recall_report(result, args.output_dir / "report.html")
    print(f"Saved Stage 6B visual candidate recall with {len(windows)} windows and {len(local_regions)} ambiguous regions: {args.output_dir}")


if __name__ == "__main__":
    main()