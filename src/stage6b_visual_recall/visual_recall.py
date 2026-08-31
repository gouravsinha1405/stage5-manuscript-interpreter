"""Correlated multi-view visual recall without posterior fusion or linguistic substitution."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import cv2
from PIL import Image

from paddle_ctc_probe import build_artifact, write_overlay, write_report
from stage5_reconstruction.ctc_prefix_beam import ctc_prefix_beam_search
from stage5_reconstruction.devanagari_akshara import compose_aksharas
from stage5_reconstruction.reconstruction_tensor import load_evidence_tensor
from stage5_reconstruction.symbol_metadata import CATEGORIES, category_index, vocabulary_metadata

from .layout_roles import LayoutRegion, classify_layout_roles, classify_local_region_roles, layout_streams, local_context_streams


STRUCTURAL_CATEGORIES = frozenset({"consonant", "dependent_vowel", "virama", "anusvara", "candrabindu", "visarga", "vedic_mark", "whitespace", "punctuation"})


@dataclass(frozen=True)
class AdaptiveRetentionPolicy:
    stable_target_mass: float = 0.92
    ambiguous_target_mass: float = 0.985
    stable_probability_floor: float = 0.02
    ambiguous_probability_floor: float = 0.002
    stable_conditional_nonblank_floor: float = 0.08
    ambiguous_conditional_nonblank_floor: float = 0.015
    stable_max_classes: int = 12
    ambiguous_max_classes: int = 32
    max_forced_structural_classes: int = 12
    stable_beam_width: int = 8
    ambiguous_beam_width: int = 32
    anchored_beam_width: int = 16
    max_anchored_classes: int = 64
    selective_rescue_max_classes: int = 12
    selective_rescue_min_probability: float = 0.01


def rescue_priority_components(class_index: int, local: Any, retention: list[dict[str, Any]], character_list: list[str], blank_index: int, generated_symbols: set[str], multiview_support_count: int) -> dict[str, Any]:
    """Score additional CTC search work only from local visual evidence and structure."""
    metadata = vocabulary_metadata(character_list, blank_index)
    symbol = character_list[class_index]
    visual_support = max(float(local[timestep, class_index]) for timestep in range(local.shape[0]))
    ambiguity_relevance = sum(record["is_ambiguity_expanded"] for record in retention) / max(1, len(retention))
    structural_importance = 1.0 if metadata[class_index]["category"] in STRUCTURAL_CATEGORIES else 0.0
    disappearance_penalty = 1.0 if symbol not in generated_symbols else 0.0
    multiview_support = float(multiview_support_count)
    return {"class_index": class_index, "symbol": symbol, "category": metadata[class_index]["category"], "visual_support": visual_support, "multiview_support": multiview_support, "structural_importance": structural_importance, "ambiguity_relevance": ambiguity_relevance, "disappearance_penalty": disappearance_penalty, "rescue_priority": visual_support + multiview_support + structural_importance + ambiguity_relevance + disappearance_penalty}


def _ambiguous(record: dict[str, Any]) -> bool:
    return bool(record.get("is_branch_candidate") or record.get("is_probe_candidate") or float(record.get("normalized_entropy", 0.0)) >= 0.67 or float(record.get("top1_top2_margin", 1.0)) <= 0.10 or float(record.get("blank_nonblank_gap", 1.0)) <= 0.10)


def adaptive_symbol_retention(posterior: np.ndarray, timestep_records: list[dict[str, Any]], character_list: list[str], blank_index: int, policy: AdaptiveRetentionPolicy | None = None) -> list[dict[str, Any]]:
    """Retain sparse but ambiguity-aware CTC classes; raw P is read only and never renormalized."""
    active = policy or AdaptiveRetentionPolicy()
    if posterior.shape != (len(timestep_records), len(character_list)):
        raise ValueError("Posterior, timesteps, and character list must share [T, V].")
    metadata = vocabulary_metadata(character_list, blank_index)
    retained: list[dict[str, Any]] = []
    for timestep, (row, record) in enumerate(zip(posterior, timestep_records)):
        is_ambiguous = _ambiguous(record)
        target_mass = active.ambiguous_target_mass if is_ambiguous else active.stable_target_mass
        probability_floor = active.ambiguous_probability_floor if is_ambiguous else active.stable_probability_floor
        conditional_floor = active.ambiguous_conditional_nonblank_floor if is_ambiguous else active.stable_conditional_nonblank_floor
        max_classes = active.ambiguous_max_classes if is_ambiguous else active.stable_max_classes
        if max_classes < 1:
            raise ValueError("Adaptive retention safety caps must reserve at least the explicit CTC blank.")
        order = np.argsort(-row, kind="stable")
        selected: dict[int, set[str]] = {blank_index: {"explicit_ctc_blank"}}
        mass = 0.0
        for index in order:
            mass += float(row[index])
            selected.setdefault(int(index), set()).add("cumulative_posterior_mass")
            if mass >= target_mass:
                break
        for index in order:
            if float(row[index]) >= probability_floor:
                selected.setdefault(int(index), set()).add("absolute_probability_floor")
        existence = max(0.0, 1.0 - float(row[blank_index]))
        structural = []
        if existence > 1e-8:
            for index in order:
                category = str(metadata[int(index)]["category"])
                conditional = float(row[index]) / existence if index != blank_index else None
                if index != blank_index and category in STRUCTURAL_CATEGORIES and conditional is not None and conditional >= conditional_floor:
                    structural.append(int(index))
                    selected.setdefault(int(index), set()).add("conditional_nonblank_structural_support")
        forced = sorted(structural, key=lambda index: float(row[index]), reverse=True)[:active.max_forced_structural_classes]
        mandatory = [blank_index]
        mandatory.extend(index for index in forced if index != blank_index and len(mandatory) < max_classes)
        allowed = sorted(mandatory, key=lambda index: float(row[index]), reverse=True)
        allowed.extend(index for index in sorted(selected, key=lambda item: float(row[item]), reverse=True) if index not in mandatory and len(allowed) < max_classes)
        kept_set = set(allowed)
        candidates = [{"class_index": index, "symbol": character_list[index], "category": metadata[index]["category"], "raw_probability": float(row[index]), "conditional_nonblank_probability": None if index == blank_index or existence <= 1e-8 else float(row[index]) / existence, "retention_reasons": sorted(selected[index])} for index in allowed]
        supported_but_pruned = [{"class_index": int(index), "symbol": character_list[int(index)], "raw_probability": float(row[index]), "conditional_nonblank_probability": None if index == blank_index or existence <= 1e-8 else float(row[index]) / existence, "pruning_stage": "adaptive_timestep_retention", "pruning_rule": "maximum_safety_cap" if int(index) in selected else "below_mass_and_probability_retention_thresholds", "target_mass": target_mass, "probability_floor": probability_floor, "conditional_nonblank_floor": conditional_floor, "competing_probability": float(row[allowed[-1]]) if allowed else None} for index in order if int(index) not in kept_set and (float(row[index]) >= probability_floor or (int(index) != blank_index and str(metadata[int(index)]["category"]) in STRUCTURAL_CATEGORIES and existence > 1e-8 and float(row[index]) / existence >= conditional_floor))]
        retained.append({"timestep": timestep, "is_ambiguity_expanded": is_ambiguous, "target_mass": target_mass, "probability_floor": probability_floor, "conditional_nonblank_floor": conditional_floor, "maximum_safety_cap": max_classes, "blank_probability": float(row[blank_index]), "existence_probability": existence, "raw_symbol_count": len(character_list), "retained_symbol_count": len(allowed), "retained_class_indices": allowed, "retained_candidates": candidates, "supported_but_pruned": supported_but_pruned})
    return retained


def dynamic_local_beam_width(retention: list[dict[str, Any]], policy: AdaptiveRetentionPolicy | None = None) -> int:
    """Allocate more true CTC beam states only where retained visual evidence is ambiguous."""
    active = policy or AdaptiveRetentionPolicy()
    ambiguous_fraction = sum(item["is_ambiguity_expanded"] for item in retention) / max(1, len(retention))
    mean_retained = sum(item["retained_symbol_count"] for item in retention) / max(1, len(retention))
    return active.ambiguous_beam_width if ambiguous_fraction >= 0.25 or mean_retained > active.stable_max_classes * 0.75 else active.stable_beam_width


def tight_line_bbox(image: Image.Image, *, ink_threshold: int = 245, safety_padding: int = 12, minimum_component_area: int = 8, minimum_reduction_pixels: int = 2) -> dict[str, int | bool]:
    """Trim meaningful connected ink only, retaining conservative padding and exact line coordinates."""
    grayscale = np.asarray(image.convert("L"))
    foreground = (grayscale < ink_threshold).astype(np.uint8)
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    components = [stat for index, stat in enumerate(stats) if index > 0 and int(stat[cv2.CC_STAT_AREA]) >= minimum_component_area]
    if not components:
        return {"original_x_start": 0, "original_x_end": image.width, "tight_x_start": 0, "tight_x_end": image.width, "x_start": 0, "x_end": image.width, "y_start": 0, "y_end": image.height, "removed_left_pixels": 0, "removed_right_pixels": 0, "padding_pixels": safety_padding, "minimum_component_area": minimum_component_area, "used_full_line": True, "source_line_mapping": "identity"}
    ink_left = min(int(stat[cv2.CC_STAT_LEFT]) for stat in components)
    ink_right = max(int(stat[cv2.CC_STAT_LEFT] + stat[cv2.CC_STAT_WIDTH]) for stat in components)
    x_start = max(0, ink_left - safety_padding)
    x_end = min(image.width, ink_right + safety_padding)
    if x_start <= minimum_reduction_pixels and image.width - x_end <= minimum_reduction_pixels:
        return {"original_x_start": 0, "original_x_end": image.width, "tight_x_start": 0, "tight_x_end": image.width, "x_start": 0, "x_end": image.width, "y_start": 0, "y_end": image.height, "removed_left_pixels": 0, "removed_right_pixels": 0, "padding_pixels": safety_padding, "minimum_component_area": minimum_component_area, "used_full_line": True, "source_line_mapping": "identity"}
    return {
        "original_x_start": 0,
        "original_x_end": image.width,
        "tight_x_start": x_start,
        "tight_x_end": x_end,
        "x_start": x_start,
        "x_end": x_end,
        "y_start": 0,
        "y_end": image.height,
        "removed_left_pixels": x_start,
        "removed_right_pixels": image.width - x_end,
        "padding_pixels": safety_padding,
        "minimum_component_area": minimum_component_area,
        "used_full_line": False,
        "source_line_mapping": "source_x = tight_x + tight_x_start",
    }


def overlapping_windows(source_width: int, *, window_width: int = 1024, overlap_fraction: float = 0.50) -> list[dict[str, int | float]]:
    """Produce bounded overlapping source-line windows without character chopping."""
    if source_width < 1 or window_width < 1 or not 0 <= overlap_fraction < 1:
        raise ValueError("Invalid window geometry.")
    effective_width = min(source_width, window_width)
    stride = max(1, round(effective_width * (1 - overlap_fraction)))
    starts = list(range(0, max(1, source_width - effective_width + 1), stride))
    final_start = source_width - effective_width
    if starts[-1] != final_start:
        starts.append(final_start)
    return [{"window_index": index, "x_start": start, "x_end": start + effective_width, "overlap_fraction": overlap_fraction} for index, start in enumerate(sorted(set(starts)))]


def source_line_to_page_x(source_x: float, source_line_metadata: dict[str, Any]) -> float:
    """Affine line-crop mapping; input source X remains an approximate CTC coordinate."""
    return float(source_line_metadata.get("x", 0)) - float(source_line_metadata.get("htr_padding_x", 0)) + source_x


def add_page_coordinate_provenance(artifact: dict[str, Any], source_line_metadata: dict[str, Any]) -> None:
    """Attach page estimates to existing source-line coordinate records without changing posterior evidence."""
    for timestep in artifact["timesteps"]:
        source_center = timestep.get("source_line_x_center_estimate")
        timestep["page_x_center_estimate"] = None if source_center is None else source_line_to_page_x(float(source_center), source_line_metadata)
        timestep["page_alignment_is_exact"] = False


def _probe_args(top_k: int, probability_mass: float, max_candidates: int) -> SimpleNamespace:
    return SimpleNamespace(top_k=top_k, probability_mass=probability_mass, max_candidates=max_candidates, store_full_posterior=False, allow_reference_mismatch=False)


def save_view_artifact(view_id: str, image: Image.Image, view_dir: Path, source_line: Path, crop: dict[str, int | bool], upstream_metadata: dict[str, Any], adapter: Any, args: SimpleNamespace) -> dict[str, Any]:
    view_dir.mkdir(parents=True, exist_ok=True)
    image_path = view_dir / "crop.png"
    image.save(image_path)
    artifact = build_artifact(
        view_id,
        image_path,
        {**upstream_metadata, "source_line": str(source_line.resolve()), "crop_coordinates_in_source_line": {"x_start": crop["x_start"], "x_end": crop["x_end"], "y_start": crop["y_start"], "y_end": crop["y_end"]}},
        adapter,
        args,
        raw_posterior_path=view_dir / "raw_ctc_posterior.npy",
    )
    add_page_coordinate_provenance(artifact, dict(upstream_metadata.get("source_line_metadata", {})))
    path = view_dir / "ctc_evidence.json"
    import json
    path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    write_overlay(image_path, artifact["timesteps"], view_dir / "uncertainty_overlay.png")
    write_report(artifact, view_dir)
    return {"view_id": view_id, "view_type": upstream_metadata["view_type"], "artifact_path": path, "crop_coordinates_in_source_line": artifact["source_line_metadata"]["crop_coordinates_in_source_line"], "ctc_evidence": artifact}


def ambiguous_regions(timesteps: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Consolidate branch timesteps by source interval; no global beam pruning is used here."""
    regions: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    for record in timesteps:
        if record.get("is_branch_candidate") and not record.get("maps_to_padding"):
            active.append(record)
        elif active:
            regions.append(_finish_region(active, len(regions)))
            active = []
    if active:
        regions.append(_finish_region(active, len(regions)))
    return regions


def _finish_region(records: list[dict[str, Any]], index: int) -> dict[str, Any]:
    return {"region_index": index, "source_x_start": min(float(item["source_line_x_start_estimate"]) for item in records), "source_x_end": max(float(item["source_line_x_end_estimate"]) for item in records), "source_timestep_start": int(records[0]["timestep"]), "source_timestep_end": int(records[-1]["timestep"]), "branch_reasons": sorted({reason for item in records for reason in item.get("branch_reasons", [])}), "probe_reasons": sorted({reason for item in records for reason in item.get("probe_reasons", [])})}


def _view_indices(artifact: dict[str, Any], start: float, end: float) -> list[int]:
    indices: list[int] = []
    for record in artifact["timesteps"]:
        if record.get("maps_to_padding"):
            continue
        left, right = record.get("source_line_x_start_estimate"), record.get("source_line_x_end_estimate")
        if left is not None and right is not None and float(right) >= start and float(left) <= end:
            indices.append(int(record["timestep"]))
    return indices


def _candidate_from_beam(beam: dict[str, Any], *, view: dict[str, Any], region: dict[str, Any], indices: list[int], origin: str, search: dict[str, Any], retention: list[dict[str, Any]]) -> dict[str, Any] | None:
    text = beam["text"]
    if not text:
        return None
    source_spans = []
    for span in beam.get("contributing_timestep_spans", []):
        start = indices[int(span["timestep_start"])]
        end = indices[int(span["timestep_end"])]
        source_spans.append({**span, "source_timestep_start": start, "source_timestep_end": end})
    symbol_scores = []
    for span in beam.get("contributing_timestep_spans", []):
        probabilities = []
        for timestep in range(int(span["timestep_start"]), int(span["timestep_end"]) + 1):
            candidate = next((item for item in retention[timestep]["retained_candidates"] if item["class_index"] == span["class_index"]), None)
            if candidate is not None:
                probabilities.append(float(candidate["raw_probability"]))
        if probabilities:
            symbol_scores.append({"symbol_position": int(span["symbol_position"]), "class_index": int(span["class_index"]), "local_visual_log_score": float(np.log(np.clip(np.mean(probabilities), 1e-12, 1.0)))})
    return {"unicode_sequence": text, "view_id": view["view_id"], "view_type": view["view_type"], "origin": origin, "source_timestep_spans": source_spans, "source_x_start": region["source_x_start"], "source_x_end": region["source_x_end"], "local_ctc_sequence_log_score": beam["log_score"], "local_symbol_visual_scores": symbol_scores, "refined_visual_log_score": None, "aksharas": compose_aksharas(list(text)), "branch_reasons": region["branch_reasons"], "probe_reasons": region["probe_reasons"], "local_search_id": search["search_id"], "local_search": search, "adaptive_timestep_retention": retention}


def local_ctc_candidates(view: dict[str, Any], region: dict[str, Any], *, policy: AdaptiveRetentionPolicy | None = None, anchored_rescue_mode: str = "selective", multiview_symbol_support: dict[str, int] | None = None, legacy_beam_width: int = 12, legacy_nbest: int = 6, nbest: int = 12, beam_width: int | None = None) -> list[dict[str, Any]]:
    """Run sparse adaptive and constrained local CTC prefix beams without modifying raw P."""
    active = policy or AdaptiveRetentionPolicy()
    started = perf_counter()
    artifact_path = Path(view["artifact_path"])
    evidence, posterior = load_evidence_tensor(artifact_path)
    indices = _view_indices(evidence, region["source_x_start"], region["source_x_end"])
    if not indices:
        return []
    local = posterior[indices]
    local_records = [evidence["timesteps"][index] for index in indices]
    character_list = list(evidence["model"]["character_list"])
    blank_index = int(evidence["model"]["blank_class_index"])
    retention = adaptive_symbol_retention(local.detach().cpu().numpy(), local_records, character_list, blank_index, active)
    allowed = [item["retained_class_indices"] for item in retention]
    legacy_started = perf_counter()
    legacy_beams, legacy_search = ctc_prefix_beam_search(local, character_list, blank_index=blank_index, beam_width=legacy_beam_width, nbest=legacy_nbest, return_diagnostics=True)
    legacy_runtime_milliseconds = round((perf_counter() - legacy_started) * 1000, 3)
    legacy_aksharas = sorted({item["akshara_text"] for beam in legacy_beams for item in compose_aksharas(list(beam["text"]))})
    selected_beam_width = beam_width if beam_width is not None else dynamic_local_beam_width(retention, active)
    adaptive_started = perf_counter()
    beams, search = ctc_prefix_beam_search(local, character_list, blank_index=blank_index, beam_width=selected_beam_width, nbest=nbest, allowed_indices_by_timestep=allowed, return_diagnostics=True)
    adaptive_beam_runtime_milliseconds = round((perf_counter() - adaptive_started) * 1000, 3)
    region_index = region.get("region_index", "unindexed")
    search.update({"search_id": f"{view['view_id']}:{region_index}:{region['source_x_start']:.3f}-{region['source_x_end']:.3f}:adaptive", "policy": asdict(active), "legacy_fixed_beam_width": legacy_beam_width, "legacy_sequence_count": len(legacy_beams), "legacy_akshara_candidates": legacy_aksharas, "legacy_states_explored": legacy_search["states_explored"], "legacy_runtime_milliseconds": legacy_runtime_milliseconds, "adaptive_sequence_count": len(beams), "adaptive_beam_runtime_milliseconds": adaptive_beam_runtime_milliseconds, "local_pipeline_runtime_milliseconds": round((perf_counter() - started) * 1000, 3), "adaptive_timestep_retention": retention})
    result: list[dict[str, Any]] = []
    for beam in beams:
        candidate = _candidate_from_beam(beam, view=view, region=region, indices=indices, origin="high_resolution_window" if view["view_type"] == "window" else "adaptive_local_ctc_alternative", search=search, retention=retention)
        if candidate is not None:
            result.append(candidate)
    generated_symbols = {symbol for candidate in result for symbol in candidate["unicode_sequence"]}
    coverage_required = sorted({entry["class_index"] for record in retention for entry in record["retained_candidates"] if entry["class_index"] != blank_index}, key=lambda index: max(float(local[timestep, index]) for timestep in range(local.shape[0])), reverse=True)
    if anchored_rescue_mode not in {"disabled", "selective", "exhaustive"}:
        raise ValueError("anchored_rescue_mode must be disabled, selective, or exhaustive.")
    priority_records = [rescue_priority_components(index, local, retention, character_list, blank_index, generated_symbols, (multiview_symbol_support or {}).get(character_list[index], 1)) for index in coverage_required]
    if anchored_rescue_mode == "exhaustive":
        anchored_records = priority_records[:active.max_anchored_classes]
    elif anchored_rescue_mode == "selective":
        eligible = [item for item in priority_records if item["visual_support"] >= active.selective_rescue_min_probability and (item["structural_importance"] > 0.0 or item["disappearance_penalty"] > 0.0)]
        anchored_records = sorted(eligible, key=lambda item: item["rescue_priority"], reverse=True)[:active.selective_rescue_max_classes]
    else:
        anchored_records = []
    anchored_required = [item["class_index"] for item in anchored_records]
    anchored_count = 0
    for class_index in anchored_required:
        symbol = character_list[class_index]
        if symbol in generated_symbols:
            continue
        anchored_started = perf_counter()
        anchored_beams, anchored_search = ctc_prefix_beam_search(local, character_list, blank_index=blank_index, beam_width=active.anchored_beam_width, nbest=1, allowed_indices_by_timestep=allowed, required_class_index=class_index, return_diagnostics=True)
        anchored_search.update({"search_id": f"{view['view_id']}:{region_index}:{region['source_x_start']:.3f}-{region['source_x_end']:.3f}:anchored:{class_index}", "source_adaptive_search_id": search["search_id"], "required_class_index": class_index, "required_symbol": symbol, "coverage_mode": "constrained_ctc_prefix_beam", "runtime_milliseconds": round((perf_counter() - anchored_started) * 1000, 3)})
        for beam in anchored_beams:
            candidate = _candidate_from_beam(beam, view=view, region=region, indices=indices, origin="anchored_local_ctc_alternative", search=anchored_search, retention=retention)
            if candidate is not None:
                result.append(candidate)
                anchored_count += 1
                break
    retained_symbols = {entry["symbol"] for record in retention for entry in record["retained_candidates"] if entry["class_index"] != blank_index}
    generated_symbols = {symbol for candidate in result for symbol in candidate["unicode_sequence"]}
    search["anchored_sequence_count"] = anchored_count
    search["retained_symbols_lost_before_local_decoding"] = sorted(retained_symbols - generated_symbols)
    search["anchored_rescue_mode"] = anchored_rescue_mode
    search["rescue_priority_components"] = priority_records
    search["coverage_anchored_symbols"] = [item["symbol"] for item in anchored_records]
    search["coverage_capped_symbols"] = [item["symbol"] for item in priority_records if item not in anchored_records]
    search["retained_symbol_max_probability"] = [{"symbol": character_list[index], "max_raw_probability": max(float(local[timestep, index]) for timestep in range(local.shape[0]))} for index in coverage_required]
    search["coverage_anchor_boundary_probability"] = None if not anchored_required else max(float(local[timestep, anchored_required[-1]]) for timestep in range(local.shape[0]))
    search["coverage_safety_cap"] = active.max_anchored_classes
    search["retained_symbol_count_union"] = len(retained_symbols)
    return result


def candidate_observation(candidate: dict[str, Any]) -> dict[str, Any]:
    """Keep candidate-level provenance compact; detailed retention lives in local_searches."""
    return {key: value for key, value in candidate.items() if key not in {"local_search", "adaptive_timestep_retention"}}


def local_searches(candidates: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Emit each local CTC search and its immutable retention evidence exactly once."""
    searches: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        search = candidate.get("local_search")
        if search is not None:
            searches[search["search_id"]] = search
    return list(searches.values())


def candidate_union(candidates: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate displayed text while retaining every correlated view and score separately."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        grouped[str(candidate["unicode_sequence"])].append(candidate_observation(candidate))
    return [{"unicode_sequence": text, "observations": observations, "contributing_views": [item["view_id"] for item in observations], "origins": sorted({item["origin"] for item in observations}), "akshara_alternatives": [item["aksharas"] for item in observations]} for text, observations in grouped.items()]


def recall_diagnostics(region: dict[str, Any], full_view: dict[str, Any], windows: list[dict[str, Any]], local_candidates: list[dict[str, Any]], whole_line_beams: list[str]) -> dict[str, Any]:
    full_symbols = {item["symbol"] for record in full_view["ctc_evidence"]["timesteps"] if int(record["timestep"]) in _view_indices(full_view["ctc_evidence"], region["source_x_start"], region["source_x_end"]) for item in record["candidates"]}
    window_symbols = {item["symbol"] for view in windows for record in view["ctc_evidence"]["timesteps"] if int(record["timestep"]) in _view_indices(view["ctc_evidence"], region["source_x_start"], region["source_x_end"]) for item in record["candidates"]}
    local_sequences = sorted({item["unicode_sequence"] for item in local_candidates})
    window_only = [item for item in local_candidates if item["view_type"] == "window" and not any(item["unicode_sequence"] in beam for beam in whole_line_beams)]
    searches = {id(item["local_search"]): item["local_search"] for item in local_candidates if "local_search" in item}
    retention_records = [record for item in local_candidates for record in item.get("adaptive_timestep_retention", [])]
    standard_searches = [search for search in searches.values() if "coverage_mode" not in search]
    anchored_searches = [search for search in searches.values() if "coverage_mode" in search]
    lost_symbols = sorted({symbol for search in standard_searches for symbol in search.get("retained_symbols_lost_before_local_decoding", [])})
    capped_symbols = {symbol for search in standard_searches for symbol in search.get("coverage_capped_symbols", [])}
    akshara_texts = {akshara["akshara_text"] for item in local_candidates for akshara in item["aksharas"]}
    coverage = sum(any(sequence in beam for beam in whole_line_beams) for sequence in local_sequences) / max(1, len(local_sequences))
    provenance = []
    for symbol in lost_symbols:
        relevant = [search for search in standard_searches if symbol in search.get("retained_symbols_lost_before_local_decoding", [])]
        def support(search: dict[str, Any]) -> float:
            return next((float(item["max_raw_probability"]) for item in search.get("retained_symbol_max_probability", []) if item["symbol"] == symbol), 0.0)
        selected = max(relevant, key=support)
        provenance.append({"symbol": symbol, "pruning_stage": "local_ctc_beam", "pruning_rule": "beam_width_after_adaptive_symbol_retention" if symbol not in capped_symbols else "anchored_coverage_safety_cap", "threshold": selected.get("coverage_safety_cap") if symbol in capped_symbols else selected.get("beam_width"), "candidate_probability": support(selected), "competing_probability": selected.get("coverage_anchor_boundary_probability") if symbol in capped_symbols else None})
    return {**region, "raw_symbol_present": bool(full_symbols), "window_symbol_present": bool(window_symbols), "raw_symbols": sorted(full_symbols), "window_symbols": sorted(window_symbols), "raw_symbol_count": len(full_symbols | window_symbols), "retained_symbol_count": len({candidate["symbol"] for record in retention_records for candidate in record["retained_candidates"]}), "mean_retained_classes_per_timestep": sum(record["retained_symbol_count"] for record in retention_records) / max(1, len(retention_records)), "max_retained_classes_per_timestep": max((record["retained_symbol_count"] for record in retention_records), default=0), "local_beam_states_explored": sum(search.get("states_explored", 0) for search in standard_searches), "anchored_beam_states_explored": sum(search.get("states_explored", 0) for search in anchored_searches), "local_sequence_present": bool(local_sequences), "local_sequence_candidates": local_sequences, "local_sequence_count": len(local_sequences), "akshara_present": bool(akshara_texts), "akshara_candidate_count": len(akshara_texts), "whole_line_beam_present": any(sequence in beam for sequence in local_sequences for beam in whole_line_beams), "whole_line_top8_coverage": coverage, "window_only_candidate_count": len(window_only), "window_candidates_absent_from_whole_line_top8": [{"unicode_sequence": item["unicode_sequence"], "view_id": item["view_id"]} for item in window_only], "symbols_present_but_lost_before_local_decoding": lost_symbols, "lost_symbol_pruning_provenance": provenance, "reason_pruned": "not_in_whole_line_top8_but_retained_as_local_visual_candidate" if window_only else None}


def adaptive_recall_summary(local_regions: list[dict[str, Any]], policy: AdaptiveRetentionPolicy, whole_line_beams: Iterable[str]) -> dict[str, Any]:
    """Aggregate retained visual evidence without treating correlated views as independent probabilities."""
    observations = [candidate for region in local_regions for candidate in region["candidate_observations"]]
    displayed = [candidate for region in local_regions for candidate in region["candidate_union"]]
    retention_by_key: dict[tuple[str, float, float, int], dict[str, Any]] = {}
    searches: dict[int, dict[str, Any]] = {}
    for observation in observations:
        searches[id(observation["local_search"])] = observation["local_search"]
        for record in observation["adaptive_timestep_retention"]:
            key = (observation["view_id"], float(observation["source_x_start"]), float(observation["source_x_end"]), int(record["timestep"]))
            retention_by_key[key] = record
    retention = list(retention_by_key.values())
    global_beams = list(whole_line_beams)
    window_only = [candidate for candidate in observations if candidate["view_type"] == "window" and not any(candidate["unicode_sequence"] in beam for beam in global_beams)]
    window_only_sequences = {candidate["unicode_sequence"] for candidate in window_only}
    window_only_aksharas = {akshara["akshara_text"] for candidate in window_only for akshara in candidate["aksharas"]}
    standard_searches = [search for search in searches.values() if "coverage_mode" not in search]
    anchored_searches = [search for search in searches.values() if "coverage_mode" in search]
    return {"adaptive_retention_policy": asdict(policy), "legacy_local_search": {"fixed_beam_width": 12, "nbest": 6, "candidate_classes_per_timestep": "all_vocab_classes"}, "raw_local_timestep_count": len(retention), "raw_local_candidate_count": sum(record["raw_symbol_count"] for record in retention), "retained_local_candidate_count": sum(record["retained_symbol_count"] for record in retention), "mean_retained_classes_per_timestep": sum(record["retained_symbol_count"] for record in retention) / max(1, len(retention)), "max_retained_classes_per_timestep": max((record["retained_symbol_count"] for record in retention), default=0), "supported_but_pruned_candidate_count": sum(len(record["supported_but_pruned"]) for record in retention), "local_search_call_count": len(standard_searches), "legacy_local_beam_states_explored": sum(search.get("legacy_states_explored", 0) for search in standard_searches), "legacy_local_runtime_milliseconds": round(sum(float(search.get("legacy_runtime_milliseconds", 0.0)) for search in standard_searches), 3), "local_beam_states_explored": sum(search.get("states_explored", 0) for search in standard_searches), "adaptive_beam_runtime_milliseconds": round(sum(float(search.get("adaptive_beam_runtime_milliseconds", 0.0)) for search in standard_searches), 3), "local_pipeline_runtime_milliseconds": round(sum(float(search.get("local_pipeline_runtime_milliseconds", 0.0)) for search in standard_searches), 3), "anchored_beam_states_explored": sum(search.get("states_explored", 0) for search in anchored_searches), "anchored_runtime_milliseconds": round(sum(float(search.get("runtime_milliseconds", 0.0)) for search in anchored_searches), 3), "legacy_local_sequence_count": sum(int(search.get("legacy_sequence_count", 0)) for search in standard_searches), "adaptive_local_sequence_count": sum(int(search.get("adaptive_sequence_count", 0)) for search in standard_searches), "anchored_local_sequence_count": sum(int(search.get("anchored_sequence_count", 0)) for search in standard_searches), "legacy_akshara_candidate_count": len({akshara for search in standard_searches for akshara in search.get("legacy_akshara_candidates", [])}), "candidate_observation_count": len(observations), "candidate_union_count": len(displayed), "akshara_candidate_count": len({akshara["akshara_text"] for candidate in observations for akshara in candidate["aksharas"]}), "window_only_candidate_observation_count": len(window_only), "window_only_unique_sequence_count": len(window_only_sequences), "window_only_unique_akshara_count": len(window_only_aksharas)}


def target_path_diagnostics(local_regions: list[dict[str, Any]], targets: Iterable[str]) -> list[dict[str, Any]]:
    """Report whether a requested visual target survives generic retention and local composition."""
    observations = [candidate for region in local_regions for candidate in region["candidate_observations"]]
    results: list[dict[str, Any]] = []
    for target in targets:
        retention_groups = [{entry["symbol"] for record in candidate["adaptive_timestep_retention"] for entry in record["retained_candidates"]} for candidate in observations]
        visually_retained = any(set(target).issubset(symbols) for symbols in retention_groups)
        sequences = sorted({candidate["unicode_sequence"] for candidate in observations if target in candidate["unicode_sequence"]})
        aksharas = sorted({akshara["akshara_text"] for candidate in observations for akshara in candidate["aksharas"] if target == akshara["akshara_text"]})
        results.append({"target": target, "visually_retained_under_generic_policy": visually_retained, "local_sequence_candidates": sequences, "local_akshara_candidates": aksharas, "outcome": "visually_retained_and_preserved" if visually_retained and (sequences or aksharas) else "visually_retained_but_not_reached_local_candidate" if visually_retained else "not_visually_retained_under_generic_policy"})
    return results


def local_visual_category_mass(local_searches: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Summarize raw retained category support without cross-view probability multiplication."""
    per_search: list[dict[str, float]] = []
    for search in local_searches:
        categories: dict[str, float] = defaultdict(float)
        for record in search.get("adaptive_timestep_retention", []):
            for candidate in record["retained_candidates"]:
                categories[str(candidate["category"])] += float(candidate["raw_probability"])
        per_search.append(dict(categories))
    return {category: max((mass.get(category, 0.0) for mass in per_search), default=0.0) for category in CATEGORIES}


def classify_local_regions(local_regions: list[dict[str, Any]], *, line_width: float) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Attach local visual category evidence before forming separate future context streams."""
    inputs = [{**item["region"], "visual_category_mass": local_visual_category_mass(item["local_searches"])} for item in local_regions]
    classified = classify_local_region_roles(inputs, line_width=line_width)
    return classified, local_context_streams(classified)


def view_recognition_comparison(full_view: dict[str, Any], tight_view: dict[str, Any], local_regions: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Compare full and tight recognizer observations without declaring either superior."""
    candidates = [candidate for region in local_regions for candidate in region["candidate_observations"]]
    def metrics(view: dict[str, Any]) -> dict[str, Any]:
        timesteps = view["ctc_evidence"]["timesteps"]
        local = [candidate for candidate in candidates if candidate["view_id"] == view["view_id"]]
        crop = view["crop_coordinates_in_source_line"]
        return {"view_id": view["view_id"], "effective_text_pixels": int(crop["x_end"]) - int(crop["x_start"]), "mean_normalized_entropy": sum(float(item.get("normalized_entropy", 0.0)) for item in timesteps) / max(1, len(timesteps)), "mean_top1_top2_margin": sum(float(item.get("top1_top2_margin", 0.0)) for item in timesteps) / max(1, len(timesteps)), "branch_region_timestep_count": sum(bool(item.get("is_branch_candidate")) for item in timesteps), "local_candidate_observation_count": len(local), "local_unique_sequence_count": len({item["unicode_sequence"] for item in local}), "recognition_runtime_milliseconds": view.get("recognition_runtime_milliseconds")}
    return {"full_line": metrics(full_view), "tight_line": metrics(tight_view), "interpretation": "Comparison only. Correlated visual observations are not fused and neither view is selected as correct."}


def role_from_evidence(evidence_path: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Infer page layout streams from sibling evidence artifacts without using OCR language quality."""
    siblings = sorted(evidence_path.parent.parent.glob("*/ctc_evidence.json"))
    regions: list[LayoutRegion] = []
    for path in siblings:
        evidence, posterior = load_evidence_tensor(path)
        metadata = evidence.get("source_line_metadata", {})
        if not {"x", "y", "w", "h"}.issubset(metadata):
            continue
        categories = category_index(vocabulary_metadata(evidence["model"]["character_list"], int(evidence["model"]["blank_class_index"])))
        digit_mass = float(posterior[:, categories.get("digit", [])].sum(-1).mean()) if categories.get("digit") else 0.0
        devanagari_mass = float(sum(posterior[:, categories.get(name, [])].sum(-1).mean() for name in ("consonant", "independent_vowel", "dependent_vowel", "virama") if categories.get(name)))
        regions.append(LayoutRegion(str(evidence["line_id"]), {key: float(metadata[key]) for key in ("x", "y", "w", "h")}, digit_mass, devanagari_mass))
    classifications = classify_layout_roles(regions)
    streams = layout_streams(classifications)
    current = next((item for item in classifications if item["line_id"] == Path(evidence_path).parent.name), {"line_id": Path(evidence_path).parent.name, "layout_role": "UNKNOWN", "role_confidence": 0.0, "role_evidence": {"reason": "No sibling page geometry available."}})
    return current, streams


def write_visual_recall_report(result: dict[str, Any], output_path: Path) -> None:
    """Write a human-readable inventory of retained correlated visual alternatives."""
    import html
    import json
    rows = []
    for item in result["ambiguous_regions"]:
        diagnostic = item["recall_diagnostic"]
        recovered = ", ".join(candidate["unicode_sequence"] for candidate in diagnostic["window_candidates_absent_from_whole_line_top8"]) or "none"
        lost = ", ".join(diagnostic["symbols_present_but_lost_before_local_decoding"]) or "none"
        rows.append(f"<tr><td>{diagnostic['region_index']}</td><td>{diagnostic['source_x_start']:.1f}-{diagnostic['source_x_end']:.1f}</td><td>{diagnostic['mean_retained_classes_per_timestep']:.2f}/{diagnostic['max_retained_classes_per_timestep']}</td><td>{diagnostic['local_beam_states_explored']}</td><td>{diagnostic['local_sequence_count']}</td><td>{diagnostic['akshara_candidate_count']}</td><td>{diagnostic['window_only_candidate_count']}</td><td>{html.escape(recovered)}</td><td>{html.escape(lost)}</td></tr>")
    document = f"""<!doctype html><html><head><meta charset="utf-8"><title>Stage 6B visual candidate recall</title><style>body{{font-family:Segoe UI,sans-serif;margin:24px;color:#202124}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #aaa;padding:6px;text-align:left;vertical-align:top}}pre{{white-space:pre-wrap;background:#f3f5f5;padding:12px}}</style></head><body>
<h1>Stage 6B Visual Candidate Recall</h1><p>All CTC posteriors remain separate correlated visual observations. This report measures retained alternatives; it does not select a final Sanskrit reading.</p>
<h2>Layout Streams</h2><pre>{html.escape(json.dumps({'layout_region': result['layout_region'], 'stream_counts': {name: len(items) for name, items in result['layout_streams'].items()}}, ensure_ascii=False, indent=2))}</pre>
<h2>Crop and Window Provenance</h2><pre>{html.escape(json.dumps({'tight_crop': result['tight_crop'], 'window_count': result['window_count'], 'overlap_fraction': result['overlap_fraction'], 'views': result['views']}, ensure_ascii=False, indent=2))}</pre>
<h2>Full Versus Tight Recognition</h2><pre>{html.escape(json.dumps(result.get('full_vs_tight_recognition', {}), ensure_ascii=False, indent=2))}</pre>
<h2>Retention and Search Audit</h2><pre>{html.escape(json.dumps(result.get('adaptive_recall_summary', {}), ensure_ascii=False, indent=2))}</pre>
<h2>Selective Rescue Oracle Comparison</h2><pre>{html.escape(json.dumps(result.get('exhaustive_oracle_comparison'), ensure_ascii=False, indent=2))}</pre>
<h2>Local Region Roles and Context Streams</h2><pre>{html.escape(json.dumps({'roles': result.get('local_region_roles', []), 'stream_counts': {name: len(items) for name, items in result.get('local_context_streams', {}).items()}}, ensure_ascii=False, indent=2))}</pre>
<h2>Source-X Akshara DAG and Visual Span Lattice</h2><pre>{html.escape(json.dumps({'nodes': len(result.get('source_x_akshara_dag', {}).get('nodes', [])), 'akshara_edges': result.get('source_x_akshara_dag', {}).get('akshara_edge_count'), 'continuity_edges': result.get('source_x_akshara_dag', {}).get('continuity_edge_count'), 'disconnected_nodes': result.get('source_x_akshara_dag', {}).get('disconnected_node_ids', []), 'boundary_hypotheses': len(result.get('source_x_akshara_dag', {}).get('boundary_hypotheses', [])), 'span_candidates': len(result.get('visual_span_lattice', {}).get('span_candidates', [])), 'span_pruning': result.get('visual_span_lattice', {}).get('pruning', {})}, ensure_ascii=False, indent=2))}</pre>
<h2>Requested Visual Target Diagnostics</h2><pre>{html.escape(json.dumps(result.get('requested_visual_target_diagnostics', []), ensure_ascii=False, indent=2))}</pre>
<h2>Candidate Recall Diagnostics</h2><table><tr><th>Region</th><th>Source X</th><th>Mean/max retained classes</th><th>CTC states</th><th>Local sequences</th><th>Aksharas</th><th>Window-only observations</th><th>Window candidates absent from top-8</th><th>Retained symbols absent after local decoding</th></tr>{''.join(rows)}</table>
<h2>Non-Fusion Policy</h2><p>{html.escape(result['non_fusion_policy'])}</p>
</body></html>"""
    output_path.write_text(document, encoding="utf-8")