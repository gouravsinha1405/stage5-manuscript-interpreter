"""Spatial-first manuscript layout role classification and non-destructive streams."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Any, Iterable


MAIN_TEXT = "MAIN_TEXT"
MARGIN_NUMERIC = "MARGIN_NUMERIC"
MARGIN_NOTE = "MARGIN_NOTE"
HEADER = "HEADER"
FOOTER = "FOOTER"
FOLIO_MARK = "FOLIO_MARK"
ANNOTATION = "ANNOTATION"
UNKNOWN = "UNKNOWN"
INLINE_NUMERIC = "INLINE_NUMERIC"
SCRIBAL_MARK = "SCRIBAL_MARK"
PUNCTUATION_MARK = "PUNCTUATION_MARK"


@dataclass(frozen=True)
class LayoutRegion:
    line_id: str
    bbox: dict[str, float]
    digit_posterior_mass: float = 0.0
    devanagari_posterior_mass: float = 0.0


def page_bounds(regions: Iterable[LayoutRegion]) -> dict[str, float]:
    items = list(regions)
    if not items:
        raise ValueError("At least one layout region is required.")
    return {
        "width": max(item.bbox["x"] + item.bbox["w"] for item in items),
        "height": max(item.bbox["y"] + item.bbox["h"] for item in items),
    }


def classify_layout_roles(regions: Iterable[LayoutRegion]) -> list[dict[str, Any]]:
    """Classify by geometry first; posterior mass only distinguishes spatial margin subtypes."""
    items = list(regions)
    if not items:
        return []
    bounds = page_bounds(items)
    typical_width = median(item.bbox["w"] for item in items)
    typical_x = median(item.bbox["x"] for item in items)
    results: list[dict[str, Any]] = []
    for item in items:
        box = item.bbox
        center_y = (box["y"] + box["h"] / 2) / max(1.0, bounds["height"])
        wide_line = box["w"] >= typical_width * 0.65
        horizontally_aligned = abs(box["x"] - typical_x) <= max(20.0, typical_width * 0.15)
        margin_distance = min(abs(box["x"] - typical_x), abs((box["x"] + box["w"]) - (typical_x + typical_width)))
        spatial_margin = not wide_line and margin_distance >= typical_width * 0.20
        features = {
            "page_relative_x": box["x"] / max(1.0, bounds["width"]),
            "page_relative_y": box["y"] / max(1.0, bounds["height"]),
            "relative_width": box["w"] / max(1.0, typical_width),
            "wide_line": wide_line,
            "horizontally_aligned_with_main_block": horizontally_aligned,
            "spatial_margin": spatial_margin,
            "digit_posterior_mass": item.digit_posterior_mass,
            "devanagari_posterior_mass": item.devanagari_posterior_mass,
        }
        if wide_line and horizontally_aligned and 0.08 <= center_y <= 0.92:
            role, confidence = MAIN_TEXT, 0.85
        elif spatial_margin and item.digit_posterior_mass >= 0.45:
            role, confidence = MARGIN_NUMERIC, 0.75
        elif spatial_margin and center_y <= 0.15:
            role, confidence = FOLIO_MARK, 0.65
        elif spatial_margin:
            role, confidence = MARGIN_NOTE, 0.60
        elif wide_line and center_y < 0.08:
            role, confidence = HEADER, 0.55
        elif wide_line and center_y > 0.92:
            role, confidence = FOOTER, 0.55
        elif box["w"] < typical_width * 0.35:
            role, confidence = ANNOTATION, 0.45
        else:
            role, confidence = UNKNOWN, 0.30
        results.append({"line_id": item.line_id, "bbox": box, "layout_role": role, "role_confidence": confidence, "role_evidence": features})
    return results


def layout_streams(classifications: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Keep all regions while reserving semantic-context input for spatially classified main text."""
    entries = list(classifications)
    return {
        "MAIN_TEXT_STREAM": [entry for entry in entries if entry["layout_role"] == MAIN_TEXT],
        "AUXILIARY_LAYOUT_STREAM": [entry for entry in entries if entry["layout_role"] != MAIN_TEXT],
    }


def classify_local_region_roles(regions: Iterable[dict[str, Any]], *, line_width: float) -> list[dict[str, Any]]:
    """Classify physical-line regions from source geometry and local visual category mass only."""
    results: list[dict[str, Any]] = []
    for region in regions:
        start, end = float(region["source_x_start"]), float(region["source_x_end"])
        width = max(0.0, end - start)
        masses = dict(region.get("visual_category_mass", {}))
        digit_mass = float(masses.get("digit", 0.0))
        devanagari_mass = sum(float(masses.get(name, 0.0)) for name in ("consonant", "independent_vowel", "dependent_vowel", "virama"))
        punctuation_mass = float(masses.get("punctuation", 0.0)) + float(masses.get("whitespace", 0.0))
        edge_distance = min(start, max(0.0, line_width - end)) / max(1.0, line_width)
        isolated = width <= max(20.0, line_width * 0.025)
        evidence = {"source_x_start": start, "source_x_end": end, "relative_width": width / max(1.0, line_width), "edge_distance_ratio": edge_distance, "isolated": isolated, "digit_posterior_mass": digit_mass, "devanagari_posterior_mass": devanagari_mass, "punctuation_posterior_mass": punctuation_mass}
        if digit_mass >= 0.40 and digit_mass >= devanagari_mass:
            role, confidence = (MARGIN_NUMERIC, 0.78) if edge_distance <= 0.08 else (INLINE_NUMERIC, 0.72)
        elif punctuation_mass >= 0.55 and punctuation_mass >= devanagari_mass:
            role, confidence = PUNCTUATION_MARK, 0.68
        elif isolated and devanagari_mass < 0.20:
            role, confidence = SCRIBAL_MARK, 0.48
        elif devanagari_mass >= digit_mass and devanagari_mass >= punctuation_mass:
            role, confidence = MAIN_TEXT, 0.68
        else:
            role, confidence = UNKNOWN, 0.35
        results.append({"region_index": region.get("region_index"), "source_x_start": start, "source_x_end": end, "local_role": role, "role_confidence": confidence, "role_evidence": evidence})
    return results


def local_context_streams(classifications: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Reserve only local main-text evidence for future linguistic context without deleting others."""
    entries = list(classifications)
    return {
        "LINGUISTIC_MAIN_TEXT_STREAM": [entry for entry in entries if entry["local_role"] == MAIN_TEXT],
        "AUXILIARY_MANUSCRIPT_STREAM": [entry for entry in entries if entry["local_role"] != MAIN_TEXT],
    }