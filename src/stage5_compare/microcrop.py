"""Uncertainty-driven, provenance-preserving overlapping crop utilities."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Sequence


def _contiguous_regions(
    timesteps: Sequence[dict[str, Any]], select: Callable[[dict[str, Any]], bool]
) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    start: int | None = None
    for index, timestep in enumerate(timesteps):
        selected = select(timestep)
        if selected and start is None:
            start = index
        if start is not None and (not selected or index == len(timesteps) - 1):
            end = index if selected else index - 1
            selected_timesteps = timesteps[start : end + 1]
            reasons = Counter(
                reason
                for item in selected_timesteps
                for reason in item.get("branch_reasons", [])
            )
            regions.append(
                {
                    "region_index": len(regions),
                    "timestep_start": int(selected_timesteps[0]["timestep"]),
                    "timestep_end": int(selected_timesteps[-1]["timestep"]),
                    "x_start": int(selected_timesteps[0]["x_start_estimate"]),
                    "x_end": int(selected_timesteps[-1]["x_end_estimate"]),
                    "mean_normalized_entropy": sum(
                        float(item["normalized_entropy"]) for item in selected_timesteps
                    )
                    / len(selected_timesteps),
                    "branch_reason_counts": dict(sorted(reasons.items())),
                }
            )
            start = None
    return regions


def high_uncertainty_regions(
    timesteps: Sequence[dict[str, Any]], threshold: float
) -> list[dict[str, Any]]:
    """Group adjacent timesteps at or above a visual uncertainty threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("The uncertainty threshold must be between zero and one.")
    return _contiguous_regions(
        timesteps, lambda timestep: float(timestep["normalized_entropy"]) >= threshold
    )


def branch_candidate_regions(timesteps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group adjacent timesteps selected by the stored transparent branch policy."""
    return _contiguous_regions(timesteps, lambda timestep: bool(timestep.get("is_branch_candidate")))


def probe_candidate_regions(
    timesteps: Sequence[dict[str, Any]], max_gap_timesteps: int = 1
) -> list[dict[str, Any]]:
    """Consolidate nearby severe ambiguity positions before expensive crop probing."""
    if max_gap_timesteps < 0:
        raise ValueError("max_gap_timesteps must be non-negative.")
    selected = [
        timestep
        for timestep in timesteps
        if timestep.get("is_probe_candidate") and not timestep.get("maps_to_padding", False)
    ]
    groups: list[list[dict[str, Any]]] = []
    for timestep in selected:
        if not groups or int(timestep["timestep"]) - int(groups[-1][-1]["timestep"]) > max_gap_timesteps + 1:
            groups.append([timestep])
        else:
            groups[-1].append(timestep)
    regions: list[dict[str, Any]] = []
    for group in groups:
        reasons = Counter(reason for item in group for reason in item.get("probe_reasons", []))
        regions.append(
            {
                "region_index": len(regions),
                "timestep_start": int(group[0]["timestep"]),
                "timestep_end": int(group[-1]["timestep"]),
                "x_start": int(group[0]["x_start_estimate"]),
                "x_end": int(group[-1]["x_end_estimate"]),
                "contributing_probe_timesteps": [int(item["timestep"]) for item in group],
                "merged_gap_timestep_count": int(group[-1]["timestep"]) - int(group[0]["timestep"]) + 1 - len(group),
                "mean_normalized_entropy": sum(float(item["normalized_entropy"]) for item in group) / len(group),
                "probe_reason_counts": dict(sorted(reasons.items())),
            }
        )
    return regions


def selected_ambiguity_regions(
    timesteps: Sequence[dict[str, Any]], *, selection_mode: str, entropy_threshold: float
) -> tuple[list[dict[str, Any]], str]:
    """Use compound evidence when available, retaining v1 entropy-only compatibility."""
    if selection_mode not in {"compound", "branch", "entropy"}:
        raise ValueError("selection_mode must be 'compound', 'branch', or 'entropy'.")
    has_compound_state = any("is_branch_candidate" in timestep for timestep in timesteps)
    if selection_mode == "compound" and has_compound_state:
        return branch_candidate_regions(timesteps), "compound_branch_policy"
    return high_uncertainty_regions(timesteps, entropy_threshold), "entropy_threshold_fallback"


def selected_probe_regions(
    timesteps: Sequence[dict[str, Any]], *, selection_mode: str, entropy_threshold: float, max_gap_timesteps: int
) -> tuple[list[dict[str, Any]], str]:
    """Use severe probe state by default, retaining explicit legacy selection modes."""
    if selection_mode == "probe" and any("is_probe_candidate" in item for item in timesteps):
        return probe_candidate_regions(timesteps, max_gap_timesteps), "compound_probe_policy"
    return selected_ambiguity_regions(
        timesteps,
        selection_mode="branch" if selection_mode == "probe" else selection_mode,
        entropy_threshold=entropy_threshold,
    )


def crop_hypotheses(
    region: dict[str, Any], image_width: int, min_width: int = 24
) -> list[dict[str, int | str]]:
    """Make contextual overlapping views instead of fixed glyph partitions."""
    if image_width <= 0 or min_width <= 0:
        raise ValueError("Image and minimum crop widths must be positive.")
    left = int(region["x_start"])
    right = int(region["x_end"])
    span = max(min_width, right - left)
    center = (left + right) / 2
    definitions = [
        ("narrow", 0.35, 0.0),
        ("medium", 0.8, 0.0),
        ("wide", 1.5, 0.0),
        ("left_shifted", 0.8, -0.45),
        ("right_shifted", 0.8, 0.45),
    ]
    candidates: list[dict[str, int | str]] = []
    seen: set[tuple[int, int]] = set()
    for name, context, shift in definitions:
        half_width = span * (0.5 + context)
        shifted_center = center + shift * span
        x_start = max(0, round(shifted_center - half_width))
        x_end = min(image_width, round(shifted_center + half_width))
        if x_end <= x_start:
            continue
        bounds = (x_start, x_end)
        if bounds in seen:
            continue
        seen.add(bounds)
        candidates.append({"hypothesis": name, "x_start": x_start, "x_end": x_end})
    return candidates


def descriptive_view_agreement(symbols: Sequence[str]) -> dict[str, Any]:
    """Describe repeated dominant observations without treating views as independent."""
    counts = Counter(symbols)
    return {
        "observation_count": len(symbols),
        "dominant_symbol_counts": [
            {"symbol": symbol, "view_count": count}
            for symbol, count in counts.most_common()
        ],
        "interpretation": "Descriptive correlated multi-view observations only; values are not probability fusion.",
    }