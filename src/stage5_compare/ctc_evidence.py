"""Pure utilities for preserving CTC visual-model posterior evidence."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class CoordinateMap:
    """Approximate horizontal mapping from CTC columns to source pixels."""

    original_width: int
    original_height: int
    recognizer_width: int
    recognizer_height: int
    valid_width: int
    timestep_count: int

    @property
    def valid_ratio(self) -> float:
        return self.valid_width / self.recognizer_width

    def timestep_bounds(self, timestep: int) -> tuple[int, int, int]:
        """Return approximate source bounds for a CTC cell containing source pixels."""
        geometry = self.timestep_geometry(timestep)
        if geometry["maps_to_padding"]:
            raise ValueError(f"Timestep {timestep} maps only to recognizer right padding.")
        return (
            int(geometry["x_start_estimate"]),
            int(geometry["x_end_estimate"]),
            int(geometry["x_center_estimate"]),
        )

    def timestep_geometry(self, timestep: int) -> dict[str, int | float | bool | None]:
        """Map one CTC cell through recognizer padding to approximate source pixels."""
        if not 0 <= timestep < self.timestep_count:
            raise ValueError(f"Timestep {timestep} is outside the CTC sequence.")
        recognizer_start = math.floor(timestep * self.recognizer_width / self.timestep_count)
        recognizer_end = math.ceil((timestep + 1) * self.recognizer_width / self.timestep_count)
        recognizer_end = max(recognizer_start, recognizer_end)
        valid_start = max(0, min(self.valid_width, recognizer_start))
        valid_end = max(valid_start, min(self.valid_width, recognizer_end))
        overlap_width = valid_end - valid_start
        cell_width = max(1, recognizer_end - recognizer_start)
        maps_to_padding = overlap_width == 0
        if maps_to_padding:
            return {
                "recognizer_x_start_estimate": recognizer_start,
                "recognizer_x_end_estimate": recognizer_end,
                "valid_recognizer_x_start_estimate": valid_start,
                "valid_recognizer_x_end_estimate": valid_end,
                "valid_content_fraction": 0.0,
                "maps_to_padding": True,
                "x_start_estimate": None,
                "x_end_estimate": None,
                "x_center_estimate": None,
            }
        start = math.floor(valid_start * self.original_width / self.valid_width)
        end = math.ceil(valid_end * self.original_width / self.valid_width)
        start = max(0, min(self.original_width, start))
        end = max(start, min(self.original_width, end))
        return {
            "recognizer_x_start_estimate": recognizer_start,
            "recognizer_x_end_estimate": recognizer_end,
            "valid_recognizer_x_start_estimate": valid_start,
            "valid_recognizer_x_end_estimate": valid_end,
            "valid_content_fraction": overlap_width / cell_width,
            "maps_to_padding": False,
            "x_start_estimate": start,
            "x_end_estimate": end,
            "x_center_estimate": round((start + end) / 2),
        }


def source_line_geometry(
    geometry: dict[str, int | float | bool | None], *, crop_x_start: int = 0, scale_factor: float = 1.0
) -> dict[str, float | bool | None]:
    """Undo micro-crop scaling and offset for approximate original-line coordinates."""
    if scale_factor <= 0:
        raise ValueError("scale_factor must be positive.")
    if bool(geometry["maps_to_padding"]):
        return {
            "source_line_x_start_estimate": None,
            "source_line_x_end_estimate": None,
            "source_line_x_center_estimate": None,
            "source_line_maps_to_padding": True,
            "source_line_alignment_is_exact": False,
        }
    start = crop_x_start + float(geometry["x_start_estimate"]) / scale_factor
    end = crop_x_start + float(geometry["x_end_estimate"]) / scale_factor
    return {
        "source_line_x_start_estimate": start,
        "source_line_x_end_estimate": end,
        "source_line_x_center_estimate": (start + end) / 2,
        "source_line_maps_to_padding": False,
        "source_line_alignment_is_exact": False,
    }


@dataclass(frozen=True)
class AmbiguityPolicy:
    """Transparent, independently configurable branch and probe conditions."""

    window_size: int = 5
    entropy_threshold: float | None = 0.67
    top1_probability_threshold: float | None = 0.55
    top1_top2_margin_threshold: float | None = 0.10
    blank_nonblank_gap_threshold: float | None = 0.10
    blank_competition_min_probability: float = 0.20
    existence_near_half_band: float = 0.10
    existence_near_half_count_threshold: int | None = 3
    existence_oscillation_count_threshold: int | None = 2
    identity_min_existence: float = 0.60
    competitive_cross_support_threshold: float | None = 0.20
    competitive_switch_count_threshold: int | None = 1
    competitive_reversal_count_threshold: int | None = 1
    probe_top1_probability_threshold: float | None = 0.35
    probe_top1_top2_margin_threshold: float | None = 0.04
    probe_blank_nonblank_gap_threshold: float | None = 0.05
    probe_blank_competition_min_probability: float = 0.30
    probe_competitive_switch_count_threshold: int | None = 2
    probe_competitive_reversal_count_threshold: int | None = 1
    probe_multiple_branch_reason_count: int | None = 4

    def __post_init__(self) -> None:
        if self.window_size not in {3, 5, 7}:
            raise ValueError("Ambiguity window_size must be one of 3, 5, or 7.")
        for name, value in (
            ("blank_competition_min_probability", self.blank_competition_min_probability),
            ("existence_near_half_band", self.existence_near_half_band),
            ("identity_min_existence", self.identity_min_existence),
            ("probe_blank_competition_min_probability", self.probe_blank_competition_min_probability),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one.")

    def as_dict(self) -> dict[str, int | float | None]:
        return {
            "window_size": self.window_size,
            "entropy_threshold": self.entropy_threshold,
            "top1_probability_threshold": self.top1_probability_threshold,
            "top1_top2_margin_threshold": self.top1_top2_margin_threshold,
            "blank_nonblank_gap_threshold": self.blank_nonblank_gap_threshold,
            "blank_competition_min_probability": self.blank_competition_min_probability,
            "existence_near_half_band": self.existence_near_half_band,
            "existence_near_half_count_threshold": self.existence_near_half_count_threshold,
            "existence_oscillation_count_threshold": self.existence_oscillation_count_threshold,
            "identity_min_existence": self.identity_min_existence,
            "competitive_cross_support_threshold": self.competitive_cross_support_threshold,
            "competitive_switch_count_threshold": self.competitive_switch_count_threshold,
            "competitive_reversal_count_threshold": self.competitive_reversal_count_threshold,
            "probe_top1_probability_threshold": self.probe_top1_probability_threshold,
            "probe_top1_top2_margin_threshold": self.probe_top1_top2_margin_threshold,
            "probe_blank_nonblank_gap_threshold": self.probe_blank_nonblank_gap_threshold,
            "probe_blank_competition_min_probability": self.probe_blank_competition_min_probability,
            "probe_competitive_switch_count_threshold": self.probe_competitive_switch_count_threshold,
            "probe_competitive_reversal_count_threshold": self.probe_competitive_reversal_count_threshold,
            "probe_multiple_branch_reason_count": self.probe_multiple_branch_reason_count,
        }


def stable_softmax(values: Sequence[float]) -> list[float]:
    """Return a numerically stable normalized exponential distribution."""
    if not values:
        raise ValueError("Softmax requires at least one class value.")
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def normalize_ctc_scores(values: Sequence[float]) -> tuple[list[float], str]:
    """Use model probabilities as-is when present, otherwise softmax logits."""
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("CTC values must be a non-empty finite sequence.")
    total = sum(values)
    if all(value >= 0 for value in values) and math.isclose(total, 1.0, abs_tol=1e-4):
        return list(values), "model_posterior"
    return stable_softmax(values), "softmax_from_logits"


def posterior_diagnostics(posterior: Sequence[float], blank_index: int = 0) -> dict[str, float]:
    """Compute posterior diagnostics; none is an accuracy claim."""
    if not posterior or not 0 <= blank_index < len(posterior):
        raise ValueError("Posterior and blank index are invalid.")
    ordered = sorted(posterior, reverse=True)
    nonblank = [value for index, value in enumerate(posterior) if index != blank_index]
    best_nonblank = max(nonblank) if nonblank else 0.0
    blank_probability = posterior[blank_index]
    raw_entropy = -sum(value * math.log(value) for value in posterior if value > 0)
    maximum_entropy = math.log(len(posterior)) if len(posterior) > 1 else 1.0
    return {
        "blank_probability": blank_probability,
        "max_probability": ordered[0],
        "top1_probability": ordered[0],
        "top1_top2_margin": ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0],
        "existence_probability": 1.0 - blank_probability,
        "best_nonblank_probability": best_nonblank,
        "blank_nonblank_gap": abs(blank_probability - best_nonblank),
        "raw_entropy": raw_entropy,
        "normalized_entropy": raw_entropy / maximum_entropy,
    }


def nonblank_identity_distribution(
    posterior: Sequence[float], blank_index: int = 0
) -> list[float]:
    """Return Q(c)=P(c)/(1-P(blank)) with blank removed from the support."""
    if not posterior or not 0 <= blank_index < len(posterior):
        raise ValueError("Posterior and blank index are invalid.")
    existence = 1.0 - posterior[blank_index]
    if existence <= 1e-12:
        return [0.0 for index in range(len(posterior)) if index != blank_index]
    return [value / existence for index, value in enumerate(posterior) if index != blank_index]


def jensen_shannon_divergence(left: Sequence[float], right: Sequence[float]) -> float:
    """Return base-2 Jensen-Shannon divergence, bounded in [0, 1]."""
    if len(left) != len(right) or not left:
        raise ValueError("Jensen-Shannon divergence requires equal non-empty distributions.")
    if any(value < 0 for value in [*left, *right]):
        raise ValueError("Jensen-Shannon divergence requires non-negative values.")
    left_total = sum(left)
    right_total = sum(right)
    if left_total <= 0 or right_total <= 0:
        return 0.0
    normalized_left = [value / left_total for value in left]
    normalized_right = [value / right_total for value in right]
    midpoint = [(first + second) / 2 for first, second in zip(normalized_left, normalized_right)]

    def kl_divergence(distribution: Sequence[float]) -> float:
        return sum(
            value * math.log2(value / midpoint[index])
            for index, value in enumerate(distribution)
            if value > 0
        )

    return (kl_divergence(normalized_left) + kl_divergence(normalized_right)) / 2


def _reversal_count(values: Sequence[float], tolerance: float = 1e-9) -> int:
    signs: list[int] = []
    for left, right in zip(values, values[1:]):
        difference = right - left
        if abs(difference) <= tolerance:
            continue
        sign = 1 if difference > 0 else -1
        if signs and sign != signs[-1]:
            signs.append(sign)
        elif not signs:
            signs.append(sign)
    return max(0, len(signs) - 1)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def competitive_identity_switches(
    identities: Sequence[Sequence[float]],
    existence: Sequence[float],
    nonblank_top1: Sequence[int],
    *,
    blank_index: int,
    minimum_existence: float,
    cross_support_threshold: float | None,
) -> list[dict[str, Any]]:
    """Describe adjacent identity changes without mistaking clean progression for doubt."""
    nonblank_indices = [index for index in range(len(identities[0]) + 1) if index != blank_index]
    positions = {class_index: position for position, class_index in enumerate(nonblank_indices)}
    transitions: list[dict[str, Any]] = []
    for timestep, (before, after) in enumerate(zip(identities, identities[1:])):
        outgoing = nonblank_top1[timestep]
        incoming = nonblank_top1[timestep + 1]
        changed = outgoing != incoming
        outgoing_position = positions[outgoing]
        incoming_position = positions[incoming]
        outgoing_before = before[outgoing_position]
        incoming_before = before[incoming_position]
        outgoing_after = after[outgoing_position]
        incoming_after = after[incoming_position]
        cross_support = min(incoming_before, outgoing_after)
        competitive = bool(
            changed
            and cross_support_threshold is not None
            and min(existence[timestep], existence[timestep + 1]) >= minimum_existence
            and cross_support >= cross_support_threshold
        )
        transitions.append(
            {
                "from_timestep": timestep,
                "to_timestep": timestep + 1,
                "outgoing_class_index": outgoing,
                "incoming_class_index": incoming,
                "nonblank_top1_changed": changed,
                "outgoing_symbol_probability_before_switch": outgoing_before,
                "incoming_symbol_probability_before_switch": incoming_before,
                "outgoing_symbol_probability_after_switch": outgoing_after,
                "incoming_symbol_probability_after_switch": incoming_after,
                "pair_competition_floor": min(
                    outgoing_before, incoming_before, outgoing_after, incoming_after
                ),
                "cross_support": cross_support,
                "competitive_identity_switch": competitive,
            }
        )
    return transitions


def ambiguity_states(
    posteriors: Sequence[Sequence[float]],
    *,
    blank_index: int = 0,
    policy: AmbiguityPolicy | None = None,
) -> list[dict[str, Any]]:
    """Describe posterior ambiguity without treating CTC timesteps as glyphs."""
    if not posteriors:
        return []
    if any(len(posterior) != len(posteriors[0]) for posterior in posteriors):
        raise ValueError("All CTC posterior rows must have the same vocabulary size.")
    active_policy = policy or AmbiguityPolicy()
    diagnostics = [posterior_diagnostics(posterior, blank_index) for posterior in posteriors]
    existence = [item["existence_probability"] for item in diagnostics]
    identities = [nonblank_identity_distribution(posterior, blank_index) for posterior in posteriors]
    nonblank_top1 = [
        max((index for index in range(len(posterior)) if index != blank_index), key=posterior.__getitem__)
        for posterior in posteriors
    ]
    identity_js = [
        jensen_shannon_divergence(identities[index], identities[index + 1])
        for index in range(len(posteriors) - 1)
    ]
    weighted_identity_js = [
        min(existence[index], existence[index + 1]) * value
        for index, value in enumerate(identity_js)
    ]
    transitions = competitive_identity_switches(
        identities,
        existence,
        nonblank_top1,
        blank_index=blank_index,
        minimum_existence=active_policy.identity_min_existence,
        cross_support_threshold=active_policy.competitive_cross_support_threshold,
    )
    competitive_reversals = [False for _ in posteriors]
    for index in range(1, len(posteriors) - 1):
        competitive_reversals[index] = bool(
            nonblank_top1[index - 1] == nonblank_top1[index + 1] != nonblank_top1[index]
            and transitions[index - 1]["competitive_identity_switch"]
            and transitions[index]["competitive_identity_switch"]
        )
    states: list[dict[str, Any]] = []
    radius = active_policy.window_size // 2
    for index, base in enumerate(diagnostics):
        start = max(0, index - radius)
        end = min(len(posteriors), index + radius + 1)
        window_existence = existence[start:end]
        window_js = identity_js[start : max(start, end - 1)]
        window_weighted_js = weighted_identity_js[start : max(start, end - 1)]
        window_transitions = transitions[start : max(start, end - 1)]
        window_classes = nonblank_top1[start:end]
        eligible = [value >= active_policy.identity_min_existence for value in window_existence]
        flip_count = sum(
            first != second and first_eligible and second_eligible
            for first, second, first_eligible, second_eligible in zip(
                window_classes, window_classes[1:], eligible, eligible[1:]
            )
        )
        competitive_switch_count = sum(
            bool(transition["competitive_identity_switch"])
            for transition in window_transitions
        )
        competitive_reversal_count = sum(competitive_reversals[start:end])
        local_instability = {
            "window_size": active_policy.window_size,
            "existence": {
                "mean": _mean(window_existence),
                "min": min(window_existence),
                "max": max(window_existence),
                "range": max(window_existence) - min(window_existence),
                "transition_count": sum(
                    (left - 0.5) * (right - 0.5) < 0
                    for left, right in zip(window_existence, window_existence[1:])
                ),
                "near_half_count": sum(
                    abs(value - 0.5) <= active_policy.existence_near_half_band
                    for value in window_existence
                ),
                "oscillation_count": _reversal_count(window_existence, tolerance=0.01),
            },
            "identity": {
                "js_mean": _mean(window_js),
                "js_max": max(window_js, default=0.0),
                "weighted_js_mean": _mean(window_weighted_js),
                "weighted_js_max": max(window_weighted_js, default=0.0),
                "nonblank_top1_flip_count": flip_count,
                "identity_reversal_count": sum(
                    first == third != second and first_eligible and second_eligible and third_eligible
                    for first, second, third, first_eligible, second_eligible, third_eligible in zip(
                        window_classes, window_classes[1:], window_classes[2:], eligible, eligible[1:], eligible[2:]
                    )
                ),
                "competitive_identity_switch_count": competitive_switch_count,
                "competitive_identity_reversal_count": competitive_reversal_count,
                "adjacent_transitions": window_transitions,
            },
        }
        reasons: list[str] = []
        if active_policy.entropy_threshold is not None and base["normalized_entropy"] >= active_policy.entropy_threshold:
            reasons.append("high_normalized_entropy")
        if active_policy.top1_probability_threshold is not None and base["top1_probability"] <= active_policy.top1_probability_threshold:
            reasons.append("weak_top1_probability")
        if active_policy.top1_top2_margin_threshold is not None and base["top1_top2_margin"] <= active_policy.top1_top2_margin_threshold:
            reasons.append("small_top1_top2_margin")
        if (
            active_policy.blank_nonblank_gap_threshold is not None
            and base["blank_nonblank_gap"] <= active_policy.blank_nonblank_gap_threshold
            and base["blank_probability"] >= active_policy.blank_competition_min_probability
            and base["best_nonblank_probability"] >= active_policy.blank_competition_min_probability
        ):
            reasons.append("blank_nonblank_competition")
        existence_local = local_instability["existence"]
        if (
            active_policy.existence_near_half_count_threshold is not None
            and active_policy.existence_oscillation_count_threshold is not None
            and existence_local["near_half_count"] >= active_policy.existence_near_half_count_threshold
            and existence_local["oscillation_count"] >= active_policy.existence_oscillation_count_threshold
        ):
            reasons.append("unstable_symbol_existence")
        identity_local = local_instability["identity"]
        if (
            active_policy.competitive_switch_count_threshold is not None
            and identity_local["competitive_identity_switch_count"]
            >= active_policy.competitive_switch_count_threshold
        ):
            reasons.append("competitive_identity_switch")
        if (
            active_policy.competitive_reversal_count_threshold is not None
            and identity_local["competitive_identity_reversal_count"]
            >= active_policy.competitive_reversal_count_threshold
        ):
            reasons.append("competitive_identity_reversal")
        probe_reasons: list[str] = []
        if (
            active_policy.probe_top1_probability_threshold is not None
            and base["top1_probability"] <= active_policy.probe_top1_probability_threshold
        ):
            probe_reasons.append("very_weak_top1_probability")
        if (
            active_policy.probe_top1_top2_margin_threshold is not None
            and base["top1_top2_margin"] <= active_policy.probe_top1_top2_margin_threshold
        ):
            probe_reasons.append("extremely_small_top1_top2_margin")
        if (
            active_policy.probe_blank_nonblank_gap_threshold is not None
            and base["blank_nonblank_gap"] <= active_policy.probe_blank_nonblank_gap_threshold
            and base["blank_probability"] >= active_policy.probe_blank_competition_min_probability
            and base["best_nonblank_probability"] >= active_policy.probe_blank_competition_min_probability
        ):
            probe_reasons.append("severe_blank_nonblank_competition")
        if "unstable_symbol_existence" in reasons:
            probe_reasons.append("repeated_existence_indecision")
        if (
            active_policy.probe_competitive_switch_count_threshold is not None
            and identity_local["competitive_identity_switch_count"]
            >= active_policy.probe_competitive_switch_count_threshold
        ):
            probe_reasons.append("repeated_competitive_identity_switches")
        if (
            active_policy.probe_competitive_reversal_count_threshold is not None
            and identity_local["competitive_identity_reversal_count"]
            >= active_policy.probe_competitive_reversal_count_threshold
        ):
            probe_reasons.append("competitive_identity_reversal")
        if (
            active_policy.probe_multiple_branch_reason_count is not None
            and len(reasons) >= active_policy.probe_multiple_branch_reason_count
        ):
            probe_reasons.append("multiple_branch_signals")
        states.append(
            {
                **base,
                "local_instability": local_instability,
                "branch_reasons": reasons,
                "is_branch_candidate": bool(reasons),
                "probe_reasons": probe_reasons,
                "is_probe_candidate": bool(probe_reasons),
            }
        )
    return states


def ambiguity_feature_percentiles(
    timesteps: Sequence[dict[str, Any]], percentiles: Sequence[int] = (50, 75, 90, 95, 99)
) -> dict[str, dict[str, float]]:
    """Summarize empirical ambiguity-feature distributions without choosing cutoffs."""
    feature_paths = {
        "normalized_entropy": ("normalized_entropy",),
        "top1_probability": ("top1_probability",),
        "top1_top2_margin": ("top1_top2_margin",),
        "blank_nonblank_gap": ("blank_nonblank_gap",),
        "existence_near_half_count": ("local_instability", "existence", "near_half_count"),
        "existence_oscillation_count": ("local_instability", "existence", "oscillation_count"),
        "weighted_identity_js_mean": ("local_instability", "identity", "weighted_js_mean"),
        "weighted_identity_js_max": ("local_instability", "identity", "weighted_js_max"),
    }

    def lookup(record: dict[str, Any], path: tuple[str, ...]) -> float:
        value: Any = record
        for key in path:
            value = value[key]
        return float(value)

    def percentile(values: Sequence[float], requested: int) -> float:
        if not values:
            return 0.0
        if not 0 <= requested <= 100:
            raise ValueError("Percentiles must be between zero and 100.")
        ordered = sorted(values)
        position = (len(ordered) - 1) * requested / 100
        lower = math.floor(position)
        upper = math.ceil(position)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {
        name: {str(requested): percentile([lookup(item, path) for item in timesteps], requested) for requested in percentiles}
        for name, path in feature_paths.items()
    }


def retained_candidates(
    posterior: Sequence[float],
    character_list: Sequence[str],
    *,
    top_k: int | None,
    probability_mass: float | None,
    max_candidates: int,
    blank_index: int = 0,
) -> list[dict[str, int | float | str]]:
    """Retain CTC classes by rank and/or cumulative model posterior mass."""
    if len(posterior) != len(character_list):
        raise ValueError("Posterior length must match the character dictionary.")
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive.")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive when supplied.")
    if probability_mass is not None and not 0 < probability_mass <= 1:
        raise ValueError("probability_mass must be in (0, 1].")

    ranked = sorted(range(len(posterior)), key=posterior.__getitem__, reverse=True)
    limit = min(max_candidates, top_k) if top_k is not None else max_candidates
    selected: list[int] = []
    cumulative = 0.0
    for class_index in ranked:
        if len(selected) >= limit:
            break
        selected.append(class_index)
        cumulative += posterior[class_index]
        if probability_mass is not None and cumulative >= probability_mass:
            break
        if probability_mass is None and top_k is not None and len(selected) >= top_k:
            break
    if probability_mass is None and top_k is None:
        selected = selected[:max_candidates]
    if blank_index not in selected:
        selected.append(blank_index)
    selected.sort(key=posterior.__getitem__, reverse=True)
    return [
        {
            "symbol": character_list[class_index],
            "class_index": class_index,
            "model_posterior": posterior[class_index],
        }
        for class_index in selected
    ]


def ctc_collapse(class_indices: Iterable[int], blank_index: int = 0) -> list[int]:
    """Apply standard CTC repeat and blank collapse to class indices."""
    collapsed: list[int] = []
    previous: int | None = None
    for class_index in class_indices:
        if class_index != blank_index and class_index != previous:
            collapsed.append(class_index)
        previous = class_index
    return collapsed


def ctc_regions(
    class_indices: Sequence[int],
    timestep_records: Sequence[dict[str, object]],
    character_list: Sequence[str],
    *,
    blank_index: int = 0,
) -> list[dict[str, object]]:
    """Group contiguous non-blank argmax emissions without deleting timesteps."""
    if len(class_indices) != len(timestep_records):
        raise ValueError("Every CTC class index requires a timestep record.")
    regions: list[dict[str, object]] = []
    start: int | None = None
    current: int | None = None

    def append_region(region_start: int, region_end: int, symbol_index: int) -> None:
        first = timestep_records[region_start]
        last = timestep_records[region_end]
        alternatives: list[str] = []
        for record in timestep_records[region_start : region_end + 1]:
            for candidate in record["candidates"]:  # type: ignore[index]
                symbol = str(candidate["symbol"])
                if symbol not in alternatives:
                    alternatives.append(symbol)
        regions.append(
            {
                "region_index": len(regions),
                "timestep_start": region_start,
                "timestep_end": region_end,
                "x_start_estimate": first["x_start_estimate"],
                "x_end_estimate": last["x_end_estimate"],
                "decoded_symbol": character_list[symbol_index],
                "alternative_symbols": alternatives,
            }
        )

    for timestep, class_index in enumerate(class_indices):
        if class_index == blank_index:
            if start is not None and current is not None:
                append_region(start, timestep - 1, current)
            start = current = None
            continue
        if current == class_index:
            continue
        if start is not None and current is not None:
            append_region(start, timestep - 1, current)
        start = timestep
        current = class_index
    if start is not None and current is not None:
        append_region(start, len(class_indices) - 1, current)
    return regions


def uncertainty_label(normalized_entropy: float) -> str:
    if normalized_entropy < 1 / 3:
        return "low_visual_uncertainty"
    if normalized_entropy < 2 / 3:
        return "moderate_visual_uncertainty"
    return "high_visual_uncertainty"