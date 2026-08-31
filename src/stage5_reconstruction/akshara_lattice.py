"""Build akshara and span alternatives with backward links to CTC beam evidence."""

from __future__ import annotations

from typing import Any, Sequence

from .devanagari_akshara import compose_aksharas


def build_akshara_lattice(beams: Sequence[dict[str, Any]], timesteps: Sequence[dict[str, Any]], *, posterior_kind: str) -> list[dict[str, Any]]:
    """Compose every retained beam independently; no beam or segmentation is silently selected."""
    lattice: list[dict[str, Any]] = []
    for beam in beams:
        symbols = list(beam["text"])
        spans = {int(span["symbol_position"]): span for span in beam.get("contributing_timestep_spans", [])}
        for local_index, akshara in enumerate(compose_aksharas(symbols)):
            covered = [spans[position] for position in range(akshara["symbol_start"], akshara["symbol_end"] + 1) if position in spans]
            source_timesteps = [timestep for span in covered for timestep in range(int(span["timestep_start"]), int(span["timestep_end"]) + 1)]
            records = [timesteps[timestep] for timestep in source_timesteps if not timesteps[timestep].get("maps_to_padding", False)]
            lattice.append({
                "candidate_id": f"{posterior_kind}-beam-{beam['rank']}-akshara-{local_index}",
                "akshara_text": akshara["akshara_text"],
                "constituent_symbols": akshara["constituent_symbols"],
                "source_sequence_id": f"{posterior_kind}-beam-{beam['rank']}",
                "source_timestep_start": min(source_timesteps) if source_timesteps else None,
                "source_timestep_end": max(source_timesteps) if source_timesteps else None,
                "source_x_start": records[0]["source_line_x_start_estimate"] if records else None,
                "source_x_end": records[-1]["source_line_x_end_estimate"] if records else None,
                "raw_visual_log_score": beam["log_score"] if posterior_kind == "raw" else None,
                "refined_visual_log_score": beam["log_score"] if posterior_kind == "refined" else None,
                "ambiguity_provenance": [{"timestep": record["timestep"], "branch_reasons": record["branch_reasons"], "probe_reasons": record["probe_reasons"]} for record in records if record["is_branch_candidate"] or record["is_probe_candidate"]],
                "composition_rule": akshara["composition_rule"],
                "is_well_formed": akshara["is_well_formed"],
                "normalization_notes": akshara["normalization_notes"],
            })
    return lattice


def build_span_lattice(aksharas: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve observed-space and no-space spans without assuming OCR spacing is correct."""
    by_sequence: dict[str, list[dict[str, Any]]] = {}
    for candidate in aksharas:
        by_sequence.setdefault(str(candidate["source_sequence_id"]), []).append(candidate)
    spans: list[dict[str, Any]] = []
    for sequence_id, sequence in by_sequence.items():
        observed_groups: list[list[dict[str, Any]]] = []
        active_group: list[dict[str, Any]] = []
        boundary_provenance: list[dict[str, Any]] = []
        for candidate in sequence:
            if candidate["composition_rule"] == "observed_whitespace":
                if active_group:
                    observed_groups.append(active_group)
                    active_group = []
                boundary_provenance.append({"boundary_type": "observed_whitespace", "akshara_candidate_id": candidate["candidate_id"], "source_timestep_start": candidate["source_timestep_start"], "source_timestep_end": candidate["source_timestep_end"], "source_x_start": candidate["source_x_start"], "source_x_end": candidate["source_x_end"]})
            else:
                active_group.append(candidate)
        if active_group:
            observed_groups.append(active_group)
        for group_index, group in enumerate(observed_groups):
            spans.append({"span_id": f"{sequence_id}-observed-{group_index}", "source_sequence_id": sequence_id, "text": "".join(candidate["akshara_text"] for candidate in group), "akshara_candidate_ids": [candidate["candidate_id"] for candidate in group], "boundary_interpretation": "observed_space_segmentation", "boundary_provenance": boundary_provenance, "visual_log_score": next((candidate["raw_visual_log_score"] or candidate["refined_visual_log_score"] for candidate in group), None)})
        visible = [candidate for candidate in sequence if candidate["composition_rule"] != "observed_whitespace"]
        if visible:
            spans.append({"span_id": f"{sequence_id}-no-space", "source_sequence_id": sequence_id, "text": "".join(candidate["akshara_text"] for candidate in visible), "akshara_candidate_ids": [candidate["candidate_id"] for candidate in visible], "boundary_interpretation": "no_space_interpretation", "boundary_provenance": boundary_provenance, "visual_log_score": next((candidate["raw_visual_log_score"] or candidate["refined_visual_log_score"] for candidate in visible), None)})
    return spans