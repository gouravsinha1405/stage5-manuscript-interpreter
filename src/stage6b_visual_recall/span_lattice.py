"""Source-coordinate akshara DAG and bounded visual word/span hypotheses."""

from __future__ import annotations

from collections import defaultdict
from math import exp
from typing import Any, Iterable


def _source_span(candidate: dict[str, Any], symbol_start: int, symbol_end: int) -> tuple[float, float, int | None, int | None]:
    spans = [item for item in candidate.get("source_timestep_spans", []) if symbol_start <= int(item["symbol_position"]) <= symbol_end]
    fallback_start, fallback_end = float(candidate["source_x_start"]), float(candidate["source_x_end"])
    if not spans:
        return fallback_start, fallback_end, None, None
    timestep_start = min(int(item["source_timestep_start"]) for item in spans)
    timestep_end = max(int(item["source_timestep_end"]) for item in spans)
    all_starts = [int(item["source_timestep_start"]) for item in candidate["source_timestep_spans"]]
    all_ends = [int(item["source_timestep_end"]) for item in candidate["source_timestep_spans"]]
    low, high = min(all_starts), max(all_ends) + 1
    scale = (fallback_end - fallback_start) / max(1, high - low)
    return fallback_start + (timestep_start - low) * scale, fallback_start + (timestep_end + 1 - low) * scale, timestep_start, timestep_end


def _symbol_score(candidate: dict[str, Any], symbol_start: int, symbol_end: int) -> float | None:
    values = [float(item["local_visual_log_score"]) for item in candidate.get("local_symbol_visual_scores", []) if symbol_start <= int(item["symbol_position"]) <= symbol_end]
    return sum(values) / len(values) if values else None


def _role_for_span(start: float, end: float, local_roles: Iterable[dict[str, Any]]) -> tuple[str, float]:
    overlapping = [item for item in local_roles if float(item["source_x_start"]) <= end and float(item["source_x_end"]) >= start]
    if not overlapping:
        return "UNKNOWN", 0.0
    best = max(overlapping, key=lambda item: float(item["role_confidence"]))
    return str(best["local_role"]), float(best["role_confidence"])


def build_source_x_akshara_dag(local_regions: Iterable[dict[str, Any]], local_roles: Iterable[dict[str, Any]], *, line_width: float) -> dict[str, Any]:
    """Create a connected acyclic source-X graph without multiplying correlated view scores."""
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    role_entries = list(local_roles)
    for region in local_regions:
        for candidate in region["candidate_observations"]:
            for akshara in candidate["aksharas"]:
                start, end, timestep_start, timestep_end = _source_span(candidate, int(akshara["symbol_start"]), int(akshara["symbol_end"]))
                role, confidence = _role_for_span(start, end, role_entries)
                edge = {
                    "akshara_text": akshara["akshara_text"],
                    "constituent_symbols": akshara["constituent_symbols"],
                    "composition_rule": akshara["composition_rule"],
                    "is_well_formed": akshara["is_well_formed"],
                    "normalization_notes": akshara["normalization_notes"],
                    "source_x_start": round(start, 3),
                    "source_x_end": round(end, 3),
                    "source_timestep_start": timestep_start,
                    "source_timestep_end": timestep_end,
                    "local_visual_log_score": _symbol_score(candidate, int(akshara["symbol_start"]), int(akshara["symbol_end"])),
                    "view_id": candidate["view_id"],
                    "view_type": candidate["view_type"],
                    "candidate_origin": candidate["origin"],
                    "local_search_id": candidate["local_search_id"],
                    "layout_role": role,
                    "role_confidence": confidence,
                }
                key = (edge["akshara_text"], edge["source_x_start"], edge["source_x_end"], edge["source_timestep_start"], edge["source_timestep_end"], edge["composition_rule"], edge["is_well_formed"])
                grouped[key].append(edge)
    edges: list[dict[str, Any]] = []
    for index, observations in enumerate(grouped.values()):
        first = observations[0]
        views = [{"view_id": item["view_id"], "view_type": item["view_type"], "local_visual_log_score": item["local_visual_log_score"], "candidate_origin": item["candidate_origin"], "local_search_id": item["local_search_id"]} for item in observations]
        scores = [item["local_visual_log_score"] for item in observations if item["local_visual_log_score"] is not None]
        edges.append({"edge_id": f"akshara-{index:05d}", "edge_type": "akshara", "from_x": first["source_x_start"], "to_x": first["source_x_end"], "akshara_text": first["akshara_text"], "constituent_symbols": first["constituent_symbols"], "composition_rule": first["composition_rule"], "is_well_formed": first["is_well_formed"], "normalization_notes": first["normalization_notes"], "source_timestep_start": first["source_timestep_start"], "source_timestep_end": first["source_timestep_end"], "layout_role": first["layout_role"], "role_confidence": first["role_confidence"], "per_view_scores": views, "contributing_views": sorted({item["view_id"] for item in observations}), "agreement_count": len({item["view_id"] for item in observations}), "span_consistency": max(item["source_x_end"] for item in observations) - min(item["source_x_start"] for item in observations) <= 4.0, "raw_local_ctc_score": max((item["local_visual_log_score"] for item in observations if item["view_type"] == "full_line" and item["local_visual_log_score"] is not None), default=None), "tight_line_local_ctc_score": max((item["local_visual_log_score"] for item in observations if item["view_type"] == "tight_line" and item["local_visual_log_score"] is not None), default=None), "window_local_ctc_score": max((item["local_visual_log_score"] for item in observations if item["view_type"] == "window" and item["local_visual_log_score"] is not None), default=None), "multiview_support": len({item["view_id"] for item in observations}), "akshara_structure_score": 1.0 if first["is_well_formed"] else 0.0, "local_visual_score_range": [min(scores), max(scores)] if scores else [None, None]})
    boundaries = sorted({0.0, float(line_width), *(edge["from_x"] for edge in edges), *(edge["to_x"] for edge in edges)})
    nodes = [{"node_id": f"x-{index:05d}", "source_x": value} for index, value in enumerate(boundaries)]
    node_for_x = {node["source_x"]: node["node_id"] for node in nodes}
    for edge in edges:
        edge["from_node_id"] = node_for_x[edge.pop("from_x")]
        edge["to_node_id"] = node_for_x[edge.pop("to_x")]
    continuity = []
    for index, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
        continuity.append({"edge_id": f"continuity-{index:05d}", "edge_type": "source_continuity", "from_node_id": node_for_x[left], "to_node_id": node_for_x[right], "source_x_start": left, "source_x_end": right, "akshara_text": "", "layout_role": "UNKNOWN", "akshara_structure_score": None})
    all_edges = [*edges, *continuity]
    degree = defaultdict(int)
    for edge in all_edges:
        degree[edge["from_node_id"]] += 1
        degree[edge["to_node_id"]] += 1
    boundary_hypotheses = [{"boundary_id": f"boundary-{index:05d}", "source_x": right, "boundary_present": {"visual_evidence": "source_x_gap", "score": min(1.0, (right - left) / max(1.0, line_width * 0.03))}, "boundary_absent": {"visual_evidence": "source_continuity", "score": 1.0}} for index, (left, right) in enumerate(zip(boundaries, boundaries[1:]))]
    return {"nodes": nodes, "edges": all_edges, "akshara_edge_count": len(edges), "continuity_edge_count": len(continuity), "boundary_hypotheses": boundary_hypotheses, "disconnected_node_ids": [node["node_id"] for node in nodes if degree[node["node_id"]] == 0]}


def build_visual_span_candidates(dag: dict[str, Any], *, max_aksharas_per_span: int = 4, max_paths_per_node: int = 24) -> dict[str, Any]:
    """Use bounded DAG expansion for source-continuous visual spans, with no linguistic priors."""
    outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in dag["edges"]:
        outgoing[edge["from_node_id"]].append(edge)
    spans: list[dict[str, Any]] = []
    pruned = 0
    for node in dag["nodes"]:
        active = [([], node["node_id"], 0.0)]
        completed = 0
        while active and completed < max_paths_per_node:
            path, current, score = active.pop(0)
            for edge in outgoing[current]:
                next_path = path if edge["edge_type"] == "source_continuity" else [*path, edge]
                next_score = score + float(edge.get("local_visual_score_range", [0.0, 0.0])[1] or 0.0)
                if edge["edge_type"] != "source_continuity" and next_path:
                    text = "".join(item["akshara_text"] for item in next_path)
                    spans.append({"span_id": f"span-{len(spans):06d}", "text": text, "akshara_sequence": [item["akshara_text"] for item in next_path], "source_x_start": dag_node_x(dag, next_path[0]["from_node_id"]), "source_x_end": dag_node_x(dag, next_path[-1]["to_node_id"]), "source_edge_ids": [item["edge_id"] for item in next_path], "boundary_before": "hypothesis", "boundary_after": "hypothesis", "raw_visual_score": max((item["raw_local_ctc_score"] for item in next_path if item.get("raw_local_ctc_score") is not None), default=None), "window_visual_score": max((item["window_local_ctc_score"] for item in next_path if item.get("window_local_ctc_score") is not None), default=None), "tight_visual_score": max((item["tight_line_local_ctc_score"] for item in next_path if item.get("tight_line_local_ctc_score") is not None), default=None), "multiview_score": sum(item["multiview_support"] for item in next_path) / len(next_path), "akshara_structure_score": sum(float(item["akshara_structure_score"]) for item in next_path) / len(next_path), "layout_role": next_path[0]["layout_role"], "candidate_origin": "source_x_akshara_dag", "line_context_score": None, "page_topic_score": None, "granth_topic_score": None, "morphology_score": None, "derivation_score": None, "sandhi_score": None, "candidate_model_score": None, "final_score": None, "visual_path_log_score": next_score})
                    completed += 1
                if len(next_path) < max_aksharas_per_span:
                    active.append((next_path, edge["to_node_id"], next_score))
                else:
                    pruned += len(outgoing[edge["to_node_id"]])
    return {"span_candidates": spans, "pruning": {"max_aksharas_per_span": max_aksharas_per_span, "max_paths_per_node": max_paths_per_node, "paths_pruned_at_span_limit": pruned}}


def dag_node_x(dag: dict[str, Any], node_id: str) -> float:
    return next(float(node["source_x"]) for node in dag["nodes"] if node["node_id"] == node_id)
