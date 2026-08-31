"""Log-space CTC prefix beam search that preserves repeats and blank paths."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

import torch


NEG_INF = float("-inf")


def log_add(*values: float) -> float:
    finite = [value for value in values if value != NEG_INF]
    if not finite:
        return NEG_INF
    maximum = max(finite)
    return maximum + math.log(sum(math.exp(value - maximum) for value in finite))


def ctc_viterbi_timestep_spans(posterior: torch.Tensor, class_indices: Sequence[int], blank_index: int = 0) -> list[dict[str, int]]:
    """Recover one best CTC alignment path for a beam hypothesis as provenance, not truth."""
    if not class_indices:
        return []
    labels = [blank_index]
    for index in class_indices:
        labels.extend((index, blank_index))
    timesteps, _ = posterior.shape
    scores = torch.full((timesteps, len(labels)), NEG_INF, dtype=torch.float64)
    backpointers = torch.full((timesteps, len(labels)), -1, dtype=torch.long)
    log_values = torch.log(posterior.clamp_min(1e-12)).detach().cpu().to(torch.float64)
    scores[0, 0] = log_values[0, blank_index]
    if len(labels) > 1:
        scores[0, 1] = log_values[0, labels[1]]
    for timestep in range(1, timesteps):
        for state, label in enumerate(labels):
            previous = [state]
            if state > 0:
                previous.append(state - 1)
            if state > 1 and label != blank_index and label != labels[state - 2]:
                previous.append(state - 2)
            best_previous = max(previous, key=lambda item: float(scores[timestep - 1, item]))
            scores[timestep, state] = scores[timestep - 1, best_previous] + log_values[timestep, label]
            backpointers[timestep, state] = best_previous
    state = len(labels) - 1 if scores[-1, -1] >= scores[-1, -2] else len(labels) - 2
    alignment = [state]
    for timestep in range(timesteps - 1, 0, -1):
        state = int(backpointers[timestep, state])
        alignment.append(state)
    alignment.reverse()
    spans: list[dict[str, int]] = []
    for symbol_position, class_index in enumerate(class_indices):
        label_state = symbol_position * 2 + 1
        support = [timestep for timestep, state in enumerate(alignment) if state == label_state]
        if support:
            spans.append({"symbol_position": symbol_position, "class_index": class_index, "timestep_start": min(support), "timestep_end": max(support)})
    return spans


def ctc_prefix_beam_search(posterior: torch.Tensor, character_list: Sequence[str], *, blank_index: int = 0, beam_width: int = 16, nbest: int = 8, allowed_indices_by_timestep: Sequence[Sequence[int]] | None = None, required_class_index: int | None = None, return_diagnostics: bool = False) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, int]]:
    """Decode full CTC posterior evidence using prefix blank/nonblank bookkeeping."""
    if posterior.ndim != 2 or posterior.shape[1] != len(character_list):
        raise ValueError("posterior must have shape [T, vocab_size] matching character_list.")
    if not 0 <= blank_index < posterior.shape[1] or beam_width < 1 or nbest < 1:
        raise ValueError("Invalid CTC beam parameters.")
    if allowed_indices_by_timestep is not None:
        if len(allowed_indices_by_timestep) != posterior.shape[0]:
            raise ValueError("allowed_indices_by_timestep must have one entry per CTC timestep.")
        allowed = []
        for timestep, indices in enumerate(allowed_indices_by_timestep):
            valid = sorted({int(index) for index in indices})
            if blank_index not in valid:
                raise ValueError(f"CTC blank index must be retained at timestep {timestep}.")
            if any(index < 0 or index >= posterior.shape[1] for index in valid):
                raise ValueError("Allowed CTC symbol index is outside the vocabulary.")
            allowed.append(valid)
    else:
        allowed = [list(range(posterior.shape[1])) for _ in range(posterior.shape[0])]
    if required_class_index is not None and not 0 <= required_class_index < posterior.shape[1]:
        raise ValueError("required_class_index is outside the vocabulary.")
    log_posterior = torch.log(posterior.clamp_min(1e-12)).detach().cpu()
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}
    states_explored = 0
    for timestep in range(log_posterior.shape[0]):
        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}
        def update(prefix: tuple[int, ...], blank_score: float | None = None, nonblank_score: float | None = None) -> None:
            prior_blank, prior_nonblank = next_beams.get(prefix, (NEG_INF, NEG_INF))
            next_beams[prefix] = (
                log_add(prior_blank, blank_score) if blank_score is not None else prior_blank,
                log_add(prior_nonblank, nonblank_score) if nonblank_score is not None else prior_nonblank,
            )
        for prefix, (prefix_blank, prefix_nonblank) in beams.items():
            update(prefix, blank_score=log_add(prefix_blank, prefix_nonblank) + float(log_posterior[timestep, blank_index]))
            for symbol in allowed[timestep]:
                if symbol == blank_index:
                    continue
                symbol_log_probability = float(log_posterior[timestep, symbol])
                if prefix and symbol == prefix[-1]:
                    update(prefix, nonblank_score=prefix_nonblank + symbol_log_probability)
                    update(prefix + (symbol,), nonblank_score=prefix_blank + symbol_log_probability)
                else:
                    update(prefix + (symbol,), nonblank_score=log_add(prefix_blank, prefix_nonblank) + symbol_log_probability)
        states_explored += len(next_beams)
        if required_class_index is None:
            beams = dict(sorted(next_beams.items(), key=lambda item: log_add(*item[1]), reverse=True)[:beam_width])
        else:
            with_required = [(prefix, scores) for prefix, scores in next_beams.items() if required_class_index in prefix]
            without_required = [(prefix, scores) for prefix, scores in next_beams.items() if required_class_index not in prefix]
            kept = sorted(with_required, key=lambda item: log_add(*item[1]), reverse=True)[:beam_width]
            kept.extend(sorted(without_required, key=lambda item: log_add(*item[1]), reverse=True)[:beam_width])
            beams = dict(kept)
    ranked = sorted((item for item in beams.items() if required_class_index is None or required_class_index in item[0]), key=lambda item: log_add(*item[1]), reverse=True)[:nbest]
    results = [
        {"rank": rank, "class_indices": list(prefix), "text": "".join(character_list[index] for index in prefix), "log_score": log_add(blank_score, nonblank_score), "source_posterior": "unspecified", "contributing_timestep_spans": ctc_viterbi_timestep_spans(posterior, prefix, blank_index)}
        for rank, (prefix, (blank_score, nonblank_score)) in enumerate(ranked, start=1)
    ]
    if return_diagnostics:
        return results, {"beam_width": beam_width, "states_explored": states_explored, "mean_allowed_classes_per_timestep": round(sum(len(indices) for indices in allowed) / len(allowed), 6), "max_allowed_classes_per_timestep": max(len(indices) for indices in allowed)}
    return results