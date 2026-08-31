"""Transparent uncalibrated component schema for future reconstruction candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class EvidenceScore:
    """Inspectable candidate evidence; no component is assumed calibrated by default."""

    raw_visual_score: float | None = None
    refined_visual_score: float | None = None
    window_visual_score: float | None = None
    tight_visual_score: float | None = None
    multiview_score: float | None = None
    akshara_structure_score: float | None = None
    line_context_score: float | None = None
    page_topic_score: float | None = None
    granth_topic_score: float | None = None
    morphology_score: float | None = None
    derivation_score: float | None = None
    sandhi_score: float | None = None
    context_score: float | None = None
    candidate_model_score: float | None = None
    final_score: float | None = None

    def components(self) -> dict[str, float | None]:
        return asdict(self)

    def with_configured_final_score(self, weights: Mapping[str, float]) -> "EvidenceScore":
        """Combine only explicitly supplied experimental weights; unspecified values remain visible."""
        values = self.components()
        total = sum(float(weights.get(name, 0.0)) * float(value) for name, value in values.items() if name != "final_score" and value is not None)
        return EvidenceScore(**{**values, "final_score": total})