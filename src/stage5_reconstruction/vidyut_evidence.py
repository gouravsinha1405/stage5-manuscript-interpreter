"""Optional structured Vidyut boundary; unavailable grammar evidence never deletes candidates."""

from __future__ import annotations

from typing import Any, Callable


class VidyutEvidenceProvider:
    """Adapter boundary for a later verified Vidyut binding or CLI integration."""

    def __init__(self, analyzer: Callable[[str], dict[str, Any]] | None = None) -> None:
        self.analyzer = analyzer
        self.available = analyzer is not None

    def assess(self, text: str) -> dict[str, Any]:
        if self.analyzer is None:
            return {
                "engine": "vidyut",
                "engine_available": False,
                "lookup_status": "unavailable",
                "surface_form": text,
                "kosha_match": None,
                "analyses": [],
                "derivationally_reconstructible": None,
                "exact_surface_rederived": None,
                "reranking_only": True,
                "candidate_retained": True,
            }
        result = self.analyzer(text)
        return {
            "engine": "vidyut",
            "engine_available": True,
            "lookup_status": "available",
            "surface_form": text,
            "reranking_only": True,
            "candidate_retained": True,
            **result,
        }
