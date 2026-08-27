from __future__ import annotations

import re
import unicodedata
from typing import Any


DEVANAGARI_RANGE = range(0x0900, 0x0980)


def normalize_text(text: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def devanagari_ratio(text: str | None) -> float:
    letters = [character for character in normalize_text(text) if character.isalpha()]
    if not letters:
        return 0.0
    return sum(ord(character) in DEVANAGARI_RANGE for character in letters) / len(letters)


def adaptive_evidence(line: dict[str, Any]) -> float:
    """Use Adaptive's native quality indicators without claiming calibration."""
    if line.get("status") != "ok" or not normalize_text(line.get("devanagari_text") or line.get("raw_text")):
        return 0.0

    quality = line.get("quality", {})
    hypotheses = line.get("hypotheses", [])
    top_score = hypotheses[0].get("relative_score") if hypotheses else None
    components = [
        float(top_score) if isinstance(top_score, (int, float)) else 0.5,
        float(quality.get("decoder_stability") or 0.5),
        float(quality.get("script_purity") or 0.0),
    ]
    score = sum(components) / len(components)
    return round(max(0.0, score - 0.08 * len(quality.get("warnings", []))), 4)


def paddle_evidence(line: dict[str, Any]) -> float:
    text = normalize_text(line.get("text"))
    if not text:
        return 0.0
    confidence = line.get("mean_confidence")
    confidence_score = float(confidence) if isinstance(confidence, (int, float)) else 0.0
    return round(0.75 * confidence_score + 0.25 * devanagari_ratio(text), 4)


def choose_candidate(
    adaptive_line: dict[str, Any] | None,
    paddle_line: dict[str, Any] | None,
    review_margin: float = 0.10,
) -> dict[str, Any]:
    adaptive_text = normalize_text(
        (adaptive_line or {}).get("devanagari_text")
        or (adaptive_line or {}).get("raw_text")
    )
    paddle_text = normalize_text((paddle_line or {}).get("text"))
    adaptive_score = adaptive_evidence(adaptive_line or {})
    paddle_score = paddle_evidence(paddle_line or {})
    agreement = bool(adaptive_text and paddle_text and adaptive_text == paddle_text)

    if agreement:
        selected_source = "agreement"
        selected_text = adaptive_text
        review_required = False
    elif adaptive_score == 0.0 and paddle_score == 0.0:
        selected_source = "none"
        selected_text = ""
        review_required = True
    elif adaptive_score >= paddle_score:
        selected_source = "adaptive"
        selected_text = adaptive_text
        review_required = True
    else:
        selected_source = "paddle"
        selected_text = paddle_text
        review_required = True

    return {
        "adaptive_text": adaptive_text,
        "adaptive_evidence": adaptive_score,
        "paddle_text": paddle_text,
        "paddle_evidence": paddle_score,
        "agreement": agreement,
        "selected_source": selected_source,
        "selected_text": selected_text,
        "review_required": review_required,
    }


def safe_line_id(value: str) -> str:
    if not re.fullmatch(r"line_\d+", value):
        raise ValueError(f"Unexpected line id: {value}")
    return value
