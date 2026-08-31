"""Deterministic Unicode metadata for Paddle's fixed Devanagari vocabulary."""

from __future__ import annotations

from collections import defaultdict
import unicodedata
from typing import Any, Sequence


CATEGORIES = (
    "blank",
    "consonant",
    "independent_vowel",
    "dependent_vowel",
    "virama",
    "nukta",
    "anusvara",
    "candrabindu",
    "visarga",
    "vedic_mark",
    "digit",
    "punctuation",
    "whitespace",
    "latin",
    "other",
)


def classify_symbol(symbol: str, *, is_blank: bool = False) -> dict[str, Any]:
    """Classify one vocabulary item without changing its dictionary order."""
    codepoints = [f"U+{ord(character):04X}" for character in symbol]
    category = "other"
    if is_blank:
        category = "blank"
    elif symbol.isspace():
        category = "whitespace"
    elif len(symbol) == 1:
        codepoint = ord(symbol)
        if 0x0915 <= codepoint <= 0x0939 or codepoint in {0x0958, 0x0959, 0x095A, 0x095B, 0x095C, 0x095D, 0x095E, 0x095F}:
            category = "consonant"
        elif 0x0904 <= codepoint <= 0x0914:
            category = "independent_vowel"
        elif codepoint in {*range(0x093E, 0x094D), 0x0962, 0x0963}:
            category = "dependent_vowel"
        elif codepoint == 0x094D:
            category = "virama"
        elif codepoint == 0x093C:
            category = "nukta"
        elif codepoint == 0x0902:
            category = "anusvara"
        elif codepoint == 0x0901:
            category = "candrabindu"
        elif codepoint == 0x0903:
            category = "visarga"
        elif codepoint == 0x0950 or 0x0951 <= codepoint <= 0x0954 or 0x1CD0 <= codepoint <= 0x1CFF:
            category = "vedic_mark"
        elif 0x0966 <= codepoint <= 0x096F or symbol.isdigit():
            category = "digit"
        elif unicodedata.category(symbol).startswith("P"):
            category = "punctuation"
        elif "LATIN" in unicodedata.name(symbol, ""):
            category = "latin"
    flags = {f"is_{name}": category == name for name in CATEGORIES}
    flags["is_matra"] = category == "dependent_vowel"
    return {"symbol": symbol, "unicode_codepoints": codepoints, "category": category, **flags}


def vocabulary_metadata(character_list: Sequence[str], blank_index: int = 0) -> list[dict[str, Any]]:
    if not 0 <= blank_index < len(character_list):
        raise ValueError("blank_index is outside the vocabulary.")
    return [
        {"class_index": index, **classify_symbol(symbol, is_blank=index == blank_index)}
        for index, symbol in enumerate(character_list)
    ]


def category_index(metadata: Sequence[dict[str, Any]]) -> dict[str, list[int]]:
    result: dict[str, list[int]] = defaultdict(list)
    for item in metadata:
        result[str(item["category"])].append(int(item["class_index"]))
    return dict(result)
