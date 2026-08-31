"""Conservative Unicode-order Devanagari akshara composition with no linguistic repair."""

from __future__ import annotations

from typing import Any, Sequence

from .symbol_metadata import classify_symbol


ATTACHING_CATEGORIES = {"dependent_vowel", "anusvara", "candrabindu", "visarga", "vedic_mark"}


def compose_aksharas(symbols: Sequence[str]) -> list[dict[str, Any]]:
    """Segment Unicode sequence hypotheses while preserving malformed pieces unresolved."""
    result: list[dict[str, Any]] = []
    index = 0
    while index < len(symbols):
        symbol = symbols[index]
        category = classify_symbol(symbol)["category"]
        start = index
        if category in {"consonant", "independent_vowel"}:
            index += 1
            if category == "consonant" and index < len(symbols) and classify_symbol(symbols[index])["category"] == "nukta":
                index += 1
            while index + 1 < len(symbols) and classify_symbol(symbols[index])["category"] == "virama" and classify_symbol(symbols[index + 1])["category"] == "consonant":
                index += 2
                if index < len(symbols) and classify_symbol(symbols[index])["category"] == "nukta":
                    index += 1
            while index < len(symbols) and classify_symbol(symbols[index])["category"] in ATTACHING_CATEGORIES:
                index += 1
            pieces = list(symbols[start:index])
            result.append({"akshara_text": "".join(pieces), "constituent_symbols": pieces, "symbol_start": start, "symbol_end": index - 1, "composition_rule": "unicode_consonant_or_vowel_cluster", "is_well_formed": True, "normalization_notes": []})
        elif category == "whitespace":
            result.append({"akshara_text": symbol, "constituent_symbols": [symbol], "symbol_start": index, "symbol_end": index, "composition_rule": "observed_whitespace", "is_well_formed": True, "normalization_notes": []})
            index += 1
        else:
            result.append({"akshara_text": symbol, "constituent_symbols": [symbol], "symbol_start": index, "symbol_end": index, "composition_rule": "unresolved_malformed_or_detached_mark", "is_well_formed": False, "normalization_notes": ["Preserved without repair; this sequence position lacks an attachable base."]})
            index += 1
    return result
