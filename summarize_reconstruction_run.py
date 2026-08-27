from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize a deterministic Stage 5 reconstruction run."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--input-manifest", required=True, type=Path)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def page_summary(run_dir: Path, page: dict[str, Any]) -> dict[str, Any]:
    page_name = str(page["page"])
    page_dir = run_dir / page_name
    token = load_json(page_dir / "token_graph" / "summary.json")
    probe = load_json(page_dir / "parser_probe" / "summary.json")
    context = load_json(page_dir / "contextual_graph" / "summary.json")
    lines = load_json(page_dir / "token_graph" / "reconstructed_lines.json")
    if not isinstance(lines, list) or len(lines) != int(page["line_count"]):
        raise ValueError(f"{page_name} does not have one reconstructed result per input line.")
    return {
        "page": page_name,
        "line_count": int(page["line_count"]),
        "nonblank_line_count": int(page["nonblank_line_count"]),
        "observed_tokens": int(token["observed_tokens"]),
        "tokens_with_lexicon_candidates": int(token["tokens_with_candidates"]),
        "high_confidence_replacements": int(token["high_confidence_replacements"]),
        "akshara_reconstructed_segments": int(token["akshara_reconstructed_segments"]),
        "probed_tokens": int(probe["token_probe_count"]),
        "sandhi_hits": int(probe["sandhi_hits"]),
        "morphology_hits": int(probe["tag_hits"]),
        "dp_split_hits": int(probe["dp_hits"]),
        "sandhi_timeouts": int(probe.get("timed_out_sandhi", 0)),
        "tags_timeouts": int(probe.get("timed_out_tags", 0)),
        "contextual_candidates": int(context["contextual_candidate_count"]),
        "best_token_suggestions": int(context["best_candidate_count"]),
        "reconstructed_line_count": len(lines),
    }


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    input_manifest = load_json(args.input_manifest.resolve())
    pages = input_manifest.get("pages", [])
    if not isinstance(pages, list):
        raise ValueError("Input manifest has no valid pages list.")
    summaries = [page_summary(run_dir, page) for page in pages if isinstance(page, dict)]
    totals = {
        key: sum(int(page[key]) for page in summaries)
        for key in (
            "line_count", "nonblank_line_count", "observed_tokens", "tokens_with_lexicon_candidates",
            "high_confidence_replacements", "akshara_reconstructed_segments", "probed_tokens",
            "sandhi_hits", "morphology_hits", "dp_split_hits", "sandhi_timeouts", "tags_timeouts",
            "contextual_candidates", "best_token_suggestions", "reconstructed_line_count",
        )
    }
    report = {
        "method": "deterministic Sanskrit reconstruction; no LLM calls",
        "source_input_manifest": str(args.input_manifest.resolve()),
        "page_count": len(summaries),
        "pages": summaries,
        "totals": totals,
        "review_policy": "All reconstruction candidates are provisional evidence; no generated reading is accepted automatically.",
    }
    output_path = run_dir / "reconstruction_run_manifest.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()