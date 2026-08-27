from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe unmatched Sanskrit OCR tokens while recording parser timeouts instead of aborting."
    )
    parser.add_argument("unmatched_json", type=Path)
    parser.add_argument("--interpreter-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--lexicon", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=20)
    parser.add_argument("--timeout-seconds", type=int, default=8)
    parser.add_argument("--max-dp-candidates", type=int, default=5)
    return parser.parse_args()


def parser_result(command: str, token: str, timeout_seconds: int) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["sanskrit_parser", command, token],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "") if isinstance(exc.stderr, str) else "",
            "timed_out": True,
        }
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "timed_out": False,
    }


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.interpreter_root.resolve()))
    from analyze_sanskrit_token_splits import path_record, span_candidates, top_split_paths
    from build_sanskrit_token_graph import load_lexicon
    from indic_transliteration import sanscript
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
    from probe_unmatched_sanskrit_tokens import has_substantive_analysis

    unmatched = json.loads(args.unmatched_json.read_text(encoding="utf-8"))
    if not isinstance(unmatched, list):
        raise ValueError("Unmatched token file must contain a JSON list.")
    lexicon = load_lexicon(args.lexicon)
    normalizer = IndicNormalizerFactory().get_normalizer("sa")
    probes: list[dict[str, Any]] = []
    for token_record in unmatched[: max(0, args.max_tokens)]:
        if not isinstance(token_record, dict):
            continue
        surface = str(token_record.get("token", "")).strip()
        normalized = normalizer.normalize(surface).strip()
        candidates_by_start = span_candidates(normalized, lexicon, score_threshold=0.72) if normalized else {}
        paths = top_split_paths(
            normalized,
            candidates_by_start,
            top_k=max(1, args.max_dp_candidates),
            skip_penalty=0.55,
            split_penalty=0.08,
        ) if normalized else []
        probes.append(
            {
                "token": surface,
                "count": int(token_record.get("count", 0)),
                "chunk_indices": token_record.get("chunk_indices", []),
                "line_indices": token_record.get("line_indices", []),
                "normalized": normalized,
                "transliterations": {
                    "devanagari": normalized or surface,
                    "slp1": sanscript.transliterate(normalized or surface, sanscript.DEVANAGARI, sanscript.SLP1),
                    "iast": sanscript.transliterate(normalized or surface, sanscript.DEVANAGARI, sanscript.IAST),
                },
                "sandhi": parser_result("sandhi", normalized or surface, args.timeout_seconds),
                "tags": parser_result("tags", normalized or surface, args.timeout_seconds),
                "dp_candidates": [path_record(path) for path in paths],
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_unmatched": str(args.unmatched_json),
        "token_probe_count": len(probes),
        "sandhi_hits": sum(1 for probe in probes if has_substantive_analysis("sandhi", probe["sandhi"])),
        "tag_hits": sum(1 for probe in probes if has_substantive_analysis("tags", probe["tags"])),
        "dp_hits": sum(1 for probe in probes if probe["dp_candidates"]),
        "timed_out_sandhi": sum(1 for probe in probes if probe["sandhi"].get("timed_out")),
        "timed_out_tags": sum(1 for probe in probes if probe["tags"].get("timed_out")),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output_dir / "probe_results.json").write_text(json.dumps(probes, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()