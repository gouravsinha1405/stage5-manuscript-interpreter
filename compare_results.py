from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_compare.selection import choose_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Adaptive HTR and PaddleOCR line candidates.")
    parser.add_argument("--run-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    adaptive_path = run_dir / "adaptive" / "run" / "L5" / "htr_manifest.json"
    paddle_path = run_dir / "paddle" / "paddle_manifest.json"
    if not adaptive_path.is_file():
        raise FileNotFoundError(f"Adaptive manifest not found: {adaptive_path}")
    if not paddle_path.is_file():
        raise FileNotFoundError(f"Paddle manifest not found: {paddle_path}")

    adaptive = json.loads(adaptive_path.read_text(encoding="utf-8"))
    paddle = json.loads(paddle_path.read_text(encoding="utf-8"))
    paddle_by_line = {line["line_id"]: line for line in paddle["lines"]}
    comparisons = []
    for line in adaptive["lines"]:
        comparison = choose_candidate(line, paddle_by_line.get(line["line_id"]))
        comparisons.append({"line_id": line["line_id"], "reading_order": line["reading_order"], **comparison})

    comparisons.sort(key=lambda item: item["reading_order"])
    summary = {
        "line_count": len(comparisons),
        "agreement_count": sum(item["agreement"] for item in comparisons),
        "review_required_count": sum(item["review_required"] for item in comparisons),
        "selected_source_counts": {
            source: sum(item["selected_source"] == source for item in comparisons)
            for source in ("agreement", "adaptive", "paddle", "none")
        },
    }
    (run_dir / "comparison.json").write_text(
        json.dumps({"summary": summary, "lines": comparisons}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (run_dir / "selected_transcription.jsonl").open("w", encoding="utf-8") as file:
        for item in comparisons:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
