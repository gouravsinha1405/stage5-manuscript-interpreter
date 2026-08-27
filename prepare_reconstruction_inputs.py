from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Stage 4-aligned PaddleOCR output for deterministic Sanskrit reconstruction."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-pages", type=int, default=5)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def detection_segments(run_dir: Path, entries_path: str) -> list[str]:
    payload = load_json(run_dir / entries_path)
    if not isinstance(payload, list):
        return []
    return [
        str(entry.get("text", "")).strip()
        for entry in payload
        if isinstance(entry, dict) and str(entry.get("text", "")).strip()
    ]


def entry_from_line(run_dir: Path, line: dict[str, Any]) -> dict[str, Any]:
    entries_path = str(line.get("entries_path", ""))
    segments = detection_segments(run_dir, entries_path) if entries_path else []
    source_crop = str(line["source_crop"])
    return {
        "text": str(line.get("text", "")),
        "line_index": int(line["reading_order"]),
        "line_id": str(line["line_id"]),
        "line_image": str((run_dir / source_crop).resolve()),
        "source_crop": source_crop,
        "segments": segments,
        "mean_confidence": line.get("mean_confidence"),
        "source": "paddleocr_stage4_crop",
    }


def prepare_pages(run_dir: Path, output_dir: Path, max_pages: int) -> dict[str, Any]:
    paddle_manifest = load_json(run_dir / "paddle" / "paddle_batch_manifest.json")
    pages = paddle_manifest.get("pages", [])
    if not isinstance(pages, list):
        raise ValueError("Paddle batch manifest has no valid pages list.")

    selected_pages = pages[: max(0, max_pages)]
    page_summaries: list[dict[str, Any]] = []
    for page in selected_pages:
        if not isinstance(page, dict):
            continue
        page_name = str(page["page"])
        lines = page.get("lines", [])
        if not isinstance(lines, list):
            raise ValueError(f"{page_name} has no valid lines list.")
        entries = [entry_from_line(run_dir, line) for line in lines if isinstance(line, dict)]
        page_dir = output_dir / page_name
        page_dir.mkdir(parents=True, exist_ok=True)
        chunks = [
            {
                "chunk_index": 1,
                "line_count": len(entries),
                "char_count": sum(len(str(entry["text"])) for entry in entries),
                "bounds": {"x1": 0.0, "y1": 0.0, "x2": 0.0, "y2": 0.0},
                "text": "\n".join(str(entry["text"]) for entry in entries if entry["text"]),
                "entries": entries,
                "phase2_tasks": [
                    "normalize OCR noise",
                    "generate lexicon-backed Sanskrit candidates",
                    "validate candidate morphology and local syntax",
                ],
            }
        ]
        chunks_path = page_dir / "chunks.json"
        chunks_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
        page_summaries.append(
            {
                "page": page_name,
                "line_count": len(entries),
                "nonblank_line_count": sum(1 for entry in entries if entry["text"]),
                "chunks_path": str(chunks_path.relative_to(output_dir)),
            }
        )

    manifest = {
        "source_paddle_manifest": str((run_dir / "paddle" / "paddle_batch_manifest.json").resolve()),
        "page_count": len(page_summaries),
        "line_count": sum(int(page["line_count"]) for page in page_summaries),
        "pages": page_summaries,
    }
    (output_dir / "reconstruction_input_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> None:
    args = parse_args()
    manifest = prepare_pages(args.run_dir.resolve(), args.output_dir.resolve(), args.max_pages)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()