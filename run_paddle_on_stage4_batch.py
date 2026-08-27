from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
from paddleocr import PaddleOCR

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_compare.selection import normalize_text, safe_line_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy Adaptive Stage 4 line crops locally and run PaddleOCR over "
            "the complete batch with one persistent OCR model."
        )
    )
    parser.add_argument(
        "--stage4-batch",
        required=True,
        type=Path,
        help="External Adaptive Stage 4 batch folder containing page_###/run/L4.",
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--lang", default="hi")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Process at most this many pages; use one for a smoke test.",
    )
    return parser.parse_args()


def normalize_result(raw_result: object) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    if not isinstance(raw_result, list):
        return entries

    for page in raw_result:
        if not hasattr(page, "get"):
            continue
        for box, text, confidence in zip(
            page.get("dt_polys", []),
            page.get("rec_texts", []),
            page.get("rec_scores", []),
        ):
            entries.append(
                {
                    "box": box.tolist() if hasattr(box, "tolist") else box,
                    "text": str(text),
                    "confidence": float(confidence),
                }
            )
    return entries


def copy_page_input(source_l4: Path, destination_l4: Path) -> dict[str, Any]:
    manifest_path = source_l4 / "line_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Stage 4 manifest not found: {manifest_path}")
    if destination_l4.exists():
        shutil.rmtree(destination_l4)
    destination_l4.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_l4, destination_l4)
    return json.loads((destination_l4 / "line_manifest.json").read_text(encoding="utf-8"))


def recognize_line(ocr: PaddleOCR, crop_path: Path, output_path: Path) -> dict[str, Any]:
    image = cv2.imread(str(crop_path))
    if image is None:
        raise FileNotFoundError(f"Stage 4 line crop not found: {crop_path}")

    raw_entries = normalize_result(ocr.predict(image))
    text_entries = [entry for entry in raw_entries if normalize_text(str(entry["text"]))]
    text = normalize_text(" ".join(str(entry["text"]) for entry in text_entries))
    confidences = [float(entry["confidence"]) for entry in text_entries]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(raw_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "text": text,
        "mean_confidence": (
            round(sum(confidences) / len(confidences), 4) if confidences else None
        ),
        "raw_entry_count": len(raw_entries),
        "text_entry_count": len(text_entries),
    }


def main() -> None:
    args = parse_args()
    stage4_batch = args.stage4_batch.resolve()
    source_pages = sorted(stage4_batch.glob("page_*/run/L4"))
    if not source_pages:
        raise FileNotFoundError(
            "No Stage 4 page folders found. Expected page_###/run/L4 below: "
            f"{stage4_batch}"
        )
    if args.max_pages is not None:
        source_pages = source_pages[: max(0, args.max_pages)]

    run_dir = PROJECT_ROOT / "comparison_runs" / args.run_name
    output: dict[str, Any] = {
        "source_stage4_batch": str(stage4_batch),
        "ocr_engine": "PaddleOCR",
        "language": args.lang,
        "started_at_epoch": time.time(),
        "pages": [],
    }
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang=args.lang,
    )

    for page_index, source_l4 in enumerate(source_pages, start=1):
        page_name = source_l4.parents[1].name
        started = time.perf_counter()
        local_l4 = run_dir / "inputs" / page_name / "L4"
        manifest = copy_page_input(source_l4, local_l4)
        page_lines: list[dict[str, Any]] = []
        for line in sorted(manifest["lines"], key=lambda item: int(item["reading_order"])):
            line_id = safe_line_id(str(line["line_id"]))
            crop_path = local_l4 / "lines" / f"{line_id}.png"
            entries_path = run_dir / "paddle" / page_name / "lines" / line_id / "ocr.json"
            recognition = recognize_line(ocr, crop_path, entries_path)
            page_lines.append(
                {
                    "line_id": line_id,
                    "reading_order": int(line["reading_order"]),
                    "source_crop": str(crop_path.relative_to(run_dir)),
                    "entries_path": str(entries_path.relative_to(run_dir)),
                    **recognition,
                }
            )

        page_result = {
            "page": page_name,
            "line_count": len(page_lines),
            "nonblank_line_count": sum(bool(line["text"]) for line in page_lines),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "lines": page_lines,
        }
        output["pages"].append(page_result)
        print(
            f"[{page_index}/{len(source_pages)}] {page_name}: "
            f"{page_result['nonblank_line_count']}/{page_result['line_count']} "
            f"nonblank lines, {page_result['elapsed_seconds']:.1f}s"
        )

    pages = output["pages"]
    output["completed_at_epoch"] = time.time()
    output["page_count"] = len(pages)
    output["line_count"] = sum(page["line_count"] for page in pages)
    output["nonblank_line_count"] = sum(page["nonblank_line_count"] for page in pages)
    manifest_path = run_dir / "paddle" / "paddle_batch_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "page_count": output["page_count"],
                "line_count": output["line_count"],
                "nonblank_line_count": output["nonblank_line_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()