from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.drawing.image import Image as ExcelImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


HEADER_FILL = PatternFill("solid", fgColor="17365D")
HEADER_FONT = Font(color="FFFFFF", bold=True)
PROVISIONAL_FILL = PatternFill("solid", fgColor="FFF2CC")
UNRESOLVED_FILL = PatternFill("solid", fgColor="F4CCCC")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export multi-page Adaptive HTR and PaddleOCR comparisons to Excel."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--reconstruction-run-dir",
        type=Path,
        default=None,
        help="Optional Stage 5 deterministic reconstruction run directory.",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def add_crop_image(sheet, row_index: int, crop_path: Path) -> None:
    image = ExcelImage(str(crop_path))
    scale = min(360 / image.width, 100 / image.height, 1.0)
    image.width = int(image.width * scale)
    image.height = int(image.height * scale)
    sheet.add_image(image, f"E{row_index}")
    sheet.row_dimensions[row_index].height = max(72, image.height * 0.75)


def reconstruction_lines_by_order(
    reconstruction_run_dir: Path | None,
    page_name: str,
) -> dict[int, dict[str, Any]]:
    if reconstruction_run_dir is None:
        return {}
    path = reconstruction_run_dir / page_name / "token_graph" / "reconstructed_lines.json"
    if not path.is_file():
        raise FileNotFoundError(f"Reconstruction lines not found: {path}")
    lines = load_json(path)
    if not isinstance(lines, list):
        raise ValueError(f"Reconstruction lines must be a list: {path}")
    return {
        int(line["line_index"]): line
        for line in lines
        if isinstance(line, dict) and isinstance(line.get("line_index"), int)
    }


def reconstruction_evidence(reconstruction_line: dict[str, Any]) -> tuple[str, str]:
    segments = reconstruction_line.get("segments", [])
    if not isinstance(segments, list):
        return "none", "No reconstruction segment evidence"
    strategies = [
        str(segment.get("strategy", "ocr_fallback"))
        for segment in segments
        if isinstance(segment, dict)
    ]
    counts: dict[str, int] = {}
    for strategy in strategies:
        counts[strategy] = counts.get(strategy, 0) + 1
    summary = "; ".join(f"{strategy}: {count}" for strategy, count in sorted(counts.items()))
    supported = sum(count for strategy, count in counts.items() if strategy != "ocr_fallback")
    evidence = f"{supported}/{len(strategies)} segment(s) have lexicon or akshara evidence"
    return summary or "none", evidence


def write_page_sheet(
    workbook: Workbook,
    run_dir: Path,
    adaptive_page: dict[str, Any],
    paddle_page: dict[str, Any],
    reconstruction_run_dir: Path | None,
) -> dict[str, int]:
    page_name = str(adaptive_page["page"])
    sheet = workbook.create_sheet(f"Page {page_name[-3:]}")
    headers = [
        "Reading Order", "Line ID", "Segment Crop Path", "Open Segment", "Segment Image",
        "Adaptive HTR Reading", "Adaptive Top Score", "Adaptive Sequence Score",
        "Adaptive Runtime (ms)", "Adaptive Status", "PaddleOCR Reading",
        "Paddle Mean Confidence", "Paddle Text Entries", "Reconstruction Reading (Provisional)",
        "Reconstruction Strategy", "Reconstruction Evidence", "Comparison State", "Review Required",
    ]
    widths = [14, 14, 52, 14, 54, 60, 20, 23, 22, 17, 60, 23, 21, 48, 34, 46, 23, 18]
    for column_index, (header, width) in enumerate(zip(headers, widths), start=1):
        cell = sheet.cell(row=1, column=column_index, value=header)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        sheet.column_dimensions[get_column_letter(column_index)].width = width
    sheet.row_dimensions[1].height = 34
    sheet.freeze_panes = "F2"

    paddle_by_line = {line["line_id"]: line for line in paddle_page["lines"]}
    reconstruction_by_order = reconstruction_lines_by_order(reconstruction_run_dir, page_name)
    counts = {"agreements": 0, "provisional": 0, "unresolved": 0}
    for row_index, adaptive_line in enumerate(
        sorted(adaptive_page["lines"], key=lambda line: int(line["reading_order"])),
        start=2,
    ):
        paddle_line = paddle_by_line.get(adaptive_line["line_id"], {})
        reconstruction_line = reconstruction_by_order.get(int(adaptive_line["reading_order"]), {})
        adaptive_text = str(adaptive_line.get("raw_text") or "")
        paddle_text = str(paddle_line.get("text") or "")
        reconstruction_text = str(reconstruction_line.get("reconstructed_text") or "")
        reconstruction_strategy, reconstruction_evidence_text = reconstruction_evidence(reconstruction_line)
        if adaptive_text and paddle_text and adaptive_text == paddle_text:
            state, review, fill = "agreement", "No", PROVISIONAL_FILL
            counts["agreements"] += 1
        elif paddle_text:
            state, review, fill = "paddle provisional", "Yes", PROVISIONAL_FILL
            counts["provisional"] += 1
        elif adaptive_text:
            state, review, fill = "adaptive provisional", "Yes", PROVISIONAL_FILL
            counts["provisional"] += 1
        else:
            state, review, fill = "unresolved", "Yes", UNRESOLVED_FILL
            counts["unresolved"] += 1

        crop_path = run_dir / str(adaptive_line["source_crop"])
        values = [
            adaptive_line["reading_order"], adaptive_line["line_id"], str(crop_path), "Open crop", None,
            adaptive_text, adaptive_line.get("top_relative_score"), adaptive_line.get("top_sequence_score"),
            adaptive_line.get("runtime_ms"), adaptive_line.get("status"), paddle_text,
            paddle_line.get("mean_confidence"), paddle_line.get("text_entry_count"), reconstruction_text,
            reconstruction_strategy, reconstruction_evidence_text, state, review,
        ]
        for column_index, value in enumerate(values, start=1):
            cell = sheet.cell(row=row_index, column=column_index, value=value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.fill = fill
        sheet.cell(row=row_index, column=4).hyperlink = crop_path.as_uri()
        sheet.cell(row=row_index, column=4).style = "Hyperlink"
        for column_index in (7, 8, 9, 12):
            sheet.cell(row=row_index, column=column_index).number_format = "0.0000"
        add_crop_image(sheet, row_index, crop_path)

    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{sheet.max_row}"
    return counts


def export_workbook(
    run_dir: Path,
    output_path: Path,
    reconstruction_run_dir: Path | None = None,
) -> None:
    adaptive = load_json(run_dir / "adaptive" / "adaptive_batch_manifest.json")
    paddle = load_json(run_dir / "paddle" / "paddle_batch_manifest.json")
    paddle_by_page = {page["page"]: page for page in paddle["pages"]}

    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    summary["A1"] = "Stage 5 Adaptive HTR vs PaddleOCR"
    summary["A1"].font = Font(bold=True, size=16, color="17365D")
    entries = [
        ("Adaptive provider", adaptive["provider_id"]),
        ("Adaptive model", adaptive["model_id"]),
        ("Pages compared", len(adaptive["pages"])),
        ("Lines compared", sum(page["line_count"] for page in adaptive["pages"])),
        ("Reconstruction run", str(reconstruction_run_dir) if reconstruction_run_dir else "Not included"),
        ("Review policy", "All non-identical engine outputs remain provisional and review-required."),
    ]
    for row_index, (label, value) in enumerate(entries, start=3):
        summary.cell(row=row_index, column=1, value=label).font = Font(bold=True)
        summary.cell(row=row_index, column=2, value=value)
    summary.column_dimensions["A"].width = 28
    summary.column_dimensions["B"].width = 105

    total = {"agreements": 0, "provisional": 0, "unresolved": 0}
    for adaptive_page in adaptive["pages"]:
        page_name = adaptive_page["page"]
        paddle_page = paddle_by_page.get(page_name)
        if paddle_page is None:
            raise ValueError(f"PaddleOCR page is missing: {page_name}")
        counts = write_page_sheet(
            workbook,
            run_dir,
            adaptive_page,
            paddle_page,
            reconstruction_run_dir,
        )
        for key, value in counts.items():
            total[key] += value
    for row_index, (label, value) in enumerate(
        [
            ("Exact agreements", total["agreements"]),
            ("Provisional candidates", total["provisional"]),
            ("Unresolved candidates", total["unresolved"]),
            ("Review-required candidates", total["provisional"] + total["unresolved"]),
        ],
        start=10,
    ):
        summary.cell(row=row_index, column=1, value=label).font = Font(bold=True)
        summary.cell(row=row_index, column=2, value=value)

    workbook.save(output_path)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    reconstruction_run_dir = args.reconstruction_run_dir.resolve() if args.reconstruction_run_dir else None
    output_path = (args.output or run_dir / "Adaptive_vs_Paddle_Pages_001_to_005.xlsx").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_workbook(run_dir, output_path, reconstruction_run_dir)
    print(f"Saved Excel workbook: {output_path}")


if __name__ == "__main__":
    main()