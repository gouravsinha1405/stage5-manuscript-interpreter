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
ROW_FILL = PatternFill("solid", fgColor="FFF2CC")
ERROR_FILL = PatternFill("solid", fgColor="F4CCCC")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export full-manuscript same-line Adaptive HTR versus PaddleOCR comparison."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def add_crop_image(sheet, row_index: int, crop_path: Path) -> None:
    image = ExcelImage(str(crop_path))
    scale = min(340 / image.width, 90 / image.height, 1.0)
    image.width = int(image.width * scale)
    image.height = int(image.height * scale)
    sheet.add_image(image, f"D{row_index}")
    sheet.row_dimensions[row_index].height = max(68, image.height * 0.75)


def write_page_sheet(
    workbook: Workbook,
    page: dict[str, Any],
    adaptive_page: dict[str, Any],
    run_dir: Path,
) -> None:
    sheet = workbook.create_sheet(page["page"])
    adaptive_by_line = {line["line_id"]: line for line in adaptive_page["lines"]}
    headers = [
        "Reading Order", "Line ID", "Open Segment", "Segment Image",
        "Adaptive HTR Reading", "Adaptive Top Score", "Adaptive Runtime (ms)",
        "Adaptive Status", "PaddleOCR Reading", "Paddle Mean Confidence",
        "Paddle Text Entries", "Paddle Raw Entries", "Review Status",
    ]
    widths = [14, 14, 14, 50, 62, 20, 22, 18, 62, 24, 21, 20, 20]
    for column_index, (header, width) in enumerate(zip(headers, widths), start=1):
        cell = sheet.cell(row=1, column=column_index, value=header)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        sheet.column_dimensions[get_column_letter(column_index)].width = width
    sheet.row_dimensions[1].height = 34
    sheet.freeze_panes = "E2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(page['lines']) + 1}"

    for row_index, paddle_line in enumerate(
        sorted(page["lines"], key=lambda item: int(item["reading_order"])), start=2
    ):
        adaptive_line = adaptive_by_line.get(paddle_line["line_id"], {})
        crop_path = run_dir / str(paddle_line["source_crop"])
        adaptive_text = str(adaptive_line.get("raw_text") or "")
        paddle_text = str(paddle_line.get("text") or "")
        review_status = "Review: disagreeing or missing output"
        values = [
            paddle_line["reading_order"], paddle_line["line_id"], "Open crop", None,
            adaptive_text, adaptive_line.get("top_relative_score"), adaptive_line.get("runtime_ms"),
            adaptive_line.get("status", "missing"), paddle_text, paddle_line.get("mean_confidence"),
            paddle_line.get("text_entry_count"), paddle_line.get("raw_entry_count"), review_status,
        ]
        for column_index, value in enumerate(values, start=1):
            sheet.cell(row=row_index, column=column_index, value=value).alignment = Alignment(
                wrap_text=True, vertical="top"
            )
        sheet.cell(row=row_index, column=3).hyperlink = crop_path.as_uri()
        sheet.cell(row=row_index, column=3).style = "Hyperlink"
        for column_index in (6, 7, 10):
            sheet.cell(row=row_index, column=column_index).number_format = "0.0000"
        fill = ERROR_FILL if not adaptive_text or not paddle_text else ROW_FILL
        for column_index in range(1, len(headers) + 1):
            sheet.cell(row=row_index, column=column_index).fill = fill
        add_crop_image(sheet, row_index, crop_path)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    paddle = load_json(run_dir / "paddle" / "paddle_batch_manifest.json")
    adaptive = load_json(run_dir / "adaptive" / "adaptive_batch_manifest.json")
    adaptive_by_page = {page["page"]: page for page in adaptive["pages"]}
    if set(page["page"] for page in paddle["pages"]) != set(adaptive_by_page):
        raise ValueError("Adaptive and Paddle batch manifests do not cover the same pages.")

    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    summary["A1"] = "Stage 5 Full Manuscript: Adaptive HTR vs PaddleOCR"
    summary["A1"].font = Font(bold=True, size=16, color="17365D")
    entries = [
        ("Comparison run", str(run_dir)),
        ("Pages", paddle["page_count"]),
        ("Stage 4 lines", paddle["line_count"]),
        ("Paddle nonblank lines", paddle["nonblank_line_count"]),
        ("Adaptive completed lines", adaptive["completed_line_count"]),
        ("Adaptive provider", adaptive["provider_id"]),
        ("Adaptive model", adaptive["model_id"]),
        ("Review policy", "All outputs are OCR hypotheses; no disagreement is automatically accepted."),
    ]
    for row_index, (label, value) in enumerate(entries, start=3):
        summary.cell(row=row_index, column=1, value=label).font = Font(bold=True)
        summary.cell(row=row_index, column=2, value=value).alignment = Alignment(wrap_text=True, vertical="top")
    summary.column_dimensions["A"].width = 29
    summary.column_dimensions["B"].width = 110

    for page in paddle["pages"]:
        write_page_sheet(workbook, page, adaptive_by_page[page["page"]], run_dir)

    output_path = (args.output or run_dir / "full_manuscript_side_by_side.xlsx").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    print(f"Saved Excel workbook: {output_path}")


if __name__ == "__main__":
    main()