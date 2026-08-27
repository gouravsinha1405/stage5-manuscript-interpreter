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
REVIEW_FILL = PatternFill("solid", fgColor="FFF2CC")
MISSING_FILL = PatternFill("solid", fgColor="F4CCCC")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export native Adaptive Layer 5 and PaddleOCR readings side by side."
    )
    parser.add_argument("--paddle-run-dir", required=True, type=Path)
    parser.add_argument("--adaptive-artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-pages", type=int, default=5)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON artifact not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def add_image(sheet, row: int, crop_path: Path) -> None:
    image = ExcelImage(str(crop_path))
    scale = min(360 / image.width, 100 / image.height, 1.0)
    image.width = int(image.width * scale)
    image.height = int(image.height * scale)
    sheet.add_image(image, f"E{row}")
    sheet.row_dimensions[row].height = max(72, image.height * 0.75)


def warnings_text(line: dict[str, Any]) -> str:
    quality = line.get("quality", {})
    warnings = quality.get("warnings", []) if isinstance(quality, dict) else []
    return "; ".join(str(warning) for warning in warnings) if isinstance(warnings, list) else ""


def native_lines_by_id(artifacts_dir: Path, page_name: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest = load_json(artifacts_dir / page_name / "L5_provider_B" / "htr_manifest.json")
    lines = manifest.get("lines", [])
    if not isinstance(lines, list):
        raise ValueError(f"Native Adaptive manifest has no lines list for {page_name}")
    return manifest, {
        str(line["line_id"]): line
        for line in lines
        if isinstance(line, dict) and line.get("line_id")
    }


def write_page(
    workbook: Workbook,
    paddle_run_dir: Path,
    artifacts_dir: Path,
    paddle_page: dict[str, Any],
) -> dict[str, int]:
    page_name = str(paddle_page["page"])
    native_manifest, adaptive_by_id = native_lines_by_id(artifacts_dir, page_name)
    sheet = workbook.create_sheet(f"Page {page_name[-3:]}")
    headers = [
        "Reading Order", "Line ID", "Stage 4 Crop Path", "Open Crop", "Segment Image",
        "Adaptive Native L5 Raw Reading", "Adaptive Attempted Devanagari", "Adaptive Status",
        "Adaptive Top Relative Score", "Adaptive Decoder Stability", "Adaptive Script Purity",
        "Adaptive N-best Entropy", "Adaptive Warnings", "Adaptive Review Required",
        "PaddleOCR Reading", "Paddle Mean Confidence", "Paddle Text Entries", "Comparison Status",
    ]
    widths = [14, 14, 52, 14, 54, 66, 55, 16, 25, 25, 23, 23, 65, 24, 66, 23, 21, 25]
    for column, (header, width) in enumerate(zip(headers, widths), start=1):
        cell = sheet.cell(row=1, column=column, value=header)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.row_dimensions[1].height = 38
    sheet.freeze_panes = "F2"

    metrics = native_manifest.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    summary = {
        "lines": 0,
        "adaptive_ok": 0,
        "paddle_nonblank": 0,
        "both_nonblank": 0,
        "adaptive_review_required": 0,
    }
    for row, paddle_line in enumerate(
        sorted(paddle_page.get("lines", []), key=lambda value: int(value["reading_order"])),
        start=2,
    ):
        line_id = str(paddle_line["line_id"])
        adaptive_line = adaptive_by_id.get(line_id)
        if adaptive_line is None:
            raise ValueError(f"Native Adaptive result missing for {page_name}/{line_id}")
        quality = adaptive_line.get("quality", {})
        if not isinstance(quality, dict):
            quality = {}
        crop_path = paddle_run_dir / str(paddle_line["source_crop"])
        adaptive_text = str(adaptive_line.get("raw_text") or "")
        paddle_text = str(paddle_line.get("text") or "")
        adaptive_ok = str(adaptive_line.get("status", "")) == "ok"
        review_required = bool(adaptive_line.get("review_required", False))
        if adaptive_ok and paddle_text:
            state, fill = "both available; manual review required", REVIEW_FILL
        elif adaptive_ok:
            state, fill = "Adaptive only; manual review required", REVIEW_FILL
        elif paddle_text:
            state, fill = "Paddle only; manual review required", REVIEW_FILL
        else:
            state, fill = "no reading; unresolved", MISSING_FILL
        values = [
            paddle_line["reading_order"], line_id, str(crop_path), "Open crop", None,
            adaptive_text, adaptive_line.get("devanagari_text"), adaptive_line.get("status"),
            quality.get("top1_relative_score"), quality.get("decoder_stability"), quality.get("script_purity"),
            quality.get("hypothesis_entropy"), warnings_text(adaptive_line), "Yes" if review_required else "No",
            paddle_text, paddle_line.get("mean_confidence"), paddle_line.get("text_entry_count"), state,
        ]
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row=row, column=column, value=value)
            cell.fill = fill
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        sheet.cell(row=row, column=4).hyperlink = crop_path.as_uri()
        sheet.cell(row=row, column=4).style = "Hyperlink"
        for column in (9, 10, 11, 12, 16):
            sheet.cell(row=row, column=column).number_format = "0.0000"
        add_image(sheet, row, crop_path)
        summary["lines"] += 1
        summary["adaptive_ok"] += int(adaptive_ok)
        summary["paddle_nonblank"] += int(bool(paddle_text))
        summary["both_nonblank"] += int(bool(adaptive_text and paddle_text))
        summary["adaptive_review_required"] += int(review_required)

    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{sheet.max_row}"
    return summary


def export_workbook(
    paddle_run_dir: Path,
    artifacts_dir: Path,
    output_path: Path,
    max_pages: int,
) -> None:
    paddle_manifest = load_json(paddle_run_dir / "paddle" / "paddle_batch_manifest.json")
    pages = paddle_manifest.get("pages", [])
    if not isinstance(pages, list):
        raise ValueError("Paddle manifest has no pages list.")
    selected_pages = pages[: max(0, max_pages)]
    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "Summary"
    summary_sheet["A1"] = "Native Adaptive Stage 5 vs PaddleOCR"
    summary_sheet["A1"].font = Font(bold=True, size=16, color="17365D")
    summary_sheet.column_dimensions["A"].width = 38
    summary_sheet.column_dimensions["B"].width = 105
    details = [
        ("Adaptive execution", "Native layer5_htr via stage5_runtime.run_provider"),
        ("Adaptive provider A", "Unavailable: configured model Piyush3142/trocr-sanskrit-ocr lacks preprocessor_config.json"),
        ("Adaptive provider B", "trocr_vedic_devanagari / yzk/trocr-large-printed-vedic"),
        ("Input", "Same Adaptive Stage 4 line crops used by PaddleOCR"),
        ("Scope", f"First {len(selected_pages)} pages"),
        ("Review policy", "All lines remain manual-review evidence. Adaptive and Paddle are not merged automatically."),
    ]
    for row, (label, value) in enumerate(details, start=3):
        summary_sheet.cell(row=row, column=1, value=label).font = Font(bold=True)
        summary_sheet.cell(row=row, column=2, value=value).alignment = Alignment(wrap_text=True, vertical="top")

    totals = {"lines": 0, "adaptive_ok": 0, "paddle_nonblank": 0, "both_nonblank": 0, "adaptive_review_required": 0}
    for paddle_page in selected_pages:
        if not isinstance(paddle_page, dict):
            continue
        page_summary = write_page(workbook, paddle_run_dir, artifacts_dir, paddle_page)
        for key, value in page_summary.items():
            totals[key] += value
    for row, (label, value) in enumerate(
        [
            ("Aligned line crops", totals["lines"]),
            ("Native Adaptive successful lines", totals["adaptive_ok"]),
            ("Paddle nonblank lines", totals["paddle_nonblank"]),
            ("Both engines nonblank", totals["both_nonblank"]),
            ("Adaptive lines marked review-required", totals["adaptive_review_required"]),
        ],
        start=11,
    ):
        summary_sheet.cell(row=row, column=1, value=label).font = Font(bold=True)
        summary_sheet.cell(row=row, column=2, value=value)
    workbook.save(output_path)


def main() -> None:
    args = parse_args()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_workbook(
        args.paddle_run_dir.resolve(),
        args.adaptive_artifacts.resolve(),
        output_path,
        args.max_pages,
    )
    print(f"Saved Excel workbook: {output_path}")


if __name__ == "__main__":
    main()