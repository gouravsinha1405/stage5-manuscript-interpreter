from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.drawing.image import Image as ExcelImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_compare.selection import choose_candidate


HEADER_FILL = PatternFill("solid", fgColor="17365D")
HEADER_FONT = Font(color="FFFFFF", bold=True)
AGREEMENT_FILL = PatternFill("solid", fgColor="D9EAD3")
PROVISIONAL_FILL = PatternFill("solid", fgColor="FFF2CC")
UNRESOLVED_FILL = PatternFill("solid", fgColor="F4CCCC")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export same-line Adaptive HTR and PaddleOCR results to Excel."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_top_score(line: dict[str, Any]) -> float | None:
    hypotheses = line.get("hypotheses", [])
    if not hypotheses:
        return None
    value = hypotheses[0].get("relative_score")
    return float(value) if isinstance(value, (int, float)) else None


def build_rows(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    adaptive = load_json(run_dir / "adaptive" / "run" / "L5" / "htr_manifest.json")
    paddle = load_json(run_dir / "paddle" / "paddle_manifest.json")
    paddle_by_line = {line["line_id"]: line for line in paddle["lines"]}
    rows = []

    for adaptive_line in sorted(adaptive["lines"], key=lambda item: int(item["reading_order"])):
        paddle_line = paddle_by_line.get(adaptive_line["line_id"])
        quality = adaptive_line.get("quality", {})
        comparison = choose_candidate(adaptive_line, paddle_line)
        rows.append(
            {
                "reading_order": int(adaptive_line["reading_order"]),
                "line_id": str(adaptive_line["line_id"]),
                "crop_path": run_dir / "adaptive" / "run" / str(adaptive_line["source_crop"]),
                "adaptive_text": comparison["adaptive_text"],
                "adaptive_status": str(adaptive_line.get("status", "")),
                "adaptive_top_score": get_top_score(adaptive_line),
                "adaptive_stability": quality.get("decoder_stability"),
                "adaptive_warnings": "; ".join(quality.get("warnings", [])),
                "paddle_text": comparison["paddle_text"],
                "paddle_confidence": (paddle_line or {}).get("mean_confidence"),
                "paddle_entries": (paddle_line or {}).get("text_entry_count"),
                "selection": comparison["selected_source"],
                "review_required": comparison["review_required"],
            }
        )
    return rows, adaptive


def add_crop_image(sheet, row_index: int, crop_path: Path) -> None:
    if not crop_path.is_file():
        return
    image = ExcelImage(str(crop_path))
    scale = min(360 / image.width, 100 / image.height, 1.0)
    image.width = int(image.width * scale)
    image.height = int(image.height * scale)
    sheet.add_image(image, f"E{row_index}")
    sheet.row_dimensions[row_index].height = max(72, image.height * 0.75)


def apply_row_fill(sheet, row_index: int, selection: str, column_count: int) -> None:
    fill = (
        AGREEMENT_FILL
        if selection == "agreement"
        else UNRESOLVED_FILL
        if selection == "none"
        else PROVISIONAL_FILL
    )
    for column_index in range(1, column_count + 1):
        sheet.cell(row=row_index, column=column_index).fill = fill


def write_summary(sheet, rows: list[dict[str, Any]], adaptive: dict[str, Any], run_dir: Path) -> None:
    sheet["A1"] = "Stage 5 Same-Line OCR Comparison"
    sheet["A1"].font = Font(bold=True, size=16, color="17365D")
    entries = [
        ("Comparison run", str(run_dir)),
        ("Adaptive provider", adaptive["provider"]["provider_id"]),
        ("Adaptive model", adaptive["provider"]["model_id"]),
        ("Lines compared", len(rows)),
        ("Exact agreements", sum(row["selection"] == "agreement" for row in rows)),
        ("Provisional Paddle selections", sum(row["selection"] == "paddle" for row in rows)),
        ("Provisional Adaptive selections", sum(row["selection"] == "adaptive" for row in rows)),
        ("Unresolved lines", sum(row["selection"] == "none" for row in rows)),
        ("Review-required lines", sum(row["review_required"] for row in rows)),
    ]
    for row_index, (label, value) in enumerate(entries, start=3):
        sheet.cell(row=row_index, column=1, value=label).font = Font(bold=True)
        sheet.cell(row=row_index, column=2, value=value)
    sheet["A14"] = (
        "Selection is triage evidence only. Only exact agreement clears review; "
        "all disagreements remain provisional."
    )
    sheet["A14"].alignment = Alignment(wrap_text=True, vertical="top")
    sheet.merge_cells("A14:B16")
    sheet.column_dimensions["A"].width = 29
    sheet.column_dimensions["B"].width = 105


def export_workbook(run_dir: Path, output_path: Path) -> None:
    rows, adaptive = build_rows(run_dir)
    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "Summary"
    write_summary(summary_sheet, rows, adaptive, run_dir)

    sheet = workbook.create_sheet("Same Line Comparison")
    headers = [
        "Reading Order", "Line ID", "Segment Crop Path", "Open Segment", "Segment Image",
        "Adaptive HTR Reading", "Adaptive Status", "Adaptive Top Score",
        "Adaptive Decoder Stability", "Adaptive Warnings", "PaddleOCR Reading",
        "Paddle Mean Confidence", "Paddle Text Entries", "Provisional Selection",
        "Review Required",
    ]
    widths = [14, 14, 60, 14, 54, 58, 15, 18, 25, 50, 58, 23, 21, 23, 18]
    for column_index, (header, width) in enumerate(zip(headers, widths), start=1):
        cell = sheet.cell(row=1, column=column_index, value=header)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        sheet.column_dimensions[get_column_letter(column_index)].width = width
    sheet.row_dimensions[1].height = 34
    sheet.freeze_panes = "F2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows) + 1}"

    for row_index, row in enumerate(rows, start=2):
        crop_path = row["crop_path"]
        values = [
            row["reading_order"], row["line_id"], str(crop_path), "Open crop", None,
            row["adaptive_text"], row["adaptive_status"], row["adaptive_top_score"],
            row["adaptive_stability"], row["adaptive_warnings"], row["paddle_text"],
            row["paddle_confidence"], row["paddle_entries"], row["selection"],
            "Yes" if row["review_required"] else "No",
        ]
        for column_index, value in enumerate(values, start=1):
            sheet.cell(row=row_index, column=column_index, value=value).alignment = Alignment(
                wrap_text=True, vertical="top"
            )
        sheet.cell(row=row_index, column=4).hyperlink = crop_path.as_uri()
        sheet.cell(row=row_index, column=4).style = "Hyperlink"
        for column_index in (8, 9, 12):
            sheet.cell(row=row_index, column=column_index).number_format = "0.0000"
        apply_row_fill(sheet, row_index, row["selection"], len(headers))
        add_crop_image(sheet, row_index, crop_path)

    workbook.save(output_path)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_path = (args.output or run_dir / "side_by_side_comparison.xlsx").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_workbook(run_dir, output_path)
    print(f"Saved Excel workbook: {output_path}")


if __name__ == "__main__":
    main()