from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_compare.paths import line_manifest_path
from stage5_compare.selection import normalize_text, safe_line_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run external PaddleOCR once per locally copied Stage 4 line crop."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--interpreter-root", required=True, type=Path)
    parser.add_argument("--python-executable", required=True, type=Path)
    parser.add_argument("--lang", default="hi")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    manifest = json.loads(line_manifest_path(run_dir).read_text(encoding="utf-8"))
    runner = args.interpreter_root.resolve() / "run_paddle_ocr.py"
    if not runner.is_file():
        raise FileNotFoundError(f"PaddleOCR runner not found: {runner}")
    if not args.python_executable.is_file():
        raise FileNotFoundError(f"PaddleOCR Python executable not found: {args.python_executable}")

    results: list[dict[str, object]] = []
    for line in manifest["lines"]:
        line_id = safe_line_id(str(line["line_id"]))
        crop_path = run_dir / "adaptive" / "run" / str(line["crop_rel_path"])
        output_dir = run_dir / "paddle" / "lines" / line_id
        command = [
            str(args.python_executable),
            str(runner),
            str(crop_path),
            "--output-dir",
            str(output_dir),
            "--lang",
            args.lang,
            "--max-side",
            "0",
            "--tile-size",
            "3000",
            "--max-tiles",
            "1",
        ]
        subprocess.run(command, check=True)
        entries = json.loads((output_dir / "ocr.json").read_text(encoding="utf-8"))
        text = normalize_text(" ".join(str(entry["text"]) for entry in entries))
        confidences = [float(entry["confidence"]) for entry in entries]
        results.append(
            {
                "line_id": line_id,
                "reading_order": line["reading_order"],
                "text": text,
                "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
                "entry_count": len(entries),
                "entries_path": str((output_dir / "ocr.json").relative_to(run_dir)),
            }
        )

    output_path = run_dir / "paddle" / "paddle_manifest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"lines": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PaddleOCR completed: {output_path}")


if __name__ == "__main__":
    main()
