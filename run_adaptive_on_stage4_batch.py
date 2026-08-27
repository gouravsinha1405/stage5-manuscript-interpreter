from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one persistent Adaptive HTR provider over locally copied "
            "Stage 4 line crops."
        )
    )
    parser.add_argument("--paddle-run-dir", required=True, type=Path)
    parser.add_argument("--adaptive-root", required=True, type=Path)
    parser.add_argument("--provider", default="trocr_vedic_devanagari")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=("auto", "cpu", "cuda", "mps"),
    )
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--n-best", type=int, default=3)
    parser.add_argument("--max-output-length", type=int, default=192)
    parser.add_argument("--max-pages", type=int, default=None)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    paddle_run_dir = args.paddle_run_dir.resolve()
    adaptive_root = args.adaptive_root.resolve()
    if not (adaptive_root / "layers" / "htr_providers.py").is_file():
        raise FileNotFoundError(f"Adaptive repository was not found: {adaptive_root}")

    paddle_manifest = load_json(
        paddle_run_dir / "paddle" / "paddle_batch_manifest.json"
    )
    pages = paddle_manifest["pages"]
    if args.max_pages is not None:
        pages = pages[: max(0, args.max_pages)]

    sys.path.insert(0, str(adaptive_root))
    from layers.htr_providers import create_htr_provider

    provider = create_htr_provider(args.provider, device=args.device)
    output: dict[str, Any] = {
        "source_paddle_run": str(paddle_run_dir),
        "provider_id": provider.provider_id,
        "model_id": provider.model_id,
        "processor_id": provider.processor_id,
        "output_script": provider.output_script,
        "device": provider.device,
        "generation": {
            "num_beams": args.num_beams,
            "n_best": args.n_best,
            "max_output_length": args.max_output_length,
        },
        "started_at_epoch": time.time(),
        "pages": [],
    }
    output_path = paddle_run_dir / "adaptive" / "adaptive_batch_manifest.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for page_index, paddle_page in enumerate(pages, start=1):
        started = time.perf_counter()
        page_lines: list[dict[str, Any]] = []
        for source_line in sorted(
            paddle_page["lines"], key=lambda item: int(item["reading_order"])
        ):
            crop_path = paddle_run_dir / str(source_line["source_crop"])
            line_result: dict[str, Any] = {
                "line_id": source_line["line_id"],
                "reading_order": int(source_line["reading_order"]),
                "source_crop": str(source_line["source_crop"]),
            }
            try:
                with Image.open(crop_path) as opened_image:
                    image = opened_image.convert("RGB")
                    provider_result = provider.recognize(
                        image,
                        num_beams=args.num_beams,
                        n_best=args.n_best,
                        max_output_length=args.max_output_length,
                    )
                hypotheses = [asdict(hypothesis) for hypothesis in provider_result.hypotheses]
                top = hypotheses[0] if hypotheses else None
                line_result.update(
                    {
                        "status": "ok" if top else "empty",
                        "raw_text": top["raw_text"] if top else "",
                        "top_relative_score": top["relative_score"] if top else None,
                        "top_sequence_score": top["sequence_score"] if top else None,
                        "hypotheses": hypotheses,
                        "runtime_ms": provider_result.runtime_ms,
                        "device_used": provider_result.device_used,
                    }
                )
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as exception:
                line_result.update(
                    {
                        "status": "error",
                        "raw_text": "",
                        "top_relative_score": None,
                        "top_sequence_score": None,
                        "hypotheses": [],
                        "runtime_ms": 0.0,
                        "device_used": None,
                        "error": f"{type(exception).__name__}: {exception}",
                    }
                )
            page_lines.append(line_result)

        completed = sum(line["status"] == "ok" for line in page_lines)
        page_result = {
            "page": paddle_page["page"],
            "line_count": len(page_lines),
            "completed_line_count": completed,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "lines": page_lines,
        }
        output["pages"].append(page_result)
        print(
            f"[{page_index}/{len(pages)}] {page_result['page']}: "
            f"{completed}/{page_result['line_count']} HTR lines, "
            f"{page_result['elapsed_seconds']:.1f}s"
        )
        output_path.write_text(
            json.dumps(output, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    completed_lines = [
        line
        for page in output["pages"]
        for line in page["lines"]
        if line["status"] == "ok"
    ]
    output["completed_at_epoch"] = time.time()
    output["page_count"] = len(output["pages"])
    output["line_count"] = sum(page["line_count"] for page in output["pages"])
    output["completed_line_count"] = len(completed_lines)
    output["error_line_count"] = output["line_count"] - len(completed_lines)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(output_path),
                "page_count": output["page_count"],
                "line_count": output["line_count"],
                "completed_line_count": output["completed_line_count"],
                "error_line_count": output["error_line_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()