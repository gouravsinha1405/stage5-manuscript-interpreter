"""Extract position-aware Paddle CTC visual model posteriors from line crops."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stage5_compare.ctc_evidence import (
    AmbiguityPolicy,
    ambiguity_feature_percentiles,
    ambiguity_states,
    ctc_regions,
    retained_candidates,
    source_line_geometry,
    uncertainty_label,
)
from stage5_compare.paddle_ctc_adapter import DEFAULT_MODEL_NAME, PaddleCtcAdapter


def optional_probability(value: str) -> float | None:
    """Allow an ambiguity condition to be disabled with the literal `off`."""
    if value.lower() == "off":
        return None
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("Value must be between zero and one, or 'off'.")
    return parsed


def optional_count(value: str) -> int | None:
    """Allow count-based ambiguity conditions to be disabled with `off`."""
    if value.lower() == "off":
        return None
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Count must be non-negative, or 'off'.")
    return parsed


def ambiguity_policy_from_args(args: argparse.Namespace) -> AmbiguityPolicy:
    """Read CLI settings while allowing programmatic callers from earlier versions."""
    return AmbiguityPolicy(
        window_size=getattr(args, "ambiguity_window_size", 5),
        entropy_threshold=getattr(args, "branch_entropy_threshold", 0.67),
        top1_probability_threshold=getattr(args, "branch_top1_threshold", 0.55),
        top1_top2_margin_threshold=getattr(args, "branch_margin_threshold", 0.10),
        blank_nonblank_gap_threshold=getattr(args, "branch_blank_gap_threshold", 0.10),
        blank_competition_min_probability=getattr(args, "branch_blank_competition_min_probability", 0.20),
        existence_near_half_band=getattr(args, "existence_near_half_band", 0.10),
        existence_near_half_count_threshold=getattr(args, "branch_existence_near_half_count", 3),
        existence_oscillation_count_threshold=getattr(args, "branch_existence_oscillation_count", 2),
        identity_min_existence=getattr(args, "identity_min_existence", 0.60),
        competitive_cross_support_threshold=getattr(args, "branch_competitive_cross_support", 0.20),
        competitive_switch_count_threshold=getattr(args, "branch_competitive_switch_count", 1),
        competitive_reversal_count_threshold=getattr(args, "branch_competitive_reversal_count", 1),
        probe_top1_probability_threshold=getattr(args, "probe_top1_threshold", 0.35),
        probe_top1_top2_margin_threshold=getattr(args, "probe_margin_threshold", 0.04),
        probe_blank_nonblank_gap_threshold=getattr(args, "probe_blank_gap_threshold", 0.05),
        probe_blank_competition_min_probability=getattr(args, "probe_blank_competition_min_probability", 0.30),
        probe_competitive_switch_count_threshold=getattr(args, "probe_competitive_switch_count", 2),
        probe_competitive_reversal_count_threshold=getattr(args, "probe_competitive_reversal_count", 1),
        probe_multiple_branch_reason_count=getattr(args, "probe_multiple_branch_reason_count", 4),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preserve direct Paddle CTC visual-model posteriors for line crops."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="One already-segmented line image.")
    source.add_argument("--lines-dir", type=Path, help="Directory of already-segmented line images.")
    source.add_argument("--l4-dir", type=Path, help="Adaptive L4 directory containing lines and line_manifest.json.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--line-id", help="Override the line id for --image.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--probability-mass", type=float, default=0.95)
    parser.add_argument("--max-candidates", type=int, default=16)
    parser.add_argument(
        "--store-full-posterior",
        action="store_true",
        help="Also embed the full posterior in JSON; new artifacts always store an immutable .npy sidecar.",
    )
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--allow-reference-mismatch", action="store_true")
    parser.add_argument("--ambiguity-window-size", type=int, choices=(3, 5, 7), default=5)
    parser.add_argument("--branch-entropy-threshold", type=optional_probability, default=0.67)
    parser.add_argument("--branch-top1-threshold", type=optional_probability, default=0.55)
    parser.add_argument("--branch-margin-threshold", type=optional_probability, default=0.10)
    parser.add_argument("--branch-blank-gap-threshold", type=optional_probability, default=0.10)
    parser.add_argument("--branch-blank-competition-min-probability", type=optional_probability, default=0.20)
    parser.add_argument("--existence-near-half-band", type=optional_probability, default=0.10)
    parser.add_argument("--branch-existence-near-half-count", type=optional_count, default=3)
    parser.add_argument("--branch-existence-oscillation-count", type=optional_count, default=2)
    parser.add_argument("--identity-min-existence", type=optional_probability, default=0.60)
    parser.add_argument("--branch-competitive-cross-support", type=optional_probability, default=0.20)
    parser.add_argument("--branch-competitive-switch-count", type=optional_count, default=1)
    parser.add_argument("--branch-competitive-reversal-count", type=optional_count, default=1)
    parser.add_argument("--probe-top1-threshold", type=optional_probability, default=0.35)
    parser.add_argument("--probe-margin-threshold", type=optional_probability, default=0.04)
    parser.add_argument("--probe-blank-gap-threshold", type=optional_probability, default=0.05)
    parser.add_argument("--probe-blank-competition-min-probability", type=optional_probability, default=0.30)
    parser.add_argument("--probe-competitive-switch-count", type=optional_count, default=2)
    parser.add_argument("--probe-competitive-reversal-count", type=optional_count, default=1)
    parser.add_argument("--probe-multiple-branch-reason-count", type=optional_count, default=4)
    return parser.parse_args()


def resolve_inputs(args: argparse.Namespace) -> list[tuple[str, Path, dict[str, Any]]]:
    if args.image:
        path = args.image.resolve()
        return [(args.line_id or path.stem, path, {})]
    if args.lines_dir:
        paths = sorted(
            path.resolve()
            for path in args.lines_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        )
        return [(path.stem, path, {}) for path in paths]

    manifest_path = args.l4_dir / "line_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inputs: list[tuple[str, Path, dict[str, Any]]] = []
    for line in sorted(manifest["lines"], key=lambda value: int(value["reading_order"])):
        line_id = str(line["line_id"])
        path = args.l4_dir / "lines" / f"{line_id}.png"
        inputs.append((line_id, path.resolve(), line))
    return inputs


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_artifact(
    line_id: str,
    source_image: Path,
    upstream_metadata: dict[str, Any],
    adapter: PaddleCtcAdapter,
    args: argparse.Namespace,
    raw_posterior_path: Path | None = None,
) -> dict[str, Any]:
    inference = adapter.infer_line(source_image)
    argmax_indices = [max(range(len(row)), key=row.__getitem__) for row in inference.ctc_values]
    ambiguity_policy = ambiguity_policy_from_args(args)
    states = ambiguity_states(inference.ctc_values, policy=ambiguity_policy)
    crop_coordinates = upstream_metadata.get("crop_coordinates_in_source_line", {})
    crop_x_start = int(crop_coordinates.get("x_start", 0))
    scale_factor = float(upstream_metadata.get("scale_factor", 1.0))
    timesteps: list[dict[str, Any]] = []
    for timestep, (posterior, state) in enumerate(zip(inference.ctc_values, states)):
        geometry = inference.coordinate_map.timestep_geometry(timestep)
        record = {
            "timestep": timestep,
            **geometry,
            **source_line_geometry(
                geometry, crop_x_start=crop_x_start, scale_factor=scale_factor
            ),
            "alignment_method": "ctc_cell_to_valid_recognizer_width_to_source_width",
            "alignment_is_exact": False,
            **state,
            "uncertainty_label": uncertainty_label(state["normalized_entropy"]),
            "candidates": retained_candidates(
                posterior,
                inference.character_list,
                top_k=args.top_k,
                probability_mass=args.probability_mass,
                max_candidates=args.max_candidates,
            ),
        }
        if args.store_full_posterior:
            record["full_model_posterior"] = posterior
        timesteps.append(record)

    custom_ctc_text = adapter.ctc_text(inference)
    reference_match = custom_ctc_text == inference.paddle_text
    if not reference_match and not args.allow_reference_mismatch:
        raise RuntimeError(
            "Custom CTC collapse does not match Paddle's own decoder result: "
            f"{custom_ctc_text!r} != {inference.paddle_text!r}. "
            "No artifact was written. Inspect the adapter or use the explicit override for diagnosis."
        )
    if raw_posterior_path is not None:
        np.save(raw_posterior_path, np.asarray(inference.ctc_values, dtype=np.float32))

    return {
        "schema_version": "stage5.paddle_ctc_visual_evidence.v3",
        "line_id": line_id,
        "source_image": str(inference.source_image),
        "source_line_metadata": upstream_metadata,
        "model": {
            "model_name": inference.model_name,
            "model_dir": str(inference.model_dir),
            "dictionary_sha256": inference.dictionary_sha256,
            "decoder": "CTCLabelDecode",
            "blank_class_index": 0,
            "blank_symbol": inference.character_list[0],
            "vocab_size": len(inference.character_list),
            "character_list": inference.character_list,
            "ctc_output_representation": inference.ctc_value_representation,
            "ctc_output_note": "Pre-CTCLabelDecode model output; model_posterior values are not transcription correctness probabilities.",
        },
        "raw_posterior_tensor": {
            "storage": "npy_sidecar",
            "file": "raw_ctc_posterior.npy",
            "shape": [len(inference.ctc_values), len(inference.character_list)],
            "dtype": "float32",
            "blank_class_index": 0,
            "dictionary_sha256": inference.dictionary_sha256,
            "source": "immutable direct Paddle pre-CTCLabelDecode model posterior",
        },
        "image": {
            "original_width": inference.original_width,
            "original_height": inference.original_height,
            "recognizer_width": inference.recognizer_width,
            "recognizer_height": inference.recognizer_height,
            "valid_width": inference.valid_width,
            "valid_ratio": inference.coordinate_map.valid_ratio,
            "padding_right": inference.recognizer_width - inference.valid_width,
            "preprocessing": "PaddleX ReadImage(BGR), OCRReisizeNormImg, dynamic right padding, normalization to [-1, 1]",
            "timestep_count": len(timesteps),
            "alignment_method": "CTC cells map through valid recognizer width only; padding-only cells are explicit; all source X estimates remain approximate",
            "alignment_is_exact": False,
        },
        "decoded_reference": {
            "paddle_top1_text": inference.paddle_text,
            "paddle_reported_score": inference.paddle_score,
            "custom_ctc_argmax_text": custom_ctc_text,
            "ctc_collapse_matches_paddle": reference_match,
        },
        "ambiguity_policy": {
            "description": "Transparent OR-based visual branch conditions. Each reason is stored per timestep; no opaque ambiguity score is used.",
            "parameters": ambiguity_policy.as_dict(),
        },
        "timesteps": timesteps,
        "ctc_regions": ctc_regions(argmax_indices, timesteps, inference.character_list),
        "reproducibility": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version,
            "paddleocr_version": version("paddleocr"),
            "paddlepaddle_version": version("paddlepaddle"),
            "device": "cpu",
            "command_line": sys.argv,
            "stage5_git_commit": git_commit(),
        },
    }


def write_overlay(source_image: Path, timesteps: list[dict[str, Any]], output_path: Path) -> None:
    image = Image.open(source_image).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    colors = {
        "low_visual_uncertainty": (46, 125, 50, 95),
        "moderate_visual_uncertainty": (251, 192, 45, 100),
        "high_visual_uncertainty": (198, 40, 40, 115),
    }
    for timestep in timesteps:
        if timestep.get("maps_to_padding"):
            continue
        draw.rectangle(
            [timestep["x_start_estimate"], 0, timestep["x_end_estimate"], image.height],
            fill=colors[timestep["uncertainty_label"]],
        )
        if timestep.get("is_branch_candidate"):
            draw.rectangle(
                [timestep["x_start_estimate"], 0, timestep["x_end_estimate"], min(3, image.height)],
                fill=(0, 88, 160, 255),
            )
        if timestep.get("is_probe_candidate"):
            draw.rectangle(
                [timestep["x_start_estimate"], min(4, image.height), timestep["x_end_estimate"], min(7, image.height)],
                fill=(150, 45, 0, 255),
            )
    Image.alpha_composite(image, overlay).convert("RGB").save(output_path)


def write_report(artifact: dict[str, Any], artifact_dir: Path) -> None:
    def format_candidates(record: dict[str, Any]) -> str:
        return ", ".join(
            f"{candidate['symbol']}={candidate['model_posterior']:.3f}"
            for candidate in record["candidates"]
        )

    def format_range(start: Any, end: Any) -> str:
        if start is None or end is None:
            return "padding only"
        return f"{start}-{end}"

    timeline = [
        {
            "timestep": record["timestep"],
            "x_start": record["x_start_estimate"],
            "x_end": record["x_end_estimate"],
            "x_center": record["x_center_estimate"],
            "source_line_x_start": record.get("source_line_x_start_estimate"),
            "source_line_x_end": record.get("source_line_x_end_estimate"),
            "maps_to_padding": record.get("maps_to_padding", False),
            "normalized_entropy": record["normalized_entropy"],
            "top1_probability": record.get("top1_probability", record.get("max_probability")),
            "top1_top2_margin": record["top1_top2_margin"],
            "blank_probability": record["blank_probability"],
            "existence_probability": record.get("existence_probability"),
            "best_nonblank_probability": record.get("best_nonblank_probability"),
            "blank_nonblank_gap": record.get("blank_nonblank_gap"),
            "local_instability": record.get("local_instability"),
            "branch_reasons": record.get("branch_reasons", []),
            "probe_reasons": record.get("probe_reasons", []),
            "candidates": format_candidates(record),
        }
        for record in artifact["timesteps"]
    ]
    timeline_json = json.dumps(timeline, ensure_ascii=False).replace("</", "<\\/")
    rows = "\n".join(
        f"<tr id=\"timestep-{record['timestep']}\">"
        f"<td>{record['timestep']}</td><td>{format_range(record['x_start_estimate'], record['x_end_estimate'])}</td>"
        f"<td>{format_range(record.get('source_line_x_start_estimate'), record.get('source_line_x_end_estimate'))}</td>"
        f"<td>{record['normalized_entropy']:.4f}</td><td>{record.get('top1_probability', record.get('max_probability', 0)):.4f}</td><td>{record['top1_top2_margin']:.4f}</td>"
        f"<td>{record['blank_probability']:.4f}/{record.get('existence_probability', 0):.4f}</td>"
        f"<td>{html.escape(', '.join(record.get('branch_reasons', [])) or 'none')}</td>"
        f"<td>{html.escape(', '.join(record.get('probe_reasons', [])) or 'none')}</td>"
        f"<td>{html.escape(format_candidates(record))}</td>"
        "</tr>"
        for record in artifact["timesteps"]
    )
    interactive_script = """<script>
const timeline = __TIMELINE__;
const originalWidth = __ORIGINAL_WIDTH__;
const image = document.getElementById('evidence-image');
const canvas = document.getElementById('reference-layer');
const context = canvas.getContext('2d');
const readout = document.getElementById('probe-readout');
const markers = [];
let hovered = null;

function nearestTimestep(sourceX) {
    return timeline.filter(item => !item.maps_to_padding).reduce((nearest, item) => Math.abs(item.x_center - sourceX) < Math.abs(nearest.x_center - sourceX) ? item : nearest);
}

function imageX(sourceX) {
    return sourceX / originalWidth * image.getBoundingClientRect().width;
}

function drawLabel(text, x, y, color) {
    context.font = '12px Consolas';
    const width = context.measureText(text).width + 8;
    const left = Math.max(0, Math.min(x, canvas.clientWidth - width));
    context.fillStyle = color;
    context.fillRect(left, y, width, 17);
    context.fillStyle = '#fff';
    context.fillText(text, left + 4, y + 12);
}

function draw() {
    const box = image.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(box.width * ratio);
    canvas.height = Math.round(box.height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, box.width, box.height);
    const tickCount = Math.max(2, Math.min(8, Math.floor(box.width / 95)));
    context.strokeStyle = 'rgba(0, 0, 0, 0.72)';
    context.fillStyle = 'rgba(255, 255, 255, 0.78)';
    context.fillRect(0, box.height - 20, box.width, 20);
    context.font = '11px Consolas';
    context.fillStyle = '#111';
    for (let index = 0; index <= tickCount; index += 1) {
        const sourceX = Math.round(index / tickCount * originalWidth);
        const x = imageX(sourceX);
        context.beginPath(); context.moveTo(x, box.height - 20); context.lineTo(x, box.height); context.stroke();
        context.fillText(String(sourceX), Math.min(Math.max(2, x + 2), box.width - 30), box.height - 5);
    }
    markers.forEach((marker, index) => {
        const x = imageX(marker.sourceX);
        context.strokeStyle = '#0657a9'; context.lineWidth = 2; context.beginPath(); context.moveTo(x, 0); context.lineTo(x, box.height); context.stroke();
        context.beginPath(); context.moveTo(x - 6, box.height / 2 - 6); context.lineTo(x + 6, box.height / 2 + 6); context.moveTo(x + 6, box.height / 2 - 6); context.lineTo(x - 6, box.height / 2 + 6); context.stroke();
        drawLabel(String(index + 1) + ': t' + marker.item.timestep, x + 3, 3 + index * 19, '#0657a9');
    });
    if (hovered) {
        const x = imageX(hovered.sourceX);
        context.strokeStyle = '#00a6c8'; context.lineWidth = 2; context.beginPath(); context.moveTo(x, 0); context.lineTo(x, box.height); context.stroke();
        drawLabel('t' + hovered.item.timestep + ' x~' + Math.round(hovered.sourceX), x + 3, Math.max(22, box.height - 42), '#006b80');
    }
}

function inspect(event, pin) {
    const box = image.getBoundingClientRect();
    const sourceX = Math.max(0, Math.min(originalWidth, (event.clientX - box.left) / box.width * originalWidth));
    const item = nearestTimestep(sourceX);
    hovered = {sourceX, item};
    const number = value => typeof value === 'number' ? value.toFixed(4) : 'not stored';
    const local = item.local_instability;
    const existence = local ? '; existence ' + number(item.existence_probability) + '; local existence near-half/oscillations ' + local.existence.near_half_count + '/' + local.existence.oscillation_count : '';
    const identity = local ? '; weighted identity JS mean/max ' + number(local.identity.weighted_js_mean) + '/' + number(local.identity.weighted_js_max) + '; identity flips/reversals ' + local.identity.nonblank_top1_flip_count + '/' + local.identity.identity_reversal_count : '';
    const reasons = item.branch_reasons.length ? item.branch_reasons.join(', ') : 'none';
    const probeReasons = item.probe_reasons.length ? item.probe_reasons.join(', ') : 'none';
    const sourceLine = item.source_line_x_start === null ? 'padding only' : item.source_line_x_start.toFixed(1) + '-' + item.source_line_x_end.toFixed(1) + ' px';
    readout.textContent = 'crop x approximately ' + Math.round(sourceX) + ' px; timestep ' + item.timestep + ' (' + item.x_start + '-' + item.x_end + ' px); source-line x approximately ' + sourceLine + '; entropy ' + number(item.normalized_entropy) + '; top-1 ' + number(item.top1_probability) + '; margin ' + number(item.top1_top2_margin) + '; blank ' + number(item.blank_probability) + '; best nonblank ' + number(item.best_nonblank_probability) + '; blank gap ' + number(item.blank_nonblank_gap) + existence + identity + '; branch reasons: ' + reasons + '; probe reasons: ' + probeReasons + '; candidates: ' + item.candidates;
    if (pin) {
        markers.push({sourceX, item});
        document.querySelectorAll('tr.selected').forEach(row => row.classList.remove('selected'));
        const row = document.getElementById('timestep-' + item.timestep);
        row.classList.add('selected');
        row.scrollIntoView({block: 'nearest', behavior: 'smooth'});
    }
    draw();
}

image.addEventListener('load', draw); window.addEventListener('resize', draw);
canvas.addEventListener('mousemove', event => inspect(event, false));
canvas.addEventListener('click', event => inspect(event, true));
canvas.addEventListener('mouseleave', () => { hovered = null; draw(); });
document.getElementById('clear-markers').addEventListener('click', () => { markers.length = 0; document.querySelectorAll('tr.selected').forEach(row => row.classList.remove('selected')); draw(); });
if (image.complete) draw();
</script>""".replace("__TIMELINE__", timeline_json).replace(
                "__ORIGINAL_WIDTH__", str(artifact["image"]["original_width"])
        )
    document = f"""<!doctype html>
<html><head><meta charset=\"utf-8\"><title>CTC visual evidence: {html.escape(artifact['line_id'])}</title>
<style>
body{{font-family:Segoe UI,sans-serif;margin:24px;color:#202124}} .note{{max-width:1000px}}
.visualizer{{position:relative;display:inline-block;max-width:100%;border:1px solid #777;line-height:0}}
.visualizer img{{display:block;max-width:100%;height:auto}} .visualizer canvas{{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}}
#probe-readout{{margin:10px 0;padding:8px 10px;background:#eef4f6;border-left:4px solid #1f6f8b;line-height:1.4;font-family:Consolas,monospace;font-size:13px}}
button{{padding:6px 10px;cursor:pointer}} table{{border-collapse:collapse;font-size:12px;line-height:1.35}} td,th{{border:1px solid #bbb;padding:4px;text-align:left}} tr.selected{{background:#cdeff7;outline:2px solid #1f6f8b}}
</style>
</head><body><h1>{html.escape(artifact['line_id'])}</h1>
<p class="note">The colored bands show entropy-only visual uncertainty: green low, yellow moderate, red high. Blue top-edge bars preserve cheap posterior branch alternatives; dark-red ticks mark stricter expensive micro-crop probe candidates. Hover to inspect approximate crop and source-line X coordinates and the nearest valid CTC timestep. Click to pin a numbered marker and highlight its table row. Padding-only timesteps have no source X coordinate. Alignment is approximate; posterior values are model beliefs, not transcription correctness probabilities.</p>
<div class="visualizer"><img id="evidence-image" src="uncertainty_overlay.png" alt="Visual uncertainty overlay"><canvas id="reference-layer"></canvas></div>
<div id="probe-readout">Move over the image to inspect approximate source X and timestep. Click to pin a marker.</div><button id="clear-markers" type="button">Clear markers</button>
<p>Standard Paddle CTC text: <code>{html.escape(artifact['decoded_reference']['paddle_top1_text'])}</code>; custom collapse match: {artifact['decoded_reference']['ctc_collapse_matches_paddle']}</p>
<table><tr><th>Timestep</th><th>Approx. crop x</th><th>Approx. source-line x</th><th>Normalized entropy</th><th>Top-1</th><th>Top-1/2 margin</th><th>Blank/existence</th><th>Branch reasons</th><th>Probe reasons</th><th>Retained model posteriors</th></tr>{rows}</table>
{interactive_script}
</body></html>"""
    (artifact_dir / "report.html").write_text(document, encoding="utf-8")


def main() -> None:
    args = parse_args()
    inputs = resolve_inputs(args)
    if not inputs:
        raise FileNotFoundError("No supported line images were found.")
    adapter = PaddleCtcAdapter(args.model_name)
    batch_mode = len(inputs) > 1 or bool(args.lines_dir or args.l4_dir)
    summaries: list[dict[str, Any]] = []
    all_timesteps: list[dict[str, Any]] = []
    for line_id, source_image, upstream_metadata in inputs:
        if not source_image.is_file():
            raise FileNotFoundError(f"Line image not found: {source_image}")
        artifact_dir = args.output_dir / line_id if batch_mode else args.output_dir
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact = build_artifact(
            line_id,
            source_image,
            upstream_metadata,
            adapter,
            args,
            raw_posterior_path=artifact_dir / "raw_ctc_posterior.npy",
        )
        (artifact_dir / "ctc_evidence.json").write_text(
            json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        branch_reason_counts = Counter(
            reason for item in artifact["timesteps"] for reason in item["branch_reasons"]
        )
        probe_reason_counts = Counter(
            reason for item in artifact["timesteps"] for reason in item["probe_reasons"]
        )
        summary = {
            "line_id": line_id,
            "source_image": artifact["source_image"],
            "paddle_top1_text": artifact["decoded_reference"]["paddle_top1_text"],
            "ctc_collapse_matches_paddle": artifact["decoded_reference"]["ctc_collapse_matches_paddle"],
            "timestep_count": artifact["image"]["timestep_count"],
            "high_visual_uncertainty_timestep_count": sum(
                item["uncertainty_label"] == "high_visual_uncertainty" for item in artifact["timesteps"]
            ),
            "branch_candidate_timestep_count": sum(
                item["is_branch_candidate"] for item in artifact["timesteps"]
            ),
            "branch_reason_counts": dict(sorted(branch_reason_counts.items())),
            "probe_candidate_timestep_count": sum(
                item["is_probe_candidate"] for item in artifact["timesteps"]
            ),
            "probe_reason_counts": dict(sorted(probe_reason_counts.items())),
            "padding_timestep_count": sum(item["maps_to_padding"] for item in artifact["timesteps"]),
        }
        (artifact_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not args.no_overlay:
            write_overlay(source_image, artifact["timesteps"], artifact_dir / "uncertainty_overlay.png")
        write_report(artifact, artifact_dir)
        summaries.append({"line_id": line_id, "artifact_dir": str(artifact_dir), **json.loads((artifact_dir / "summary.json").read_text(encoding="utf-8"))})
        all_timesteps.extend(artifact["timesteps"])
        print(f"{line_id}: CTC collapse matched Paddle; {artifact['image']['timestep_count']} timesteps")
    if batch_mode:
        (args.output_dir / "probe_run_summary.json").write_text(
            json.dumps(
                {
                    "line_count": len(summaries),
                    "lines": summaries,
                    "ambiguity_feature_percentiles": ambiguity_feature_percentiles(all_timesteps),
                    "percentile_note": "Empirical diagnostics only; these values are not automatic branch thresholds.",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()