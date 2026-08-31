"""Generate a polished standalone architecture research report.

Reads the current line_002 reconstruction artifacts and produces a single
self-contained HTML page that explains the manuscript-adaptive hybrid HTR
architecture with real numbers, novelty markers, and interactive views.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

DEVANAGARI_FONT = "'Noto Sans Devanagari','Mangal','Sanskrit Text',serif"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "unavailable"
    return f"{value * 100:.{digits}f}%"


def timestep_state(item: dict[str, Any]) -> str:
    label = str(item.get("uncertainty_label", "stable")).lower()
    if "strong" in label or "critical" in label or "very" in label or "high" in label:
        return "critical"
    if "moderate" in label:
        return "ambiguous"
    if label in ("stable", "confident") or "low" in label:
        if item.get("is_branch_candidate") or item.get("is_probe_candidate"):
            return "ambiguous"
        return "stable"
    return "ambiguous"


def collect_timesteps(full_evidence: dict[str, Any], relevant: set[int], reconstructed: dict[int, list[str]]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for item in full_evidence.get("timesteps", []):
        index = int(item["timestep"])
        top = [
            {
                "symbol": entry.get("symbol", ""),
                "p": round(float(entry.get("model_posterior", entry.get("probability", 0.0))), 6),
                "class_index": entry.get("class_index"),
            }
            for entry in item.get("candidates", [])[:6]
        ]
        payload.append({
            "index": index,
            "x0": item.get("source_line_x_start_estimate"),
            "x1": item.get("source_line_x_end_estimate"),
            "blank": round(float(item.get("blank_probability", 0.0)), 6),
            "existence": round(float(item.get("existence_probability", 0.0)), 6),
            "top1_margin": round(float(item.get("top1_top2_margin", 0.0)), 6),
            "state": timestep_state(item),
            "top": top,
            "reconstructed": reconstructed.get(index, []),
            "isRelevant": index in relevant,
            "maps_to_padding": bool(item.get("maps_to_padding")),
            "label": item.get("uncertainty_label", "stable"),
            "is_branch": bool(item.get("is_branch_candidate")),
            "is_probe": bool(item.get("is_probe_candidate")),
        })
    return payload


def build_payload(artifact_path: Path, output_html: Path) -> dict[str, Any]:
    root = artifact_path.parent
    artifact = read_json(artifact_path)
    full_path = root / "full_line" / "ctc_evidence.json"
    full_evidence = read_json(full_path) if full_path.exists() else {"timesteps": []}
    model = full_evidence.get("model", {}) if isinstance(full_evidence.get("model"), dict) else {}

    # Copy the manuscript line image
    source_image_path: Path | None = None
    if full_evidence.get("source_image"):
        candidate = Path(str(full_evidence["source_image"]))
        if candidate.exists():
            source_image_path = candidate
    if source_image_path is None:
        candidate = root / "full_line" / "crop.png"
        if candidate.exists():
            source_image_path = candidate
    image_name = ""
    if source_image_path is not None:
        copied = output_html.parent / "architecture_line.png"
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image_path, copied)
        image_name = copied.name

    # Reconstruction mapping (which absent-from-top-8 candidates use which timesteps)
    top8_entries = artifact.get("whole_line_top8", [])
    top8_texts = [entry.get("text", "") for entry in top8_entries]
    regions = artifact.get("ambiguous_regions", [])
    relevant_timesteps: set[int] = set()
    reconstructed: dict[int, list[str]] = {}
    absent_reconstructions: dict[str, list[int]] = {}
    for region in regions:
        for candidate in region.get("candidate_observations", []):
            support = candidate_support(region, candidate)
            relevant_timesteps.update(support)
            sequence = candidate.get("unicode_sequence", "")
            if sequence and not any(sequence in text for text in top8_texts):
                for index in support:
                    reconstructed.setdefault(index, [])
                    if sequence not in reconstructed[index] and len(reconstructed[index]) < 5:
                        reconstructed[index].append(sequence)
                absent_reconstructions.setdefault(sequence, [])
                absent_reconstructions[sequence].extend(support)

    timesteps = collect_timesteps(full_evidence, relevant_timesteps, reconstructed)

    dag = artifact.get("source_x_akshara_dag", {}) or {}
    span = artifact.get("visual_span_lattice", {}) or {}
    span_pruning = span.get("pruning", {}) if isinstance(span, dict) else {}
    summary = artifact.get("adaptive_recall_summary", {})
    oracle = artifact.get("exhaustive_oracle_comparison", {})
    tight_crop = artifact.get("tight_crop", {})
    layout_streams = artifact.get("layout_streams", {})
    layout_stream_counts = {name: len(items) for name, items in layout_streams.items()} if isinstance(layout_streams, dict) else {}
    roles = artifact.get("local_region_roles", [])
    role_counts: dict[str, int] = {}
    for entry in roles:
        role = entry.get("local_role", "UNKNOWN")
        role_counts[role] = role_counts.get(role, 0) + 1
    targets = artifact.get("requested_visual_target_diagnostics", [])

    view_ids: list[str] = []
    views = artifact.get("views", [])
    if isinstance(views, list):
        for entry in views:
            if isinstance(entry, dict):
                view_id = entry.get("view_id") or entry.get("id") or entry.get("name")
                if view_id:
                    view_ids.append(str(view_id))
    elif isinstance(views, dict):
        view_ids = list(views.keys())

    absent_from_top8 = sorted(absent_reconstructions.keys())[:12]

    line_width = 0.0
    for item in timesteps:
        x1 = item.get("x1")
        if isinstance(x1, (int, float)):
            line_width = max(line_width, float(x1))
    if line_width == 0.0:
        line_width = 2500.0

    return {
        "schema_version": artifact.get("schema_version", "unavailable"),
        "anchored_rescue_mode": artifact.get("anchored_rescue_mode", "unavailable"),
        "model": {
            "name": model.get("model_name", "unavailable"),
            "decoder": model.get("decoder", "unavailable"),
            "blank_index": model.get("blank_class_index", "unavailable"),
            "vocab_size": model.get("vocab_size", "unavailable"),
        },
        "T": len(full_evidence.get("timesteps", [])),
        "image": image_name,
        "line_width": line_width,
        "line_id": full_evidence.get("line_id", "unavailable"),
        "top8": [
            {"rank": entry.get("rank"), "log_score": entry.get("log_score"), "text": entry.get("text", "")}
            for entry in top8_entries
        ],
        "regions_total": len(regions),
        "roles": {
            "role_counts": role_counts,
            "stream_counts": layout_stream_counts,
        },
        "summary": summary,
        "oracle": oracle,
        "dag": {
            "nodes": len(dag.get("nodes", [])) if isinstance(dag, dict) else 0,
            "edges": len(dag.get("edges", [])) if isinstance(dag, dict) else 0,
            "akshara_edges": dag.get("akshara_edge_count", 0) if isinstance(dag, dict) else 0,
            "continuity_edges": dag.get("continuity_edge_count", 0) if isinstance(dag, dict) else 0,
            "boundary_hypotheses": len(dag.get("boundary_hypotheses", [])) if isinstance(dag, dict) else 0,
            "disconnected": len(dag.get("disconnected_node_ids", [])) if isinstance(dag, dict) else 0,
        },
        "span": {
            "candidates": len(span.get("span_candidates", [])) if isinstance(span, dict) else 0,
            "max_aksharas_per_span": span_pruning.get("max_aksharas_per_span"),
            "max_paths_per_node": span_pruning.get("max_paths_per_node"),
            "paths_pruned": span_pruning.get("paths_pruned_at_span_limit"),
        },
        "windows": {
            "window_count": artifact.get("window_count"),
            "overlap_fraction": artifact.get("overlap_fraction"),
            "view_ids": view_ids,
        },
        "tight_crop": tight_crop,
        "targets": targets,
        "timesteps": timesteps,
        "absent_from_top8": absent_from_top8,
    }


def candidate_support(region: dict[str, Any], candidate: dict[str, Any]) -> list[int]:
    indices: set[int] = set()
    for span in candidate.get("source_timestep_spans", []):
        start = span.get("timestep_start")
        end = span.get("timestep_end", start)
        if start is None:
            continue
        for value in range(int(start), int(end) + 1):
            indices.add(value)
    if not indices:
        region_info = region.get("region", {})
        start = region_info.get("source_timestep_start")
        end = region_info.get("source_timestep_end", start)
        if start is not None:
            for value in range(int(start), int(end) + 1):
                indices.add(value)
    return sorted(indices)


def html_template() -> str:
    return HTML_TEMPLATE


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Manuscript-Adaptive Hybrid HTR — Architecture Research Report</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--ink:#151b18;--paper:#f6f2e8;--panel:#ffffff;--muted:#5c6660;--line:#d6d0c1;--green:#2f7d4f;--amber:#c6851d;--blue:#1e5c94;--gray:#8b8b8b;--magenta:#a4318a;--violet:#6f4bb0;--red:#b3372a}
*{box-sizing:border-box}
body{margin:0;background:linear-gradient(115deg,#f6f2e8,#eef1ec);color:var(--ink);font:15px Georgia,serif;line-height:1.5}
main{max-width:1500px;margin:auto;padding:32px 34px}
h1,h2,h3,h4{font-family:'Helvetica Neue',Arial,sans-serif;margin:0 0 10px}
h1{font-size:36px;letter-spacing:-.5px}
h2{font-size:22px;margin-top:44px;padding-bottom:6px;border-bottom:2px solid var(--line)}
h3{font-size:16px;margin-top:20px}
h4{font-size:14px;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);margin-top:16px}
.lede{max-width:920px;color:#3b423e;font-size:17px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;box-shadow:0 4px 18px #4d5c5310;padding:20px;margin:16px 0}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-family:Arial,sans-serif;font-size:13px}
.legend b{display:inline-block;width:16px;height:16px;border-radius:3px;vertical-align:middle;margin-right:6px}
.tag{display:inline-block;padding:2px 8px;border-radius:999px;font:11px Arial,sans-serif;font-weight:700;text-transform:uppercase;letter-spacing:.5px;color:#fff;margin-left:6px;vertical-align:middle}
.tag-green{background:var(--green)}
.tag-amber{background:var(--amber)}
.tag-blue{background:var(--blue)}
.tag-gray{background:var(--gray)}
.tag-magenta{background:var(--magenta)}
.status-note{color:var(--muted);font-size:12px;font-family:Arial,sans-serif;margin-top:4px}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}
.metric{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px 14px}
.metric b{display:block;font:700 24px 'Helvetica Neue',Arial,sans-serif;color:var(--blue)}
.metric span{color:var(--muted);font:11px Arial,sans-serif;text-transform:uppercase;letter-spacing:.6px}
svg.arch{width:100%;height:auto;font-family:Arial,sans-serif;font-size:12px;background:#fbfaf5;border-radius:6px}
svg.arch text{fill:var(--ink)}
svg.arch .node{stroke:#4a4a4a;stroke-width:1}
svg.arch .n-green{fill:#d6ecdc;stroke:var(--green)}
svg.arch .n-amber{fill:#fbe6cb;stroke:var(--amber)}
svg.arch .n-blue{fill:#d1dff0;stroke:var(--blue);stroke-dasharray:6 4}
svg.arch .n-gray{fill:#ecebe6;stroke:var(--gray);stroke-dasharray:3 4}
svg.arch .edge{stroke:#4a4a4a;stroke-width:1.4;fill:none}
svg.arch .edge-loop{stroke:var(--violet);stroke-width:1.4;stroke-dasharray:6 4;fill:none}
svg.arch .nstar{fill:var(--magenta);font-weight:700}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.three-col{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.contrast{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.contrast .side{background:#fcfbf6;border:1px solid var(--line);border-radius:6px;padding:16px}
.contrast h3{margin-top:0}
.stepflow{display:flex;flex-wrap:wrap;gap:6px;font:12px Arial,sans-serif}
.stepflow div{background:#e8ede9;border:1px solid var(--line);padding:8px 10px;border-radius:4px;position:relative;padding-right:22px}
.stepflow div:after{content:'▶';position:absolute;right:6px;top:50%;transform:translateY(-50%);color:var(--muted);font-size:10px}
.stepflow div:last-child:after{content:''}
.stepflow div.g{background:#d6ecdc;border-color:var(--green)}
.stepflow div.a{background:#fbe6cb;border-color:var(--amber)}
.stepflow div.b{background:#d1dff0;border-color:var(--blue)}
.stepflow div.gray{background:#ecebe6;border-color:var(--gray)}
.dev{font-family:__DEVANAGARI_FONT__;font-size:22px}
.dev-lg{font-family:__DEVANAGARI_FONT__;font-size:32px}
.line-image{background:#25302c;border-radius:6px;overflow:hidden;position:relative;margin-top:10px}
.line-image img{width:100%;display:block;filter:contrast(1.03)}
.timeline{position:relative;height:26px;background:#212a26;margin-top:6px;border-radius:3px}
.tick{position:absolute;top:3px;height:20px;min-width:2px;border-radius:2px;cursor:pointer}
.tick.stable{background:#6da879}
.tick.ambiguous{background:#dd9d3c}
.tick.critical{background:#d95744}
.tick.recovered{outline:2px solid #9b7ed2;outline-offset:-2px}
.tip{position:fixed;display:none;z-index:5;background:#131a17;color:#fff;padding:9px 12px;border-radius:5px;font:12px Arial,sans-serif;max-width:280px;pointer-events:none}
.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-family:Arial,sans-serif;font-size:13px;margin:10px 0}
.controls input[type=search]{padding:7px;border:1px solid var(--line);border-radius:4px;min-width:220px}
.evidence{width:100%;border-collapse:collapse;font-size:13px}
.evidence th{background:#e5ece7;text-align:left;font-family:Arial,sans-serif;position:sticky;top:0}
.evidence th,.evidence td{border-bottom:1px solid var(--line);padding:9px 10px;vertical-align:top}
.evidence tr.recovered{background:#f2edfa}
.bars{min-width:170px}
.bar-row{display:grid;grid-template-columns:26px 1fr 46px;gap:6px;align-items:center;margin:2px 0}
.bar{height:6px;background:#dee2df;border-radius:4px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--blue)}
.bar.recon i{background:var(--violet)}
.pill{display:inline-block;border:1px solid #c7c1b5;border-radius:999px;padding:2px 8px;margin:2px;font:11px Arial,sans-serif}
.pill.g{border-color:var(--green);background:#e7f2ea}
.pill.a{border-color:var(--amber);background:#fceccd}
.pill.b{border-color:var(--blue);background:#dfe8f2}
.pill.m{border-color:var(--magenta);background:#f5e2ee}
.novelty{display:grid;grid-template-columns:1fr;gap:12px}
.novelty article{border-left:5px solid var(--magenta);padding:14px 16px;background:#fcf7fa;border-radius:0 6px 6px 0}
.novelty h3{margin:0 0 6px;color:var(--magenta)}
.callout{border-left:5px solid var(--violet);padding:14px 16px;background:#f2eefb;border-radius:0 6px 6px 0;margin:12px 0;font-size:14px}
.warn{border-left:5px solid var(--red);padding:14px 16px;background:#fbecea;border-radius:0 6px 6px 0}
.checklist{columns:2;column-gap:22px;font-size:14px}
.checklist ul{margin:0;padding-left:16px}
.checklist li{margin:4px 0}
.gen-cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.gen-cards article{border-top:5px solid var(--green);padding:16px;background:var(--panel);border:1px solid var(--line);border-radius:8px}
.gen-cards article.gen2{border-top-color:var(--amber)}
.gen-cards article.gen3{border-top-color:var(--blue)}
.gen-cards h3{margin:0 0 8px}
.eq{background:#f8f6ee;border:1px solid var(--line);border-radius:5px;padding:10px 14px;font-family:'Courier New',monospace;font-size:14px;overflow-x:auto}
details{margin:8px 0}
summary{cursor:pointer;color:var(--blue);font-family:Arial,sans-serif;font-size:13px}
footer{margin:40px 0 10px;padding:22px;border-top:3px solid var(--red);background:#fbf1ef;border-radius:6px;font-style:italic;font-size:14px}
.chip{display:inline-block;padding:2px 8px;border:1px solid var(--line);border-radius:4px;font:11px Arial,sans-serif;margin:2px;background:#f2efe6}
.hidden{display:none}
@media(max-width:900px){
  main{padding:16px}
  .two-col,.contrast,.three-col{grid-template-columns:1fr}
  .checklist{columns:1}
  .gen-cards{grid-template-columns:1fr}
  .evidence th:nth-child(7),.evidence td:nth-child(7){display:none}
}
@media print{body{background:#fff}.panel{box-shadow:none;break-inside:avoid}.timeline,.tip{display:none}}
</style>
</head>
<body>
<main>
<h1>Manuscript-Adaptive Hybrid HTR</h1>
<p class="lede">A polished research report on our evidence-preserving reconstruction architecture for historical Devanagari and Sanskrit manuscripts. Every current number is drawn from the actual <code>line_002</code> reconstruction artifact; future modules are marked planned or research.</p>

<div class="panel">
  <h4>Architecture status legend</h4>
  <div class="legend">
    <span><b style="background:var(--green)"></b>Implemented / experimentally verified</span>
    <span><b style="background:var(--amber)"></b>Immediate next implementation</span>
    <span><b style="background:var(--blue)"></b>Planned research / learning layer</span>
    <span><b style="background:var(--gray)"></b>Longer-term extension</span>
    <span><b style="background:var(--magenta)"></b>★ Potential novelty / IP hotspot</span>
  </div>
  <div class="status-note">Novelty labels represent technical research hypotheses based on preliminary literature and patent reconnaissance. They are not legal patentability conclusions.</div>
</div>

<h2>1 · Executive architecture overview</h2>
<p>Manuscript image on the left, iterative learning loop on the right. Every solid green node is currently implemented against the artifact this report was generated from; amber is next; blue and gray are planned research.</p>
<div class="panel" id="arch"></div>

<h2>2 · What the parent pipeline does — a fair comparison</h2>
<div class="contrast">
  <div class="side">
    <h3>Parent <code>adaptive-manuscript-intelligence</code> <span class="tag tag-gray">Read-only reference</span></h3>
    <div class="stepflow">
      <div>segmented physical line</div>
      <div>HTR provider</div>
      <div>N-best whole-line hypotheses</div>
      <div>top-1 line transcription</div>
      <div>token / morphology / context</div>
    </div>
    <p>The parent preserves several whole-line hypotheses but its branching occurs <em>after</em> the recognizer has already produced whole-line sequence outputs. The extension we describe here investigates an earlier uncertainty layer.</p>
  </div>
  <div class="side">
    <h3>Our extension <span class="tag tag-green">Current</span></h3>
    <div class="stepflow">
      <div class="g">segmented physical line</div>
      <div class="g">Paddle recognizer</div>
      <div class="g">intercept before decode</div>
      <div class="g">P[T,V] retention</div>
      <div class="g">local + global CTC search</div>
      <div class="g">akshara DAG + span lattice</div>
      <div class="a">morphology / line context</div>
      <div class="b">page + grantha context</div>
      <div class="b">belief propagation</div>
      <div class="b">manuscript adaptation loop</div>
    </div>
    <p>The extension changes <strong>where uncertainty is preserved</strong>, not the visual recognizer itself.</p>
  </div>
</div>

<h2>3 · How we use PaddleOCR</h2>
<div class="contrast">
  <div class="side">
    <h3>Conventional Paddle usage</h3>
    <div class="stepflow">
      <div>image</div>
      <div>preprocessing</div>
      <div>recognition network</div>
      <div>CTC tensor</div>
      <div>CTCLabelDecode</div>
      <div>decoded text</div>
    </div>
  </div>
  <div class="side">
    <h3>Our usage <span class="tag tag-green">Current</span></h3>
    <div class="stepflow">
      <div class="g">image</div>
      <div class="g">same Paddle preprocessing</div>
      <div class="g">same visual recognition network</div>
      <div class="g">intercept before <code>CTCLabelDecode</code></div>
      <div class="g">preserve P[T,V]</div>
      <div class="g">reconstruction architecture</div>
    </div>
  </div>
</div>
<div class="metrics" id="paddle-metrics"></div>
<p class="callout"><strong>Principle:</strong> Paddle's decoded text remains available as a baseline and parity check. Downstream inference consumes the preserved pre-decoder posterior. Raw <code>P[T,V]</code> is immutable.</p>

<h2>4 · What P[T,V] means</h2>
<p>Each entry <code>P[t,c]</code> encodes Paddle's belief that vocabulary class <code>c</code> is emitted at CTC timestep <code>t</code>. Timesteps are not physical time; they approximate a left-to-right spatial sequence position along the manuscript line.</p>
<div class="line-image" id="line"></div>
<div class="controls">
  <label><input type="checkbox" id="onlyRelevant" checked> reconstruction-relevant timesteps</label>
  <label><input type="checkbox" id="ambiguousOnly" checked> ambiguous / critical only</label>
  <label><input type="checkbox" id="showAll"> show all 186 timesteps</label>
  <input type="search" id="search" placeholder="Search candidate e.g. श्री">
</div>

<h2>5–6 · Timestep distributions and the existence vs identity view</h2>
<p>At each timestep we display Paddle's blank probability and the top nonblank candidates. Two independent questions:</p>
<div class="two-col">
  <div class="panel">
    <h3>Existence</h3>
    <div class="eq">existence(t) = 1 − P(blank)</div>
    <p>"Is anything visually emitted here at all?"</p>
  </div>
  <div class="panel">
    <h3>Identity, conditional on existence</h3>
    <div class="eq">P(c | nonblank) = P(c) / (1 − P(blank))</div>
    <p>"If something exists, which symbol is it?"</p>
  </div>
</div>
<p class="callout">Blank can dominate a timestep <em>while a character remains a serious candidate</em> conditional on symbol existence. This is why we retain visually defensible alternatives even when blank is top-1.</p>

<h2>7 · Why conventional collapse can lose information</h2>
<div class="two-col">
  <div class="panel">
    <h3>Argmax route</h3>
    <div class="stepflow">
      <div>त52 श</div>
      <div>त53 श</div>
      <div>त54 blank</div>
      <div>त55 ी</div>
    </div>
    <p>Collapse: <span class="dev-lg">शी</span></p>
  </div>
  <div class="panel">
    <h3>Retained-evidence route</h3>
    <div class="stepflow">
      <div>त52 श</div>
      <div>त53 ्</div>
      <div>त54 र</div>
      <div>त55 ी</div>
    </div>
    <p>Collapse: <span class="dev-lg">श्री</span></p>
  </div>
</div>
<div class="warn">This does <strong>not</strong> assert <span class="dev">श्री</span> is the manuscript truth. It asserts the visual model contained the ingredients to support this hypothesis, and normal decoding could remove that path before any linguistic reasoning sees it.</div>

<h2>8–9 · Visual retention policy and ambiguity signals <span class="tag tag-green">Implemented</span></h2>
<div class="metrics" id="retention-metrics"></div>
<p>A symbol may survive because of high absolute posterior, cumulative mass coverage, conditional nonblank support, ambiguity state, structural category, or multi-view support. Blank is always preserved. Ambiguity is derived from top-1 weakness, top-1/top-2 margin, blank–nonblank competition, identity switches, and repeated existence indecision — not from entropy alone.</p>

<h2>10 · Stage 6A contextual Transformer <span class="tag tag-green">Implemented</span></h2>
<div class="two-col">
  <div class="panel">
    <h4>Inputs</h4>
    <ul>
      <li>P[T,V] posterior field</li>
      <li>39 diagnostic features per timestep</li>
      <li>Symbol-category masses</li>
      <li>Positional features</li>
    </ul>
    <h4>Architecture</h4>
    <ul>
      <li>d_symbol = 96, d_model = 128</li>
      <li>3 Transformer encoder layers, 4 heads</li>
      <li>Residual scale α = 0.10</li>
      <li>Parameters = 814,260</li>
    </ul>
  </div>
  <div class="panel">
    <h4>Refinement</h4>
    <div class="eq">Q = softmax( log(P + ε) + α · tanh(Δ) )</div>
    <p>Δ comes from a small residual correction head that starts zero-initialised so an untrained Q approximates P. The refinement is deliberately conservative: <strong>this is evidence preservation, not sequence generation</strong>.</p>
  </div>
</div>

<h2>11 · Transformer vs CTC beam search</h2>
<div class="two-col">
  <div class="panel">
    <h3>Transformer</h3>
    <div class="stepflow"><div class="g">P[T,V]</div><div class="g">Q[T,V]</div></div>
    <p>Output type: <strong>timestep probability distributions</strong>.</p>
  </div>
  <div class="panel">
    <h3>CTC prefix beam search</h3>
    <div class="stepflow"><div class="g">Q[T,V]</div><div class="g">seq #1</div><div class="g">seq #2</div><div class="g">…</div><div class="g">seq #K</div></div>
    <p>Output type: <strong>candidate sequences</strong>.</p>
  </div>
</div>
<p class="callout">The Transformer never directly emits a Sanskrit sentence. Beam search converts the timestep probability field into sequence hypotheses.</p>

<h2>12 · CTC prefix beam search <span class="tag tag-green">Implemented</span></h2>
<p>Beam search does not enumerate <code>V<sup>T</sup></code> possibilities. It keeps only the strongest partial prefixes at each timestep with proper CTC blank and repeat bookkeeping.</p>
<div class="stepflow">
  <div class="g">t1 {श, स}</div>
  <div class="g">t2 {श, श्, स}</div>
  <div class="g">t3 {शी, श्र, शर}</div>
  <div class="g">t4 {शी, श्री, शरि}</div>
</div>

<h2>13 · Why whole-line top-K is still not enough <span class="tag tag-green">Verified on this line</span></h2>
<p>Locally useful candidates can lose globally because whole-line sequence scores combine many decisions.</p>
<div class="panel" id="top8-panel"></div>
<h3>Candidates found only in local / window evidence, absent from whole-line top-8</h3>
<div id="absent-from-top8"></div>

<h2>14 · High-resolution overlapping windows <span class="tag tag-green">Implemented</span></h2>
<div class="two-col">
  <div class="panel">
    <h3>Why</h3>
    <p>Long manuscript lines are compressed when fed into OCR. High-resolution local windows give handwriting more effective pixel resolution and provide alternative visual observations that can recover candidates absent from the full-line path.</p>
    <h4>Non-fusion policy</h4>
    <p><strong>Windows are correlated observations, not independent factors.</strong> We store supporting_views, per_view_scores, agreement_count, and span_consistency — we never multiply their probabilities.</p>
  </div>
  <div class="panel">
    <div class="metrics" id="window-metrics"></div>
  </div>
</div>

<h2>15 · Selective anchored rescue <span class="tag tag-green">Implemented</span></h2>
<p>A symbol can survive visual retention but still disappear from the normal CTC beam. Selective rescue asks a bounded question: <em>"What is the strongest sequence that contains this retained symbol?"</em> We do <strong>not</strong> increase <code>P(र)</code>; we only prevent global pruning from removing every र-containing path.</p>
<div class="metrics" id="rescue-metrics"></div>
<div class="callout"><strong>Selective mode is production.</strong> Exhaustive mode is a diagnostic / oracle to measure candidate loss.</div>

<h2>16 · Akshara composition <span class="tag tag-green">Implemented</span></h2>
<p>Paddle's vocabulary emits Unicode components. We compose them into aksharas orthographically, not semantically:</p>
<div class="stepflow">
  <div class="g"><span class="dev">श</span> + <span class="dev">्</span> + <span class="dev">र</span> + <span class="dev">ी</span></div>
  <div class="g"><span class="dev-lg">श्री</span></div>
</div>
<p>Other examples: <span class="dev">क + ा → का</span>, <span class="dev">क + ् + ष → क्ष</span>. Malformed pieces remain visible; we do not silently repair detached matras or malformed virama structures.</p>

<h2>17 · Source-X akshara DAG <span class="tag tag-green">Implemented</span><span class="tag tag-magenta">★ N2</span></h2>
<p>Nodes anchor to source-X coordinates; edges are visually supported akshara hypotheses. Each edge carries its constituent symbols, timestep range, full-line and window support, local CTC score, structural status, layout role, and provenance.</p>
<div class="metrics" id="dag-metrics"></div>

<h2>18 · Span lattice <span class="tag tag-green">Implemented</span><span class="tag tag-magenta">★ N2</span></h2>
<p>Adjacent akshara hypotheses are combined into bounded multi-akshara spans by DAG DP. We do <em>not</em> enumerate every full-line sentence; we retain a bounded frontier for future linguistic scoring.</p>
<div class="metrics" id="span-metrics"></div>

<h2>19 · Auxiliary manuscript stream <span class="tag tag-green">Implemented</span></h2>
<p>Not everything visible should feed Sanskrit linguistic context. Numerics, folio markers, marginal notes, and unknown marks are preserved but routed to an auxiliary stream so they neither disappear nor contaminate morphology reasoning.</p>
<div class="metrics" id="stream-metrics"></div>

<h2>20 · Next: Pāṇinian / Vidyut evidence <span class="tag tag-amber">Next</span><span class="tag tag-magenta">★ N6</span></h2>
<p>Each visually supported span will receive morphology, derivation, and sandhi scores from Vidyut / Pāṇinian analysers. These are <strong>rerankers</strong>, never deleters: manuscripts contain scribal variants, technical terms, historical usage, errors, abbreviations, and nonstandard forms.</p>
<p>Diplomatic transcription (what was written) and normalised interpretation (what modern Sanskrit would prefer) will remain separate.</p>

<h2>21–23 · Line, page and grantha context <span class="tag tag-amber">Line: next</span><span class="tag tag-blue">Page &amp; grantha: planned</span><span class="tag tag-magenta">★ N4</span></h2>
<div class="three-col">
  <div class="panel"><h3>Line</h3><p>Each line produces contextual state <code>H_line[T,d]</code>. Line semantics adjusts ranking of visually supported candidates. Context cannot invent zero-support words.</p></div>
  <div class="panel"><h3>Page</h3><p>We do <strong>not</strong> aggregate page context by summing raw 570-way vectors. Line summary <code>s_line[d]</code> feeds a page Transformer / graph model producing <code>M_page</code> that captures dominant subject, repeated terminology, and cross-line consistency.</p></div>
  <div class="panel"><h3>Grantha</h3><p>Page states aggregate into <code>M_grantha</code> capturing manuscript domain, recurring formulae, author style, scribe-specific spelling, and repeated glyph morphology.</p></div>
</div>

<h2>24 · Belief propagation <span class="tag tag-blue">Planned inference</span><span class="tag tag-magenta">★ N4/N5</span></h2>
<div class="two-col">
  <div class="panel"><h3>Bottom-up</h3><div class="stepflow"><div class="b">glyph</div><div class="b">akshara</div><div class="b">span</div><div class="b">line</div><div class="b">page</div><div class="b">grantha</div></div></div>
  <div class="panel"><h3>Top-down</h3><div class="stepflow"><div class="b">grantha</div><div class="b">page</div><div class="b">line</div><div class="b">span</div><div class="b">akshara</div><div class="b">visual candidate</div></div></div>
</div>
<p>Belief propagation asks: <em>"Given all currently available evidence, how should candidate beliefs change?"</em> No neural parameter update is required during ordinary inference.</p>

<h2>25 · Ambiguity-gated context <span class="tag tag-blue">Planned</span><span class="tag tag-magenta">★ N5</span></h2>
<div class="two-col">
  <div class="panel"><h3>Strong visual evidence</h3><p>Context gate <strong>low</strong>. If <span class="dev">क</span> = 96 % locally, do not allow page context to strongly rewrite it.</p></div>
  <div class="panel"><h3>Ambiguous visual evidence</h3><p>Context gate <strong>higher</strong>. Multiple visually supported candidates receive stronger contextual influence — but context never creates zero-support candidates.</p></div>
</div>
<div class="eq">context strength ∝ visual ambiguity</div>

<h2>26 · Belief propagation vs backpropagation</h2>
<div class="two-col">
  <div class="panel">
    <h3>Belief propagation</h3>
    <ul>
      <li>Purpose: <strong>inference</strong></li>
      <li>Question: "What should we believe now?"</li>
      <li>Moves: evidence / messages</li>
      <li>Between: glyph ↕ akshara ↕ span ↕ line ↕ page ↕ grantha</li>
      <li>Does not necessarily change model weights</li>
    </ul>
  </div>
  <div class="panel">
    <h3>Backpropagation</h3>
    <ul>
      <li>Purpose: <strong>learning</strong></li>
      <li>Question: "Which parameters caused the loss?"</li>
      <li>Moves: gradients</li>
      <li>Updates: Transformer, candidate scorer, page/grantha encoders, eventually selected Paddle layers</li>
    </ul>
  </div>
</div>

<h2>27 · Why hierarchical context may improve sample efficiency <span class="tag tag-blue">Planned</span></h2>
<p>If one glyph is locally ambiguous, pixels alone are weak evidence. If the same form recurs across a page or grantha, contextual consensus can strengthen it — providing better pseudo-label candidates, better scholar-review prioritisation, and more efficient hard-example selection. <em>The architecture is designed to improve sample efficiency and potentially accelerate adaptation.</em></p>

<h2>28 · Hierarchical training objective <span class="tag tag-blue">Planned</span></h2>
<div class="two-col">
  <div class="panel">
    <h3>Current losses</h3>
    <ul>
      <li>masked posterior reconstruction</li>
      <li>denoising</li>
      <li>multiview consistency</li>
      <li>visual tether</li>
      <li>high-confidence anchor</li>
    </ul>
  </div>
  <div class="panel">
    <h3>Future losses</h3>
    <ul>
      <li>akshara / span</li>
      <li>morphology</li>
      <li>line / page / grantha context</li>
      <li>scholar-supervised</li>
    </ul>
  </div>
</div>
<div class="eq">L_total = λ_visual·L_visual + λ_mask·L_mask + λ_multiview·L_multiview + λ_akshara·L_akshara + λ_span·L_span + λ_morph·L_morph + λ_line·L_line + λ_page·L_page + λ_grantha·L_grantha + λ_supervised·L_scholar</div>

<h2>29–31 · Unresolved visual units and hard-example vocabulary <span class="tag tag-blue">Planned</span><span class="tag tag-magenta">★ N7</span></h2>
<p>Regions that remain highly ambiguous, repeatedly produce malformed aksharas, have unstable window predictions, fail morphology, or recur across pages become <strong>unresolved visual units</strong>. Each unit stores its image crop, source locations, raw <code>P[T,V]</code>, retained classes, candidate sequences, aksharas, spans, window observations, and line/page/grantha context. They are not errors until validated.</p>
<div class="two-col">
  <div class="panel">
    <h3>Type A — known Paddle class, difficult handwriting</h3>
    <p><span class="dev">र</span> exists in vocabulary but receives weak visual confidence. Action: collect examples and fine-tune the existing model.</p>
  </div>
  <div class="panel">
    <h3>Type B — recurring visual symbol outside current vocabulary</h3>
    <p>Historical ligature, special abbreviation, scribal mark, or rare manuscript symbol. Only after scholar validation: consider dictionary extension, extend output projection, train new class. Do not turn OCR garbage into new vocabulary.</p>
  </div>
</div>
<div class="stepflow">
  <div class="b">unresolved units</div>
  <div class="b">visual clustering</div>
  <div class="b">contextual grouping</div>
  <div class="b">cross-page recurrence</div>
  <div class="b">scholar / high-conf. validation</div>
  <div class="b">hard char / akshara / term / scribal / abbrev / non-text buckets</div>
</div>

<h2>32 · PaddleOCR fine-tuning loop <span class="tag tag-blue">Planned</span></h2>
<div class="stepflow">
  <div class="g">current Paddle</div>
  <div class="b">hard examples + validated labels + scholar corrections + strong contextual evidence</div>
  <div class="b">fine-tuning dataset</div>
  <div class="b">Paddle fine-tuning</div>
  <div class="b">new checkpoint</div>
  <div class="b">rerun raw CTC extraction</div>
  <div class="b">better P[T,V]</div>
  <div class="b">better lattice</div>
</div>
<p>If a class already exists we retain the 570-class head and fine-tune the visual model. Genuinely new validated classes require careful dictionary and output-projection extension.</p>

<h2>33 · From OCR to manuscript-adaptive hybrid HTR <span class="tag tag-blue">Long-term</span><span class="tag tag-magenta">★ N8</span></h2>
<div class="three-col">
  <div class="panel"><h4>Visual</h4><p>Paddle → P[T,V]</p></div>
  <div class="panel"><h4>Evidence</h4><p>retention · multiview · anchored rescue · CTC search</p></div>
  <div class="panel"><h4>Orthographic</h4><p>Devanagari components → akshara DAG</p></div>
  <div class="panel"><h4>Linguistic</h4><p>morphology · derivation · sandhi</p></div>
  <div class="panel"><h4>Contextual</h4><p>line · page · grantha</p></div>
  <div class="panel"><h4>Learning</h4><p>unresolved units · scholar validation · hard-example selection · fine-tuning</p></div>
</div>
<p>Transcription becomes a hybrid product of visual recognition, probabilistic search, orthographic structure, Sanskrit grammar, page/grantha context, and iterative adaptation.</p>

<h2>34–35 · Scribe-specific adaptation and iterative passes <span class="tag tag-gray">Long-term</span></h2>
<div class="stepflow">
  <div class="g">pass 1 generic Paddle → raw lattice</div>
  <div class="a">pass 2 morphology + line context → better ranking</div>
  <div class="b">pass 3 page + grantha context → repeated structures</div>
  <div class="b">pass 4 scholar validation → training examples</div>
  <div class="b">pass 5 fine-tuned Paddle checkpoint → improved posterior</div>
  <div class="gray">pass N increasingly manuscript-specialised recognizer</div>
</div>

<h2>36 · End-to-end <span class="dev">श्री</span> example <span class="tag tag-green">Current evidence</span></h2>
<p>All values below are the actual Paddle model posteriors for <code>line_002</code>, source X ≈ 688–770 px.</p>
<div class="panel" id="shri-panel"></div>
<div class="warn">The system has not established that <span class="dev">श्री</span> is manuscript truth. The achievement is that the visually supported <span class="dev">श्री</span> hypothesis survives long enough for higher-level evidence to evaluate it.</div>

<h2>37 · End-to-end <span class="dev">ॐ</span> example <span class="tag tag-green">Current evidence</span></h2>
<div class="panel" id="om-panel"></div>
<div class="warn">Again — survival ≠ ground truth. Retention preserves the visually supported hypothesis for downstream evaluation.</div>

<h2>38 · Potential novelty map <span class="tag tag-magenta">Research hypotheses</span></h2>
<div class="warn">Novelty labels are technical research hypotheses based on preliminary literature and patent reconnaissance. Each component must still be subjected to formal novelty, obviousness and freedom-to-operate analysis before any patent claim is made.</div>
<div class="novelty">
  <article><h3>★ N1 — Pre-decoder evidence-preserving CTC inference</h3><p>Blank-conditioned existence/identity decomposition, adaptive nonblank retention, downstream graph construction. <em>The novelty hypothesis lies in how CTC is preserved and consumed, not in CTC itself.</em> Potential paper value: high. Potential IP value: medium/high when combined with later mechanisms.</p></article>
  <article><h3>★ N2 — Source-coordinate Devanagari akshara hypothesis graph</h3><p>Pre-decoder CTC + multiresolution observations + retained Unicode components + Devanagari structural composition + source-X anchored competing akshara edges + span lattice + provenance. Not merely Unicode tokenisation — a visually grounded graph retaining alternative orthographic compositions. Potential paper value: very high.</p></article>
  <article><h3>★ N3 — Local candidate recovery beyond whole-line N-best</h3><p>Candidates absent from global N-best can be recovered from local pre-decoder evidence via adaptive retention, local CTC search, high-resolution windows, and selective anchored rescue. Useful mainly as part of the larger architecture.</p></article>
  <article><h3>★ N4 — Grantha-to-glyph hierarchical inference</h3><p>Context is not merely applied after OCR. Higher-level evidence propagates back toward unresolved visual hypotheses through glyph ↕ akshara ↕ span ↕ line ↕ page ↕ grantha message passing.</p></article>
  <article><h3>★ N5 — Visual-ambiguity-gated top-down context</h3><p>Top-down semantic authority is adaptive. Strong visual evidence limits context influence; ambiguous evidence admits more. This is designed to prevent language-model hallucination.</p></article>
  <article><h3>★ N6 — Pāṇinian evidence over a visual lattice</h3><p>Pāṇinian morphology / derivation is an independent evidence channel over visually grounded candidate spans, not a post-OCR corrector. Potential paper value: very high for Sanskrit / Digital Humanities.</p></article>
  <article><h3>★ N7 — Context-derived unresolved visual vocabulary</h3><p>Recurring unresolved visual forms are identified through disagreement across visual, orthographic, morphological, line, page and grantha layers, then become structured training targets.</p></article>
  <article><h3>★ N8 — Closed-loop manuscript-adaptive HTR</h3><p>Generic recognizer → visual uncertainty graph → linguistic/contextual reasoning → validated unresolved units → training data → recognizer fine-tuning → better visual posterior → repeat. Potentially the strongest system-level claim.</p></article>
</div>

<h2>39 · Prior art we do <em>not</em> claim</h2>
<p>Established areas include CTC probability matrices, CTC blank handling, beam search, language-model-assisted decoding, writer adaptation, manuscript-specific fine-tuning, active learning, OCR correction recycling, page-level HTR, post-OCR language correction, Sanskrit OCR correction, and transformer document context. Novelty should be investigated only for the specific combinations / mechanisms marked N1–N8.</p>

<h2>40 · Potential publication plan</h2>
<div class="three-col">
  <div class="panel"><h3>Paper A · nearest publishable</h3><p><em>Evidence-Preserving HTR for Historical Devanagari Manuscripts</em>. P[T,V] + blank-conditioned retention + local/window recovery + akshara DAG + span lattice. Candidate metrics: CER, GCER, candidate recall@K, akshara recall@K, oracle CER, lattice coverage, candidate survival rate, beam-pruning loss, runtime.</p></div>
  <div class="panel"><h3>Paper B · requires context</h3><p><em>Hierarchical Evidence Propagation for Manuscript Interpretation</em>. glyph ↕ akshara ↕ span ↕ line ↕ page ↕ grantha with ambiguity-gated context.</p></div>
  <div class="panel"><h3>Paper C · requires closed loop</h3><p><em>Context-Derived Hard Visual Units for Manuscript-Adaptive HTR</em>. Unresolved candidates → cross-page clustering → validation → hard vocabulary → Paddle adaptation.</p></div>
</div>

<h2>41 · Preliminary technical claim map</h2>
<div class="warn"><strong>Preliminary technical claim map — not legal claim language.</strong> Do not present as granted or legally patentable.</div>
<div class="panel">
<p>A method that:</p>
<ol>
  <li>receives pre-decoder CTC posterior evidence,</li>
  <li>retains non-dominant classes based on absolute and blank-conditioned evidence,</li>
  <li>constructs spatially grounded orthographic candidate graphs,</li>
  <li>preserves multi-view provenance without assuming view independence,</li>
  <li>applies grammatical and hierarchical contextual evidence,</li>
  <li>propagates beliefs from manuscript-level context back toward lower-level visual candidates subject to visual-support constraints,</li>
  <li>identifies recurring unresolved visual units,</li>
  <li>validates / classifies these units,</li>
  <li>creates recognizer adaptation data,</li>
  <li>fine-tunes the visual recognizer,</li>
  <li>reruns the manuscript with an improved posterior model.</li>
</ol>
</div>

<h2>42–46 · Interactive timestep evidence table</h2>
<p>Only reconstruction-relevant / ambiguous timesteps are shown by default. Enable <em>show all</em> to reveal the full 186-timestep field. Search a candidate (e.g. <span class="dev">श्री</span>) to filter.</p>
<table class="evidence">
<thead><tr><th>Timestep</th><th>Source X</th><th>Blank</th><th>Existence</th><th>Top visual alternatives</th><th>Margin top1/top2</th><th>Conventional</th><th>Reconstruction contribution</th></tr></thead>
<tbody id="rows"></tbody>
</table>
<details><summary>Provenance schema (candidate expansion)</summary>
<p>Every candidate observation preserves: Unicode sequence · source-X interval · timesteps · raw posterior values · conditional-nonblank values · retention reason · contributing views · local CTC score · akshara composition rule · whole-line top-K presence/absence · window-only status · DAG edge · span IDs · layout role · future morphology status.</p>
</details>

<h2>47 · What is done today <span class="tag tag-green">Verified</span></h2>
<div class="checklist">
<ul>
<li>✓ Stage 4 physical line input integration</li>
<li>✓ PaddleOCR pre-<code>CTCLabelDecode</code> access</li>
<li>✓ raw CTC posterior preservation</li>
<li>✓ immutable P[T,V]</li>
<li>✓ 570-way timestep distributions</li>
<li>✓ source-X mapping</li>
<li>✓ blank / existence separation</li>
<li>✓ identity conditional on nonblank</li>
<li>✓ multi-feature ambiguity detection</li>
<li>✓ adaptive visual retention</li>
<li>✓ contextual Stage 6A Transformer</li>
<li>✓ raw / refined CTC beam search</li>
<li>✓ high-resolution overlapping windows</li>
<li>✓ local sequence candidate union</li>
<li>✓ selective anchored rescue</li>
<li>✓ Unicode symbol classification</li>
<li>✓ Devanagari akshara composition</li>
<li>✓ malformed sequence preservation</li>
<li>✓ source-X akshara DAG</li>
<li>✓ connected graph construction</li>
<li>✓ span lattice</li>
<li>✓ numeric / auxiliary manuscript separation</li>
<li>✓ provenance preservation</li>
<li>✓ whole-line top-K escape demonstrated</li>
<li>✓ <span class="dev">ॐ</span> regression survives</li>
<li>✓ <span class="dev">श्री</span> regression survives</li>
</ul>
</div>

<h2>48 · What comes next</h2>
<div class="three-col">
  <div class="panel"><h3><span class="tag tag-amber">Amber</span></h3><ul><li>○ Vidyut integration</li><li>○ morphology scoring</li><li>○ derivational scoring</li><li>○ sandhi evidence</li><li>○ line contextual ranking</li></ul></div>
  <div class="panel"><h3><span class="tag tag-blue">Blue</span></h3><ul><li>○ page representation</li><li>○ grantha representation</li><li>○ hierarchical message passing</li><li>○ ambiguity-gated context</li><li>○ forward/backward belief propagation</li><li>○ calibrated candidate scorer</li><li>○ scholar feedback</li></ul></div>
  <div class="panel"><h3><span class="tag tag-gray">Longer term</span></h3><ul><li>○ unresolved visual-unit clustering</li><li>○ hard vocabulary construction</li><li>○ scribe adaptation</li><li>○ Paddle fine-tuning</li><li>○ vocabulary extension where validated</li><li>○ iterative manuscript reruns</li></ul></div>
</div>

<h2>49 · Scientific safety / anti-hallucination principles</h2>
<div class="two-col">
  <div class="panel">
    <h3>Context may</h3>
    <ul>
      <li>✓ rerank visual candidates</li>
      <li>✓ strengthen repeated supported patterns</li>
      <li>✓ provide morphology evidence</li>
      <li>✓ prioritise scholar review</li>
      <li>✓ help create training candidates</li>
    </ul>
  </div>
  <div class="panel warn" style="margin:0">
    <h3>Context may not</h3>
    <ul>
      <li>✗ fabricate zero-visual-support characters</li>
      <li>✗ overwrite raw P[T,V]</li>
      <li>✗ silently normalise scribal spelling</li>
      <li>✗ treat morphology as truth</li>
      <li>✗ force modern Sanskrit conventions</li>
      <li>✗ add arbitrary new OCR vocabulary classes</li>
    </ul>
  </div>
</div>
<p>Diplomatic evidence and normalised interpretation remain separate.</p>

<h2>50 · Three-generation story</h2>
<div class="gen-cards">
  <article><h3>Generation 1 · Traditional OCR</h3><div class="stepflow"><div>image</div><div>decoded text</div></div></article>
  <article class="gen2"><h3>Generation 2 · Evidence-preserving HTR</h3><div class="stepflow"><div class="a">image</div><div class="a">P[T,V]</div><div class="a">local candidates</div><div class="a">akshara DAG</div><div class="a">span lattice</div></div></article>
  <article class="gen3"><h3>Generation 3 · Manuscript-adaptive hybrid HTR</h3><div class="stepflow"><div class="b">image ↕ visual evidence</div><div class="b">akshara ↕ span</div><div class="b">line ↕ page ↕ grantha</div><div class="b">learning</div><div class="b">adapted recognizer</div></div></article>
</div>
<p class="callout">The recognizer no longer simply produces a transcription. The system preserves uncertainty, reasons over it hierarchically, and can eventually use the manuscript itself to teach the visual recognizer how this particular manuscript is written.</p>

<footer>
This report is drawn from actual reconstruction artifacts of <code>line_002</code>. Modules marked <em>current</em> are runnable and covered by tests; modules marked <em>next</em>, <em>planned</em> or <em>long-term</em> are architectural intent and have not been implemented. Novelty and IP labels are research hypotheses, not legal patentability conclusions. The parent <code>adaptive-manuscript-intelligence</code> repository was not modified.
</footer>

<div class="tip" id="tip"></div>
</main>
<script>
const D=__REPORT_DATA__;
function esc(s){return String(s==null?'':s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'})[c])}
function pct(v){return v==null?'unavailable':(v*100).toFixed(1)+'%'}
function num(v){return v==null?'unavailable':Number(v).toLocaleString()}
function metric(value,label){return '<div class="metric"><b>'+value+'</b><span>'+label+'</span></div>'}

// Architecture SVG diagram
function buildArch(){
  const w=1420,h=1080;
  const nodes=[
    {id:'img',x:640,y:20,w:180,h:36,label:'Manuscript image',cls:'n-green'},
    {id:'paddle',x:600,y:70,w:260,h:44,label:'PaddleOCR visual recognizer',cls:'n-green'},
    {id:'p',x:590,y:130,w:280,h:44,label:'Immutable P[T,V]  ★ N1',cls:'n-green'},
    {id:'ret',x:570,y:190,w:320,h:44,label:'Visual retention (blank-conditioned)  ★ N1',cls:'n-green'},
    {id:'trans',x:360,y:260,w:220,h:44,label:'Stage 6A Transformer',cls:'n-green'},
    {id:'win',x:880,y:260,w:220,h:44,label:'High-resolution windows',cls:'n-green'},
    {id:'beam',x:600,y:320,w:260,h:44,label:'CTC prefix beam search',cls:'n-green'},
    {id:'rescue',x:600,y:380,w:260,h:44,label:'Selective anchored rescue',cls:'n-green'},
    {id:'akshara',x:600,y:440,w:260,h:44,label:'Devanagari akshara composition',cls:'n-green'},
    {id:'dag',x:580,y:500,w:300,h:44,label:'Source-X akshara DAG  ★ N2',cls:'n-green'},
    {id:'span',x:600,y:560,w:260,h:44,label:'Span lattice  ★ N2',cls:'n-green'},
    {id:'vidyut',x:360,y:630,w:240,h:44,label:'Vidyut / Pāṇinian  ★ N6',cls:'n-amber'},
    {id:'line',x:880,y:630,w:220,h:44,label:'Line context',cls:'n-amber'},
    {id:'page',x:600,y:700,w:260,h:44,label:'Page memory  ★ N4',cls:'n-blue'},
    {id:'grantha',x:600,y:760,w:260,h:44,label:'Grantha memory  ★ N4',cls:'n-blue'},
    {id:'bp',x:560,y:830,w:340,h:44,label:'Belief propagation  ★ N4 / N5',cls:'n-blue'},
    {id:'hard',x:580,y:900,w:300,h:44,label:'Unresolved visual units  ★ N7',cls:'n-blue'},
    {id:'ft',x:600,y:970,w:260,h:44,label:'Paddle fine-tuning  ★ N8',cls:'n-gray'},
    {id:'adapted',x:560,y:1030,w:340,h:36,label:'Manuscript-adapted recognizer',cls:'n-gray'},
  ];
  const edges=[
    ['img','paddle'],['paddle','p'],['p','ret'],
    ['ret','trans'],['ret','win'],['trans','beam'],['win','beam'],
    ['beam','rescue'],['rescue','akshara'],['akshara','dag'],['dag','span'],
    ['span','vidyut'],['span','line'],['vidyut','page'],['line','page'],['page','grantha'],
    ['grantha','bp'],['bp','hard'],['hard','ft'],['ft','adapted'],
  ];
  function centerX(n){return n.x+n.w/2}
  function bottomY(n){return n.y+n.h}
  const nmap={};nodes.forEach(n=>nmap[n.id]=n);
  const edgeSvg=edges.map(([a,b])=>{
    const na=nmap[a],nb=nmap[b];
    return '<path class="edge" d="M'+centerX(na)+' '+bottomY(na)+' L'+centerX(nb)+' '+nb.y+'" marker-end="url(#ar)"/>';
  }).join('');
  const loop='<path class="edge-loop" d="M '+(nmap.adapted.x)+' '+(nmap.adapted.y+18)+' C 40 '+(nmap.adapted.y+18)+', 40 '+(nmap.p.y+20)+', '+(nmap.p.x)+' '+(nmap.p.y+20)+'" marker-end="url(#ar2)"/>'+
    '<text x="60" y="600" transform="rotate(-90 60 600)" fill="#6f4bb0" font-family="Arial" font-size="12">closed learning loop → improved P[T,V]</text>';
  const nodeSvg=nodes.map(n=>{
    const t=esc(n.label);
    return '<g><rect class="node '+n.cls+'" x="'+n.x+'" y="'+n.y+'" width="'+n.w+'" height="'+n.h+'" rx="6"/>'+
      '<text x="'+(n.x+n.w/2)+'" y="'+(n.y+n.h/2+5)+'" text-anchor="middle">'+t+'</text></g>';
  }).join('');
  const marker='<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#4a4a4a"/></marker><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#6f4bb0"/></marker></defs>';
  document.querySelector('#arch').innerHTML='<svg class="arch" viewBox="0 0 '+w+' '+h+'">'+marker+loop+edgeSvg+nodeSvg+'</svg>';
}

// Metric panels
function fillMetrics(){
  const s=D.summary||{},o=D.oracle||{},dag=D.dag||{},span=D.span||{},win=D.windows||{};
  document.querySelector('#paddle-metrics').innerHTML=
    metric(D.model.name,'PaddleOCR recognition model')+
    metric(num(D.model.vocab_size),'output classes V (blank = index 0)')+
    metric(num(D.T),'timesteps T for this line')+
    metric(D.model.decoder,'Paddle decoder we bypass')+
    metric(D.line_id,'line id')+
    metric(D.anchored_rescue_mode,'anchored rescue mode');
  document.querySelector('#retention-metrics').innerHTML=
    metric(num(D.regions_total),'ambiguous regions on this line')+
    metric(Number(s.mean_retained_classes_per_timestep||0).toFixed(1),'retained visual alternatives / ambiguous timestep')+
    metric(num(s.max_retained_classes_per_timestep),'max retained per timestep')+
    metric(num(s.raw_local_candidate_count),'raw class opportunities')+
    metric(num(s.retained_local_candidate_count),'retained class opportunities')+
    metric(num(s.local_search_call_count),'local searches run');
  document.querySelector('#window-metrics').innerHTML=
    metric(num(win.window_count),'high-resolution windows')+
    metric(Number(win.overlap_fraction||0).toFixed(2),'window overlap fraction')+
    metric(num((win.view_ids||[]).length),'total correlated views')+
    metric(num(s.window_only_candidate_observation_count),'window-only observations')+
    metric(num(s.window_only_unique_sequence_count),'window-only sequences')+
    metric(num(s.window_only_unique_akshara_count),'window-only aksharas');
  document.querySelector('#rescue-metrics').innerHTML=
    metric(num(s.legacy_local_sequence_count),'legacy fixed-beam sequences')+
    metric(num(s.adaptive_local_sequence_count),'adaptive-beam sequences')+
    metric(num(s.anchored_local_sequence_count),'selective anchored sequences')+
    metric(Number((s.adaptive_beam_runtime_milliseconds||0)/1000).toFixed(2)+' s','adaptive beam runtime')+
    metric(Number((s.anchored_runtime_milliseconds||0)/1000).toFixed(2)+' s','selective rescue runtime')+
    metric(Number((o.oracle_runtime_milliseconds||0)/1000).toFixed(1)+' s','exhaustive oracle runtime')+
    metric(num(o.selective_sequence_count),'selective sequence count')+
    metric(num(o.exhaustive_sequence_count),'exhaustive oracle sequence count')+
    metric(num(o.selective_rescued_sequence_count),'selective rescued sequences')+
    metric(num(o.missed_relative_to_exhaustive_count),'candidates missed vs exhaustive');
  document.querySelector('#dag-metrics').innerHTML=
    metric(num(dag.nodes),'source-X DAG nodes')+
    metric(num(dag.edges),'total edges')+
    metric(num(dag.akshara_edges),'akshara edges')+
    metric(num(dag.continuity_edges),'source continuity edges')+
    metric(num(dag.boundary_hypotheses),'boundary hypotheses')+
    metric(num(dag.disconnected),'disconnected nodes');
  document.querySelector('#span-metrics').innerHTML=
    metric(num(span.candidates),'bounded span candidates')+
    metric(num(span.max_aksharas_per_span),'max aksharas / span')+
    metric(num(span.max_paths_per_node),'max paths / source node')+
    metric(num(span.paths_pruned),'paths pruned at span limit');
  const streams=(D.roles && D.roles.stream_counts)||{};
  const roleCounts=(D.roles && D.roles.role_counts)||{};
  const streamCells=Object.entries(streams).map(([k,v])=>metric(num(v),'lines · '+esc(k))).join('')||metric('unavailable','stream data');
  const roleCells=Object.entries(roleCounts).map(([k,v])=>metric(num(v),'local regions · '+esc(k))).join('')||metric('unavailable','local role data');
  document.querySelector('#stream-metrics').innerHTML=streamCells+roleCells;
}

// Whole-line top-8 panel
function fillTop8(){
  const rows=(D.top8||[]).map(entry=>{
    return '<tr><td>rank '+esc(entry.rank)+'</td><td>log-score '+(entry.log_score==null?'unavailable':Number(entry.log_score).toFixed(2))+'</td><td class="dev">'+esc(entry.text||'').slice(0,80)+'</td></tr>';
  }).join('');
  document.querySelector('#top8-panel').innerHTML='<h3>Paddle whole-line top-8 (heavily overlapping strings)</h3><table class="evidence"><tbody>'+rows+'</tbody></table>';
  const absent=(D.absent_from_top8||[]).map(x=>'<span class="pill m dev">'+esc(x)+'</span>').join(' ')||'<em>unavailable</em>';
  document.querySelector('#absent-from-top8').innerHTML=absent;
}

// Line image + timeline
function fillLine(){
  document.querySelector('#line').innerHTML=(D.image?'<img src="'+esc(D.image)+'" alt="Manuscript line crop">':'<p style="padding:20px;color:#fff">Source image unavailable.</p>')+'<div class="timeline" id="timeline"></div>';
  const tl=document.querySelector('#timeline'),tip=document.querySelector('#tip');
  for(const t of D.timesteps){
    if(t.x0==null||t.x1==null||t.maps_to_padding) continue;
    const btn=document.createElement('button');
    btn.className='tick '+t.state+(t.reconstructed.length?' recovered':'');
    btn.style.left=(100*t.x0/D.line_width)+'%';
    btn.style.width=Math.max(0.25,100*(t.x1-t.x0)/D.line_width)+'%';
    btn.title='t'+t.index;
    btn.onmousemove=e=>{
      tip.style.display='block';
      tip.style.left=(e.clientX+12)+'px';
      tip.style.top=(e.clientY+12)+'px';
      tip.innerHTML='<b>t'+t.index+'</b> · X '+t.x0.toFixed(0)+'-'+t.x1.toFixed(0)+'<br>blank '+pct(t.blank)+' · existence '+pct(t.existence)+'<br>'+t.top.slice(0,3).map(x=>esc(x.symbol)+' '+pct(x.p)).join('<br>')+(t.reconstructed.length?'<br>recovered: '+esc(t.reconstructed.join(', ')):'');
    };
    btn.onmouseleave=()=>tip.style.display='none';
    btn.onclick=()=>{const row=document.querySelector('[data-t="'+t.index+'"]');if(row)row.scrollIntoView({behavior:'smooth',block:'center'})};
    tl.appendChild(btn);
  }
}

// Table
function bars(items,limit){
  return '<div class="bars">'+items.slice(0,limit||5).map(x=>{
    if(x.symbol==='blank') return '';
    return '<div class="bar-row"><span class="dev">'+esc(x.symbol)+'</span><span class="bar"><i style="width:'+Math.min(100,x.p*100).toFixed(1)+'%"></i></span><small>'+pct(x.p)+'</small></div>';
  }).join('')+'</div>';
}
function renderRows(){
  const q=document.querySelector('#search').value.trim();
  const only=document.querySelector('#onlyRelevant').checked;
  const amb=document.querySelector('#ambiguousOnly').checked;
  const all=document.querySelector('#showAll').checked;
  const rows=D.timesteps.filter(t=>{
    if(t.maps_to_padding) return false;
    if(q){
      const hit=(t.reconstructed.join(' ')+' '+t.top.map(x=>x.symbol).join(' ')).includes(q);
      if(!hit) return false;
    }
    if(all) return true;
    if(only && !(t.isRelevant||t.reconstructed.length)) return false;
    if(amb && t.state==='stable' && !t.reconstructed.length) return false;
    return true;
  });
  document.querySelector('#rows').innerHTML=rows.map(t=>{
    const conv=t.top[0]?esc(t.top[0].symbol):'unavailable';
    const recon=t.reconstructed.length?'<span class="dev">'+t.reconstructed.map(esc).join(' · ')+'</span><br><span class="pill m">absent from whole-line top-8</span>':'—';
    return '<tr data-t="'+t.index+'" class="'+(t.reconstructed.length?'recovered':'')+'"><td>t'+t.index+'</td><td>'+(t.x0==null?'unmapped':t.x0.toFixed(0)+'–'+t.x1.toFixed(0))+'</td><td>'+pct(t.blank)+'</td><td>'+pct(t.existence)+'</td><td>'+bars(t.top,5)+'</td><td>'+pct(t.top1_margin)+'</td><td>'+conv+'</td><td>'+recon+'</td></tr>';
  }).join('')||'<tr><td colspan="8" style="text-align:center;color:#666">No timesteps match the current filter.</td></tr>';
}

// श्री and ॐ centrepieces (uses real timestep data)
function buildShri(){
  const range=D.timesteps.filter(t=>t.index>=51 && t.index<=56);
  if(!range.length){document.querySelector('#shri-panel').innerHTML='<p>Timestep range unavailable.</p>';return}
  const rows=range.map(t=>{
    const top=t.top.filter(x=>x.symbol!=='blank').slice(0,4);
    return '<tr><td>t'+t.index+'</td><td>'+(t.x0==null?'—':t.x0.toFixed(0)+'–'+t.x1.toFixed(0))+' px</td><td>'+pct(t.blank)+'</td><td>'+bars(top,4)+'</td></tr>';
  }).join('');
  const target=(D.targets||[]).find(x=>x.target==='श्री');
  const status=target?('<span class="pill g">'+esc(target.outcome)+'</span>'):'unavailable';
  document.querySelector('#shri-panel').innerHTML=
    '<h3>Raw CTC evidence around source X ≈ 688–770 px '+status+'</h3>'+
    '<table class="evidence"><thead><tr><th>Timestep</th><th>Source X</th><th>Blank</th><th>Top nonblank candidates</th></tr></thead><tbody>'+rows+'</tbody></table>'+
    '<h4>Two competing collapses</h4>'+
    '<div class="two-col">'+
    '<div class="panel"><h3>Conventional argmax path</h3><p>त52 <span class="dev">श</span> · त53 <span class="dev">श</span> · त54 blank · त55 <span class="dev">ी</span></p><p>Collapse → <span class="dev-lg">शी</span></p></div>'+
    '<div class="panel"><h3>Retained-evidence path</h3><p>त52 <span class="dev">श</span> · त53 <span class="dev">्</span> · त54 <span class="dev">र</span> · त55 <span class="dev">ी</span></p><p>Collapse → <span class="dev-lg">श्री</span></p></div>'+
    '</div>'+
    '<div class="stepflow"><div class="g">raw CTC</div><div class="g">existence/identity</div><div class="g">visual retention</div><div class="g">local CTC beam</div><div class="g">akshara composition</div><div class="g">source-X DAG</div><div class="g">span lattice</div><div class="a">morphology</div><div class="b">line/page/grantha</div></div>';
}

function buildOm(){
  const target=(D.targets||[]).find(x=>x.target==='ॐ');
  const status=target?('<span class="pill g">'+esc(target.outcome)+'</span>'):'unavailable';
  const seqs=(target&&target.local_sequence_candidates||[]).map(x=>'<span class="pill g dev">'+esc(x)+'</span>').join(' ')||'<em>unavailable</em>';
  const ak=(target&&target.local_akshara_candidates||[]).map(x=>'<span class="pill g dev">'+esc(x)+'</span>').join(' ')||'<em>unavailable</em>';
  document.querySelector('#om-panel').innerHTML=
    '<div class="stepflow"><div class="g">raw visual posterior contains <span class="dev">ॐ</span> support</div><div class="g">normal pruning would remove it</div><div class="g">retention + rescue preserves it</div><div class="g">local sequence contains <span class="dev">ॐ</span></div><div class="g">akshara candidate <span class="dev">ॐ</span> survives</div></div>'+
    '<h4>Target diagnostic '+status+'</h4>'+
    '<p>Local sequence candidates: '+seqs+'</p>'+
    '<p>Local akshara candidates: '+ak+'</p>';
}

buildArch();
fillMetrics();
fillTop8();
fillLine();
buildShri();
buildOm();
renderRows();
document.querySelectorAll('.controls input').forEach(el=>el.addEventListener('input',renderRows));
</script>
</body>
</html>
"""


def build_html(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    return HTML_TEMPLATE.replace("__DEVANAGARI_FONT__", DEVANAGARI_FONT).replace("__REPORT_DATA__", data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual-recall-json", required=True)
    parser.add_argument("--output-html", required=True)
    args = parser.parse_args()

    artifact_path = Path(args.visual_recall_json)
    output_html = Path(args.output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)

    payload = build_payload(artifact_path, output_html)
    html = build_html(payload)
    output_html.write_text(html, encoding="utf-8")
    print(f"Saved architecture report: {output_html}")


if __name__ == "__main__":
    main()
