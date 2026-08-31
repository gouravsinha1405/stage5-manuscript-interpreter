"""Create a compact, standalone HTML explanation of a Stage 6B evidence artifact."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
from typing import Any


DEVANAGARI_FONT = "Nirmala UI, Noto Serif Devanagari, Mangal, serif"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an evidence-first visual reconstruction report.")
    parser.add_argument("--visual-recall-json", required=True, type=Path)
    parser.add_argument("--output-html", required=True, type=Path)
    parser.add_argument("--max-regions", type=int, default=5)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def relative_asset(output: Path, asset: Path) -> str:
    return Path(Path.cwd().joinpath(asset).resolve()).relative_to(output.parent.resolve()).as_posix() if asset.is_relative_to(output.parent.resolve()) else asset.name


def likelihood(text: str, beams: list[str]) -> bool:
    return any(text and text in beam for beam in beams)


def state(record: dict[str, Any]) -> str:
    if record.get("is_probe_candidate"):
        return "critical"
    if record.get("is_branch_candidate"):
        return "ambiguous"
    return "stable"


def candidate_support(region: dict[str, Any], candidate: dict[str, Any]) -> list[int]:
    indices: set[int] = set()
    for span in candidate.get("source_timestep_spans", []):
        indices.update(range(int(span["source_timestep_start"]), int(span["source_timestep_end"]) + 1))
    return sorted(indices)


def report_payload(artifact: dict[str, Any], artifact_path: Path, output_html: Path, max_regions: int) -> dict[str, Any]:
    root = artifact_path.parent
    full_path = root / "full_line" / "ctc_evidence.json"
    full_evidence = read_json(full_path) if full_path.exists() else {"timesteps": []}
    image_path = Path(artifact["source_stage5_evidence"]).parent / Path(read_json(Path(artifact["source_stage5_evidence"]))["source_image"]).name
    if not image_path.exists():
        image_path = root / "full_line" / "crop.png"
    copied_image = output_html.parent / "manuscript_line.png"
    copied_image.parent.mkdir(parents=True, exist_ok=True)
    if image_path.exists():
        shutil.copy2(image_path, copied_image)
    top8 = [item["text"] for item in artifact.get("whole_line_top8", [])]
    regions = artifact.get("ambiguous_regions", [])
    local_roles = artifact.get("local_region_roles", [])
    relevant_timesteps = {index for region in regions for candidate in region["candidate_observations"] for index in candidate_support(region, candidate)}
    reconstructed_timesteps = {index for region in regions for candidate in region["candidate_observations"] if not likelihood(candidate["unicode_sequence"], top8) for index in candidate_support(region, candidate)}
    retention: dict[int, list[dict[str, Any]]] = {}
    reconstructed_by_timestep: dict[int, set[str]] = {}
    for region in regions:
        region_data = region["region"]
        source_indices = [
            int(item["timestep"])
            for item in full_evidence.get("timesteps", [])
            if not item.get("maps_to_padding")
            and item.get("source_line_x_start_estimate") is not None
            and item.get("source_line_x_end_estimate") is not None
            and float(item["source_line_x_end_estimate"]) >= float(region_data["source_x_start"])
            and float(item["source_line_x_start_estimate"]) <= float(region_data["source_x_end"])
        ]
        for search in region.get("local_searches", []):
            if not search["search_id"].startswith("full_line:") or "adaptive_timestep_retention" not in search:
                continue
            for source_index, item in zip(source_indices, search["adaptive_timestep_retention"]):
                retention.setdefault(source_index, []).append(item)
        for candidate in region["candidate_observations"]:
            if likelihood(candidate["unicode_sequence"], top8):
                continue
            for index in candidate_support(region, candidate):
                reconstructed_by_timestep.setdefault(index, set()).add(candidate["unicode_sequence"])
    timesteps = []
    for item in full_evidence.get("timesteps", []):
        index = int(item["timestep"])
        local = retention.get(index, [])
        retained = local[0].get("retained_candidates", []) if local else []
        visible = list(item.get("candidates", []))[:5]
        retained_symbols = {entry["symbol"] for entry in retained}
        existing = {entry.get("symbol") for entry in visible}
        visible.extend(entry for entry in retained if entry["symbol"] not in existing and entry["symbol"] in "".join(reconstructed_by_timestep.get(index, set())))
        nonblank_top = [entry for entry in visible if entry.get("class_index") != 0 and entry.get("symbol", "") != "blank"]
        nonblank_retained = [entry for entry in retained if entry.get("class_index") != 0 and entry["symbol"] != "blank"]
        conventional_symbol = next((entry.get("symbol") for entry in item.get("candidates", []) if entry.get("class_index") == 0 or entry.get("class_index", -1) > 0), None)
        local_role = next((entry.get("local_role", "UNKNOWN") for entry in local_roles if float(entry["source_x_start"]) <= float(item.get("source_line_x_end_estimate") or -1) and float(entry["source_x_end"]) >= float(item.get("source_line_x_start_estimate") or -1)), "UNKNOWN")
        timesteps.append({
            "index": index,
            "x0": item.get("source_line_x_start_estimate"),
            "x1": item.get("source_line_x_end_estimate"),
            "blank": round(float(item.get("blank_probability", 0.0)), 6),
            "state": state(item),
            "top": [{"symbol": entry.get("symbol", ""), "p": round(float(entry.get("model_posterior", entry.get("probability", entry.get("raw_probability", 0.0)))), 6), "conditional": entry.get("conditional_nonblank_probability")} for entry in nonblank_top],
            "retained": [{"symbol": entry["symbol"], "p": round(float(entry["raw_probability"]), 6), "conditional": entry.get("conditional_nonblank_probability"), "reasons": entry.get("retention_reasons", [])} for entry in nonblank_retained],
            "isRelevant": index in relevant_timesteps,
            "reconstructed": sorted(reconstructed_by_timestep.get(index, set())),
            "conventional": conventional_symbol or "unavailable",
            "kept": bool(retained_symbols),
            "role": local_role,
        })
    cards = []
    for region in regions:
        observations = region["candidate_observations"]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for candidate in observations:
            grouped.setdefault(candidate["unicode_sequence"], []).append(candidate)
        alternatives = []
        for text, values in grouped.items():
            if not text or likelihood(text, top8):
                continue
            alternatives.append({
                "text": text,
                "views": sorted({value["view_id"] for value in values}),
                "timesteps": sorted({index for value in values for index in candidate_support(region, value)}),
                "aksharas": sorted({akshara["akshara_text"] for value in values for akshara in value.get("aksharas", [])}),
                "origins": sorted({value["origin"] for value in values}),
            })
        if alternatives:
            diagnostic = region["recall_diagnostic"]
            cards.append({"region": diagnostic["region_index"], "x0": diagnostic["source_x_start"], "x1": diagnostic["source_x_end"], "role": next((entry.get("local_role", "UNKNOWN") for entry in artifact.get("local_region_roles", []) if entry["region_index"] == diagnostic["region_index"]), "UNKNOWN"), "alternatives": alternatives[:8], "ordinary": sorted({candidate["unicode_sequence"] for candidate in observations if likelihood(candidate["unicode_sequence"], top8)})[:4]})
    cards.sort(key=lambda card: (-len(card["alternatives"]), card["x0"]))
    dag = artifact.get("source_x_akshara_dag", {})
    spans = artifact.get("visual_span_lattice", {})
    summary = artifact.get("adaptive_recall_summary", {})
    return {
        "image": copied_image.name if copied_image.exists() else None,
        "lineWidth": max((float(item.get("x1") or 0) for item in timesteps), default=1),
        "summary": {"vocab": artifact.get("raw_posterior_reference", {}).get("shape", [0, 0])[-1], "meanRetained": summary.get("mean_retained_classes_per_timestep"), "recovered": summary.get("adaptive_local_sequence_count"), "aksharas": summary.get("akshara_candidate_count"), "windowOnly": summary.get("window_only_unique_sequence_count")},
        "timesteps": timesteps,
        "cards": cards[:max_regions],
        "targets": artifact.get("requested_visual_target_diagnostics", []),
        "roles": local_roles,
        "streams": artifact.get("local_context_streams", {}),
        "dag": {"nodes": len(dag.get("nodes", [])), "edges": dag.get("akshara_edge_count", 0), "disconnected": len(dag.get("disconnected_node_ids", [])), "boundaries": len(dag.get("boundary_hypotheses", []))},
        "spans": {"count": len(spans.get("span_candidates", [])), "pruning": spans.get("pruning", {})},
        "fullTight": artifact.get("full_vs_tight_recognition", {}),
        "top8": top8,
        "disclaimer": "This report visualizes model-supported hypotheses. Posterior probability is model belief, not transcription correctness probability. Recovered Sanskrit-looking candidates are not treated as ground truth; grammar, morphology, line, page, and manuscript evidence are subsequent layers.",
    }


def build_html(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    document = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Visual Posterior Retention</title><style>
:root{--ink:#1b2421;--paper:#f5f2ea;--panel:#fffdf8;--line:#d7d1c4;--muted:#66706b;--blue:#1e6685;--amber:#b56a12;--red:#b43e32;--violet:#6549a0;--green:#52795e}*{box-sizing:border-box}body{margin:0;background:linear-gradient(120deg,#f5f2ea,#e9f0ed);color:var(--ink);font:15px Georgia,serif;line-height:1.45}main{max-width:1450px;margin:auto;padding:28px}h1,h2,h3{font-family:Arial,sans-serif;letter-spacing:0;margin:0 0 10px}h1{font-size:34px}h2{font-size:21px;margin-top:34px}h3{font-size:16px}.lede{max-width:850px;color:#46524c;font-size:17px}.grid{display:grid;grid-template-columns:repeat(6,minmax(120px,1fr));gap:10px;margin:20px 0}.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:7px;box-shadow:0 3px 14px #54605a11}.metric{padding:15px;min-height:112px}.metric b{display:block;font:700 27px Arial,sans-serif;color:var(--blue)}.metric span{color:var(--muted);font:12px Arial,sans-serif;text-transform:uppercase}.panel{padding:18px;margin:15px 0}.line-wrap{position:relative;background:#d8d2c5;border:1px solid var(--line);overflow:hidden}.line-wrap img{width:100%;display:block;filter:contrast(1.03)}.timeline{height:28px;position:relative;background:#25322d}.tick{position:absolute;top:3px;height:22px;cursor:pointer;border-radius:2px;min-width:2px}.stable{background:#6da879}.ambiguous{background:#db9a38}.critical{background:#d75444}.recovered{outline:2px solid #9b7ed2;outline-offset:-2px}.tip{position:fixed;display:none;z-index:5;background:#18211e;color:#fff;padding:9px 11px;border-radius:5px;font:12px Arial,sans-serif;max-width:260px}.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap;font-family:Arial,sans-serif}.controls input{accent-color:var(--blue)}.controls input[type=search]{padding:7px;border:1px solid var(--line);border-radius:4px;min-width:220px}.evidence{width:100%;border-collapse:collapse;font-size:13px}.evidence th{position:sticky;top:0;background:#e8eee9;font-family:Arial,sans-serif;text-align:left}.evidence td,.evidence th{border-bottom:1px solid var(--line);padding:10px;vertical-align:top}.dev{font-family:__DEVANAGARI_FONT__;font-size:21px}.bars{min-width:180px}.bar-row{display:grid;grid-template-columns:28px 1fr 45px;gap:5px;align-items:center;margin:3px 0}.bar{height:7px;background:#d6ded9;border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--blue)}.bar.recon i{background:var(--violet)}.pill{display:inline-block;border:1px solid #c7c1b5;border-radius:999px;padding:2px 7px;margin:1px;font:11px Arial,sans-serif}.recon-pill{border-color:#a58bd4;color:#573b90}.region-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}.region{border-top:4px solid var(--amber)}details{margin-top:10px}summary{cursor:pointer;font-family:Arial,sans-serif;color:var(--blue)}.flow{display:grid;grid-template-columns:repeat(6,1fr);gap:6px;text-align:center;font-family:Arial,sans-serif;font-size:12px}.flow div{background:#e5ece7;padding:10px 5px;border-radius:4px}.flow div:after{content:'>';float:right;color:var(--muted)}.flow div:last-child:after{content:''}.note{background:#e9e4f4;border-left:4px solid var(--violet);padding:13px}.role-main{color:var(--green)}.role-aux{color:var(--amber)}.hidden{display:none}footer{margin:35px 0 10px;padding:18px;border-top:2px solid var(--red);font-style:italic}@media(max-width:900px){main{padding:16px}.grid{grid-template-columns:repeat(2,1fr)}.flow{grid-template-columns:repeat(3,1fr)}.evidence{font-size:12px}.evidence th:nth-child(7),.evidence td:nth-child(7){display:none}}
</style></head><body><main>
<header><p class="pill">Evidence-first reconstruction report</p><h1>Visual Posterior Retention</h1><p class="lede">Instead of committing to one character at every timestep, this experiment preserves a small set of visually defensible alternatives. Local CTC search reconstructs coherent symbol and akshara hypotheses from those alternatives. The output is a hypothesis space for later reasoning, not a corrected transcription.</p></header>
<section class="grid" id="summary"></section>
<section><h2>Manuscript Line and Interactive Timeline</h2><div class="panel"><p>Green means stable evidence, amber marks ambiguity, red marks probe-level ambiguity, and a violet outline marks evidence used by a hypothesis absent from conventional whole-line top-8 decoding. Hover or click a band to inspect its evidence row.</p><div class="line-wrap" id="line"></div><div class="timeline" id="timeline"></div></div></section>
<section><h2>Why Ordinary Decoding Misses Things</h2><div class="panel"><div class="flow"><div>Raw posterior</div><div>Top path favors blank</div><div>Weak middle symbol drops</div><div>Adaptive retention</div><div>Local CTC path</div><div>Akshara/span survives</div></div><p class="note">The reconstruction path does not force a lower-probability candidate to become the answer. It prevents that visually supported path from being removed before later evidence can evaluate it.</p></div></section>
<section><h2>Recovered Visual Hypotheses</h2><div class="region-grid" id="regions"></div></section>
<section><h2>Timestep Evidence</h2><div class="panel"><div class="controls"><label><input type="checkbox" id="ambiguous" checked> ambiguous only</label><label><input type="checkbox" id="relevant" checked> reconstruction-relevant</label><label><input type="checkbox" id="stable"> stable timesteps</label><label><input type="checkbox" id="auxiliary"> auxiliary regions</label><label>Search <input id="search" type="search" placeholder="candidate, e.g. a visual hypothesis"></label></div><p>Conditional nonblank probability answers: if a symbol exists at this timestep, how plausible is this symbol? It keeps blank-dominant positions inspectable without pretending they emitted a character.</p><div style="overflow:auto"><table class="evidence"><thead><tr><th>Timestep</th><th>Source X</th><th>Blank</th><th>Top visual alternatives</th><th>Given nonblank</th><th>Retention</th><th>Conventional</th><th>Reconstruction</th></tr></thead><tbody id="rows"></tbody></table></div></div></section>
<section><h2>Source-X Candidate Lattice</h2><div class="grid" id="lattice"></div><div class="panel"><p>A connected source-coordinate akshara DAG carries each edge’s local visual score components, view support, composition provenance, and layout role. The span lattice creates bounded visual multi-akshara paths with competing boundary-present and boundary-absent hypotheses. No dictionary, grammar, page, or granth score is populated at this stage.</p></div></section>
<section><h2>Local Roles and Context Streams</h2><div class="panel" id="roles"></div></section>
<section><h2>Glossary</h2><div class="panel"><p><b>Blank:</b> CTC’s no-emitted-symbol class. <b>Existence probability:</b> $1-P(blank)$. <b>Conditional nonblank probability:</b> likelihood of a symbol if the timestep contains a symbol at all. <b>Visual retention:</b> preserving meaningful alternatives instead of taking only the highest class. <b>Local CTC search:</b> coherent paths without Cartesian expansion. <b>Akshara:</b> a composed Devanagari orthographic unit. <b>Span lattice:</b> connected, visually supported multi-akshara hypotheses.</p></div></section>
<footer id="disclaimer"></footer><div class="tip" id="tip"></div>
</main><script>const D=__REPORT_DATA__;
const pct=n=>n==null?'unavailable':(n*100).toFixed(1)+'%';const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const metric=(v,l)=>`<div class="card metric"><b>${{v??'unavailable'}}</b><span>${{l}}</span></div>`;
document.querySelector('#summary').innerHTML=metric(D.summary.vocab+' symbols','raw CTC vocabulary / timestep')+metric(Number(D.summary.meanRetained).toFixed(1),'visual candidates / ambiguous timestep')+metric(D.summary.recovered,'local hypotheses preserved')+metric(D.summary.aksharas,'akshara alternatives')+metric(D.summary.windowOnly,'window-only alternatives')+metric(D.targets.filter(x=>x.outcome==='visually_retained_and_preserved').map(x=>x.target).join(' · ')||'unavailable','visual regressions preserved');
document.querySelector('#line').innerHTML=D.image?`<img src="${{esc(D.image)}}" alt="Manuscript line crop">`:'<p>Source image unavailable.</p>';
const tip=document.querySelector('#tip'),timeline=document.querySelector('#timeline');
for(const t of D.timesteps){{if(t.x0==null||t.x1==null)continue;const band=document.createElement('button');band.className='tick '+t.state+(t.reconstructed.length?' recovered':'');band.style.left=(100*t.x0/D.lineWidth)+'%';band.style.width=Math.max(.25,100*(t.x1-t.x0)/D.lineWidth)+'%';band.ariaLabel='Timestep '+t.index;band.onmousemove=e=>{{tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';tip.innerHTML=`<b>t${{t.index}}</b> · X ${{t.x0.toFixed(0)}}-${{t.x1.toFixed(0)}}<br>blank ${{pct(t.blank)}}<br>${{t.top.slice(0,3).map(x=>esc(x.symbol)+' '+pct(x.p)).join('<br>')}}<br>${{t.reconstructed.length?'used by '+esc(t.reconstructed.join(', ')):''}`}};band.onmouseleave=()=>tip.style.display='none';band.onclick=()=>document.querySelector('[data-t="'+t.index+'"]').scrollIntoView({{behavior:'smooth',block:'center'}});timeline.append(band)}}
function bars(items,conditional=false){{return '<div class="bars">'+items.slice(0,5).map(x=>{{const p=conditional?x.conditional:x.p;if(p==null)return '';return `<div class="bar-row"><span class="dev">${{esc(x.symbol)}}</span><span class="bar ${{x.reconstructed?'recon':''}}"><i style="width:${{Math.min(100,p*100)}}%"></i></span><small>${{pct(p)}}</small></div>`}}).join('')+'</div>'}}
function renderRegions(){{document.querySelector('#regions').innerHTML=D.cards.map(c=>`<article class="panel region" data-region="${{c.region}}"><h3>Region X ${{c.x0.toFixed(0)}}-${{c.x1.toFixed(0)}} <span class="pill">${{esc(c.role)}}</span></h3><p>Visual hypotheses absent from conventional whole-line top-8.</p>${{c.alternatives.slice(0,4).map(a=>`<div><span class="dev">${{esc(a.text)}}</span> <span class="pill recon-pill">preserved</span><br><small>timesteps ${{a.timesteps.join(', ')||'unavailable'}} · views ${{a.views.join(', ')}} · aksharas ${{a.aksharas.map(esc).join(', ')||'unresolved'}}</small></div>`).join('')}}<details><summary>Provenance</summary><p>Source interval: ${{c.x0.toFixed(1)}}-${{c.x1.toFixed(1)}}. Each observation retains individual view provenance and local CTC scores; correlated probabilities were not multiplied.</p></details></article>`).join('')||'<p>No recovered candidates available.</p>'}}
function renderRows(){{const q=document.querySelector('#search').value.trim();const a=document.querySelector('#ambiguous').checked,r=document.querySelector('#relevant').checked,s=document.querySelector('#stable').checked;const rows=D.timesteps.filter(t=>{{if(q&&!t.reconstructed.join(' ').includes(q)&&!t.top.some(x=>x.symbol.includes(q)))return false;if(s)return true;return (a&&t.state!=='stable')||(r&&t.isRelevant)}});document.querySelector('#rows').innerHTML=rows.map(t=>`<tr data-t="${{t.index}}" class="${{t.reconstructed.length?'recovered':''}}"><td>t${{t.index}}</td><td>${{t.x0==null?'unmapped':t.x0.toFixed(0)+'-'+t.x1.toFixed(0)}}</td><td>${{pct(t.blank)}}</td><td>${{bars(t.top)}}</td><td>${{bars(t.retained,true)}}</td><td>${{t.retained.length?'<span class="pill">KEEP '+t.retained.map(x=>esc(x.symbol)).join(' ')+'</span>':'unavailable'}}</td><td>${{esc(t.conventional)}}</td><td>${{t.reconstructed.length?'<span class="dev">'+t.reconstructed.map(esc).join(' · ')+'</span><br><span class="pill recon-pill">whole-line top-8 absent</span>':'-'}}</td></tr>`).join('')}}
renderRegions();renderRows();document.querySelectorAll('.controls input').forEach(x=>x.addEventListener('input',renderRows));
document.querySelector('#auxiliary').addEventListener('input',event=>{{if(event.target.checked){{document.querySelector('#stable').checked=true;renderRows();for(const row of document.querySelectorAll('#rows tr')){{const timestep=D.timesteps.find(item=>String(item.index)===row.dataset.t);row.hidden=!timestep||timestep.role==='MAIN_TEXT'}}}}else{{document.querySelector('#stable').checked=false;renderRows()}}}});
document.querySelector('#lattice').innerHTML=metric(D.dag.nodes,'source-X DAG nodes')+metric(D.dag.edges,'akshara edges')+metric(D.dag.boundaries,'boundary hypotheses')+metric(D.spans.count,'bounded span candidates')+metric(D.dag.disconnected,'disconnected DAG nodes')+metric(D.spans.pruning.max_paths_per_node??'unavailable','path cap / source node');
const roles=D.roles.map(r=>`<span class="pill ${{r.local_role==='MAIN_TEXT'?'role-main':'role-aux'}}">X ${{r.source_x_start.toFixed(0)}}-${{r.source_x_end.toFixed(0)}}: ${{esc(r.local_role)}} (${{Number(r.role_confidence).toFixed(2)}})</span>`).join('');document.querySelector('#roles').innerHTML='<p><b>LINGUISTIC_MAIN_TEXT_STREAM</b> may proceed to later context. <b>AUXILIARY_MANUSCRIPT_STREAM</b> remains preserved but is not sent to Sanskrit context.</p>'+roles;
document.querySelector('#disclaimer').textContent=D.disclaimer;
</script></body></html>"""
    return document.replace("__DEVANAGARI_FONT__", DEVANAGARI_FONT).replace("{{", "{").replace("}}", "}").replace("__REPORT_DATA__", data)


def main() -> None:
    args = parse_args()
    artifact_path = args.visual_recall_json.resolve()
    output_html = args.output_html.resolve()
    payload = report_payload(read_json(artifact_path), artifact_path, output_html, args.max_regions)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(build_html(payload), encoding="utf-8")
    print(f"Saved evidence-first report: {output_html}")


if __name__ == "__main__":
    main()