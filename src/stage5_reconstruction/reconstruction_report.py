"""Interactive HTML presentation of preserved reconstruction alternatives and provenance."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def write_reconstruction_report(result: dict[str, Any], output_path: Path) -> None:
    def beam_rows(beams: list[dict[str, Any]]) -> str:
        return "".join(f"<tr><td>{beam['rank']}</td><td><button data-sequence='{html.escape(str(beam['rank']))}'>{html.escape(beam['text'])}</button></td><td>{beam['log_score']:.4f}</td><td>{html.escape(beam['source_posterior'])}</td></tr>" for beam in beams)
    lattice = [*result["akshara_lattice"]["raw"], *result["akshara_lattice"]["refined"]]
    lattice_json = json.dumps(lattice, ensure_ascii=False).replace("</", "<\\/")
    document = f"""<!doctype html><html><head><meta charset="utf-8"><title>Evidence-preserving reconstruction</title><style>body{{font-family:Segoe UI,sans-serif;margin:24px;color:#202124}}section{{margin:22px 0}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:5px;text-align:left;font-size:13px}}button{{cursor:pointer}}#provenance{{white-space:pre-wrap;background:#eef4f6;border-left:4px solid #1f6f8b;padding:12px;min-height:80px}}</style></head><body>
<h1>Evidence-preserving line reconstruction</h1><p>Raw Paddle posteriors are immutable. Contextual-refined values are model beliefs, not correctness probabilities; source X is approximate.</p>
<section><h2>Stage 6A Tensor Contract</h2><pre>{html.escape(json.dumps({'feature_contract': result['feature_contract'], 'refiner': result['model']['refiner'], 'feature_artifact': result.get('reconstruction_feature_tensor')}, ensure_ascii=False, indent=2))}</pre></section>
<section><h2>Paddle Decoder Reference</h2><p>Ordinary Paddle <code>CTCLabelDecode</code> output: <code>{html.escape(result['paddle_decoder_reference']['paddle_top1_text'])}</code>. Reported model score: {result['paddle_decoder_reference']['paddle_reported_score']:.4f}. Independent CTC collapse parity: {result['paddle_decoder_reference']['ctc_collapse_matches_paddle']}.</p></section>
<section><h2>Diplomatic and Normalized</h2><p>Diplomatic candidate: <code>{html.escape(result['diplomatic_reconstruction']['candidate_text'])}</code> (not final). Normalized/interpreted candidate: <code>{html.escape(str(result['normalized_interpreted_reconstruction']['candidate_text']))}</code>.</p></section>
<section><h2>Raw CTC N-best</h2><table><tr><th>Rank</th><th>Unicode sequence</th><th>Log score</th><th>Evidence origin</th></tr>{beam_rows(result['raw_ctc_nbest'])}</table></section>
<section><h2>{html.escape(result['model']['refiner']['refinement_state'])} Refined CTC N-best</h2><table><tr><th>Rank</th><th>Unicode sequence</th><th>Log score</th><th>Evidence origin</th></tr>{beam_rows(result['refined_ctc_nbest'])}</table></section>
<section><h2>Akshara Provenance</h2><div id="provenance">Select a beam rank to inspect its aksharas, source CTC timestep spans, approximate X, branch/probe causes, and composition status.</div></section>
<section><h2>Span and Grammar Evidence</h2><pre>{html.escape(json.dumps(result['span_lattice'], ensure_ascii=False, indent=2))}</pre></section>
<script>const lattice={lattice_json}; for(const button of document.querySelectorAll('button[data-sequence]')){{button.addEventListener('click',()=>{{const rank=button.dataset.sequence;document.getElementById('provenance').textContent=JSON.stringify(lattice.filter(item=>item.source_sequence_id.endsWith('beam-'+rank)),null,2);}});}}</script>
</body></html>"""
    output_path.write_text(document, encoding="utf-8")
