# Paddle CTC Visual Evidence Schema

`ctc_evidence.json` is a visual-model evidence artifact. It is not a transcription
and it contains no Sanskrit lexicon, morphology, language-model, retrieval, or LLM
processing.

## Required Top-Level Fields

- `schema_version`: currently `stage5.paddle_ctc_visual_evidence.v2`. Existing
  v1 artifacts remain readable by the report and use entropy-only fallback when
  passed to the micro-crop tool.
- `line_id`, `source_image`, and `source_line_metadata`: source provenance. An L4
  run preserves its original manifest record under `source_line_metadata`.
- `model`: model name and local directory, CTC vocabulary size/hash, blank index,
  and the representation of the intercepted pre-decode tensor.
- `image`: original and recognizer dimensions, valid content ratio, padding, and
  the non-exact alignment method.
- `decoded_reference`: Paddle's ordinary CTC result, its reported score, the
  independent argmax-collapse result, and the mandatory equality check.
- `ambiguity_policy`: the independently configurable, transparent initial branch
  policy used for this run. It records parameters but never claims they are final
  or universal thresholds.
- `timesteps`: one posterior record per CTC timestep.
- `ctc_regions`: contiguous non-blank argmax emission regions. This is an aid to
  interpret decoding; it never replaces `timesteps`.
- `reproducibility`: package versions, command, timestamp, device, and Stage 5
  Git revision when available.

## Timestep Records

Every timestep includes approximate horizontal bounds, `blank_probability`,
`max_probability` (a v1 compatibility alias), `top1_probability`,
`top1_top2_margin`, `raw_entropy`, and `normalized_entropy`.
`candidates` contains dictionary symbols, their Paddle class indices, and their
`model_posterior` values. The blank class is always retained, even when it falls
outside the configured top-K or probability-mass set.

V2 adds independent existence and identity diagnostics:

- `existence_probability = 1 - blank_probability` says whether Paddle supports
  the presence of some nonblank symbol.
- `best_nonblank_probability` is the strongest nonblank class under $P_t$.
- `blank_nonblank_gap = |P_t(blank) - max_{c != blank} P_t(c)|` exposes whether
  CTC emission/existence is nearly tied.
- Nonblank identity uses $Q_t(c) = P_t(c) / (1 - P_t(blank))$ for $c != blank$,
  when existence is numerically nonzero. Blank is therefore not treated as an
  ordinary character alternative during identity analysis.
- `local_instability.existence` summarizes a centered 3, 5, or 7-timestep
  window: existence mean/min/max/range, crossings of $0.5$, near-half count, and
  direction-reversal/oscillation count.
- `local_instability.identity` records base-2 Jensen-Shannon divergence between
  neighboring $Q_t$ distributions, plus
  $min(e_t, e_{t+1}) JS(Q_t, Q_{t+1})$. It also records high-existence nonblank
  top-1 flips and identity reversals. The weighted form makes identity changes
  in mostly blank space contribute very little.
- `branch_reasons` is a list such as `small_top1_top2_margin` or
  `unstable_nonblank_identity`; `is_branch_candidate` is true when at least one
  configured reason applies. No opaque aggregate ambiguity score is stored.

The initial policy selects a timestep when any enabled condition finds high
entropy, weak top-1 support, a small top-1/top-2 margin, near-tied blank versus
best nonblank support, repeated near-half existence oscillation, or repeated
high-existence identity flips/reversals with elevated weighted identity JS.
Every threshold and count is stored in `ambiguity_policy.parameters`; they are
research defaults intended to be examined against run-level percentiles, not
claims about character correctness.

The direct PP-OCRv5 Devanagari runner in PaddleOCR 3.7.0 returns a probability-like
CTC tensor to `CTCLabelDecode`; this is recorded as `model_posterior`. The adapter
uses stable softmax only when the intercepted values are not already normalized.
Neither representation is a transcription-correctness probability.

## Alignment

PaddleX reads BGR source pixels, height-normalizes to 48 pixels, dynamically sets
recognizer width, right-pads as needed, then normalizes to `[-1, 1]`. CTC timestep
coordinates are mapped uniformly to the original line width. This mapping is
explicitly approximate (`alignment_is_exact: false`) and must not be treated as a
glyph boundary.

## Micro-Crop Evidence

`microcrop_probe_summary.json` stores compound branch-candidate source spans (or
the documented entropy-only fallback for v1 evidence) and a list of separate
overlapping observations. Each region stores its `branch_reason_counts`; each
view retains original-line crop bounds, context hypothesis, preprocessing method,
scale factor, crop file, and its own `ctc_evidence.json`. `dominant_symbol_counts`
is descriptive only: overlapping views share pixels, so their posteriors must not
be multiplied or auto-selected.