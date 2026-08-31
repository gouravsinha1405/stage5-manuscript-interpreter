# Paddle CTC Visual Evidence Schema

`ctc_evidence.json` is a visual-model evidence artifact. It is not a transcription
and it contains no Sanskrit lexicon, morphology, language-model, retrieval, or LLM
processing.

## Required Top-Level Fields

- `schema_version`: currently `stage5.paddle_ctc_visual_evidence.v3`. Existing
  v1/v2 artifacts remain readable by the report; evidence without probe fields
  uses the documented entropy fallback when passed to the micro-crop tool.
- `line_id`, `source_image`, and `source_line_metadata`: source provenance. An L4
  run preserves its original manifest record under `source_line_metadata`.
- `model`: model name and local directory, CTC vocabulary size/hash, blank index,
  complete ordered character list, and the representation of the intercepted
  pre-decode tensor.
- `raw_posterior_tensor`: immutable full $[T,V]$ posterior descriptor. New
  artifacts store values once in the referenced `raw_ctc_posterior.npy` sidecar
  with shape, dtype, blank index, dictionary hash, and direct pre-decode source.
  Reconstruction requires this full sidecar and must never infer it from
  `timesteps[].candidates`.
- `image`: original and recognizer dimensions, valid content ratio, padding, and
  the non-exact alignment method.
- `decoded_reference`: Paddle's ordinary CTC result, its reported score, the
  independent argmax-collapse result, and the mandatory equality check.
- `ambiguity_policy`: independently configurable, transparent branch and probe
  policies used for this run. It records parameters but never claims they are
  final or universal thresholds.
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
  top-1 flips, adjacent transition diagnostics, competitive switches, and
  competitive identity reversals. The weighted form makes identity changes in
  mostly blank space contribute very little.
- `branch_reasons` is a list such as `small_top1_top2_margin` or
  `competitive_identity_switch`; `is_branch_candidate` is true when at least one
  configured reason applies. `probe_reasons` and `is_probe_candidate` are a
  separate, stricter decision for obtaining new visual observations. No opaque
  aggregate ambiguity score is stored.

An identity top-1 change alone is descriptive, not instability. For an adjacent
change from $A$ to $B$, `competitive_identity_switch` requires substantial
cross-support: both $Q_t(B)$ and $Q_{t+1}(A)$ meet the stored threshold, with
high existence on both sides. `pair_competition_floor` and the four outgoing and
incoming support fields make this decision inspectable. A competitive reversal
requires two such switches in an $A -> B -> A$ pattern. Thus high-confidence
forward progression such as $A -> B -> C$ can have high JS and top-1 flips but
does not become an identity-instability branch.

The branch policy selects when any enabled posterior/existence/competitive signal
applies. The stricter probe policy selects only very weak top-1 support, extremely
small margin, severe blank/nonblank competition, repeated existence indecision,
repeated competitive switching or reversal, or four independent branch reasons.
Every threshold and count is stored in `ambiguity_policy.parameters`; they are
research defaults intended to be examined against run-level percentiles, not
claims about character correctness.

The direct PP-OCRv5 Devanagari runner in PaddleOCR 3.7.0 returns a probability-like
CTC tensor to `CTCLabelDecode`; this is recorded as `model_posterior`. The adapter
uses stable softmax only when the intercepted values are not already normalized.
Neither representation is a transcription-correctness probability.

## Reconstruction Boundary

`stage5_reconstruction` consumes only a full-posterior sidecar with a matching
ordered vocabulary hash. It keeps `raw_visual_model` beams separate from
`torch_contextual_refinement_*` beams and labels their evidence origin in every
candidate. CTC prefix-beam alternatives carry Viterbi timestep spans into a
deterministic Unicode-order akshara lattice; these are still approximate visual
provenance, not glyph boundaries or a final transcript.

The Torch refiner is residual and zero initialized. Its raw-to-refined drift is
stored in the reconstruction artifact. Training may use masked posterior,
denoising, visual tether, and high-confidence anchor losses, none of which
provide a correctness label. A multiview term is permitted only for explicit
coordinate-aligned pairs and cannot fuse overlapping crop probabilities.

The `paddle_decoder_reference` in reconstruction output preserves Paddle's
ordinary `CTCLabelDecode` text and the independent parity check. Optional Vidyut
morphology/derivation evidence is structured, reranking-only, and reports
unavailability without deleting any visual candidate. Diplomatic output remains
separate from any future normalized or interpreted reading.

## Alignment

PaddleX reads BGR source pixels, height-normalizes to 48 pixels, dynamically sets
recognizer width, right-pads as needed, then normalizes to `[-1, 1]`. Each CTC cell
first maps to recognizer X, intersects `[0, valid_width)`, and then maps only that
valid portion to original crop width. `maps_to_padding: true` cells have null crop
and source-line X estimates. This mapping is explicitly approximate
(`alignment_is_exact: false`) and must not be treated as a glyph boundary.

Micro-crop records additionally provide `source_line_x_*_estimate`: the valid crop
coordinate is divided by the preprocessing scale factor and offset by the crop's
source-line X start. `source_line_alignment_is_exact` remains false because CTC
receptive fields overlap and the resize/padding transform is approximate.

## Micro-Crop Evidence

`microcrop_probe_summary.json` stores severe probe-candidate source spans (or the
documented fallback for older evidence) and a list of separate overlapping
observations. A consolidated region records `contributing_probe_timesteps`, its
merged-gap count, and `probe_reason_counts`; each view retains original-line crop
bounds, context hypothesis, preprocessing method, scale factor, crop file, and
its own `ctc_evidence.json`. `dominant_symbol_counts` is descriptive only:
overlapping views share pixels, so their posteriors must not be multiplied or
auto-selected.