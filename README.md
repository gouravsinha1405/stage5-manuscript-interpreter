# Stage 5 OCR Comparison and Visual Evidence

Standalone Stage 5 workspace for comparing Adaptive Manuscript Intelligence HTR
with PaddleOCR on the same Stage 4 line crops. This workspace consumes Adaptive
artifacts but does not write into the Adaptive repository.

## OCR Comparison

1. `run_adaptive_htr.py` copies a selected external Stage 4 `L4` directory into
   `comparison_runs/` and runs Adaptive HTR against that local copy.
2. `run_paddle_ocr.py` runs PaddleOCR once per copied line crop and normalizes its
   output locally.
3. `compare_results.py` evaluates candidates using provider-native signals,
   script validity, blank-output checks, and agreement.

The selector never concatenates disagreeing OCR results. Its scores are triage
evidence, not claims of transcription correctness.

## Setup

```powershell
cd "D:\manuscript_experiments\stage 5"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .

python -m venv .venv-paddle
.\.venv-paddle\Scripts\Activate.ps1
python -m pip install -r requirements-paddle.txt
```

Adaptive TrOCR is run from the Python environment that contains its model
dependencies. Paddle research utilities must run from `.venv-paddle`.

## PaddleOCR Over Adaptive Line Crops

The batch runner copies selected Stage 4 `L4` folders into this workspace and
initializes PaddleOCR once.

```powershell
.\.venv-paddle\Scripts\python.exe .\run_paddle_on_stage4_batch.py `
  --stage4-batch "D:\manuscript_experiments\adaptive-manuscript-intelligence\artifacts\stage4_pdf_20260827_121644" `
  --run-name hastasanjivani_all_pages
```

Use `--max-pages 1` for a smoke test. The local Paddle artifact is
`comparison_runs/<run-name>/paddle/paddle_batch_manifest.json`.

## Excel Comparison

For a run containing Adaptive HTR and PaddleOCR output, export page-by-page
crop images, readings, quality evidence, and review state:

```powershell
python -m pip install -r requirements-export.txt
python .\export_side_by_side_excel.py `
  --run-dir .\comparison_runs\hastasanjivani_page_001
```

For all copied manuscript crops:

```powershell
python .\run_adaptive_on_stage4_batch.py `
  --paddle-run-dir .\comparison_runs\hastasanjivani_all_pages `
  --adaptive-root "D:\manuscript_experiments\adaptive-manuscript-intelligence"

python .\export_full_manuscript_excel.py `
  --run-dir .\comparison_runs\hastasanjivani_all_pages
```

## Paddle Visual Evidence Research Layer

`paddle_ctc_probe.py` preserves the direct Devanagari PP-OCRv5 CTC recognition
output before Paddle's `CTCLabelDecode` turns it into a string. It does not run
detection because its input is already a Stage 4 line crop. It performs no
Sanskrit correction, reconstruction, morphology, retrieval, or LLM processing.

The tool refuses to write an artifact unless blank/repeat CTC collapse of the
extracted output exactly matches Paddle's regular decoded result.

```powershell
cd "D:\manuscript_experiments\stage 5"
.\.venv-paddle\Scripts\python.exe .\paddle_ctc_probe.py `
  --image .\comparison_runs\hastasanjivani_all_pages\inputs\page_001\L4\lines\line_001.png `
  --output-dir .\research_runs\ctc_probe_example `
  --top-k 8 --probability-mass 0.95 --max-candidates 16
```

For a complete Stage 4 page, preserving its source-line manifest metadata:

```powershell
.\.venv-paddle\Scripts\python.exe .\paddle_ctc_probe.py `
  --l4-dir .\comparison_runs\hastasanjivani_all_pages\inputs\page_001\L4 `
  --output-dir .\research_runs\page_001_ctc `
  --top-k 8 --probability-mass 0.95 --max-candidates 16
```

Each line artifact contains `ctc_evidence.json`, `summary.json`, an approximate
visual-uncertainty overlay, and an inspectable HTML timestep report. The v3
artifact stores a transparent multi-feature ambiguity state for every timestep:
entropy, top-1 posterior, top-1/top-2 margin, blank/symbol competition,
symbol-existence probability, and CTC-aware local existence and identity
instability. Blue bars along the overlay's top edge mark cheap posterior branch
candidates; dark-red ticks mark the stricter set selected for expensive visual
micro-crop probing. The HTML hover readout shows the exact stored reason lists.
Use
`--store-full-posterior` to retain every vocabulary posterior instead of only
the top-K / probability-mass candidate set.

The branch policy is an OR of independently configurable diagnostic conditions.
Defaults are deliberately initial research heuristics, not correctness thresholds:
`--branch-entropy-threshold 0.67`, `--branch-top1-threshold 0.55`,
`--branch-margin-threshold 0.10`, `--branch-blank-gap-threshold 0.10`, and local
instability over `--ambiguity-window-size 5` (supported values: 3, 5, 7). A
threshold/count condition can be disabled with `off`, for example
`--branch-entropy-threshold off`. Batch `probe_run_summary.json` records feature
percentiles (50, 75, 90, 95, 99) for data-driven inspection; it does not choose
new thresholds automatically. Identity top-1 changes and large identity JS remain
descriptive only. An identity branch requires a competitive switch, where both the
outgoing and incoming symbols retain substantial cross-support across an adjacent
transition, or a competitive `A -> B -> A` reversal.

See [docs/paddle_ctc_visual_evidence_schema.md](docs/paddle_ctc_visual_evidence_schema.md)
for the JSON contract, coordinate provenance, and probability interpretation.

## Evidence-Preserving Reconstruction Experiment

New visual-evidence artifacts also retain the complete ordered Paddle vocabulary
and an immutable `raw_ctc_posterior.npy` sidecar. The sidecar is the $[T,V]$
pre-decoder Paddle posterior captured during the original OCR call; it is not
derived from the inspected top-K candidates and is mandatory for reconstruction.
It remains unchanged by every downstream model.

`run_reconstruction.py` produces two separate true CTC prefix-beam lattices:
one from raw Paddle evidence and one from a residual Torch Transformer refiner.
Both retain Unicode sequence alternatives, Viterbi timestep spans, deterministic
Unicode-order Devanagari akshara composition, approximate visual coordinates,
branch/probe reasons, and optional non-destructive Vidyut evidence. It writes a
JSON artifact and an interactive report; neither output is a final transcription
or a normalized Sanskrit reading.

```powershell
.\.venv-paddle\Scripts\python.exe .\run_reconstruction.py `
  --evidence-json .\research_runs\page_002_ctc_v4\line_002\ctc_evidence.json `
  --output-dir .\reconstruction_runs\line_002_initial `
  --d-model 128 --layers 2 --heads 4 --beam-width 16 --nbest 8 --device cpu
```

The initial refiner has a zero-initialized correction head, so its posterior is
near identity with raw evidence before training. A self-supervised experiment
can train only against preserved visual distributions:

```powershell
.\.venv-paddle\Scripts\python.exe .\train_contextual_refiner.py `
  --evidence-dir .\research_runs\page_002_ctc_v4 `
  --output-dir .\reconstruction_runs\page_002_self_supervised_initial `
  --epochs 1 --device cpu
```

The training summary records masked-distribution, denoising, visual-tether, and
high-confidence-anchor losses independently. It records multiview loss as zero
unless explicitly coordinate-aligned correlated views are supplied; crop views
are never posterior-fused. Load the resulting checkpoint only for a separate
comparison lattice:

```powershell
.\.venv-paddle\Scripts\python.exe .\run_reconstruction.py `
  --evidence-json .\research_runs\page_002_ctc_v4\line_002\ctc_evidence.json `
  --output-dir .\reconstruction_runs\line_002_after_self_supervised `
  --checkpoint .\reconstruction_runs\page_002_self_supervised_initial\contextual_refiner.pt
```

Vidyut is an optional structured evidence boundary. When unavailable, the
artifact records that state and retains all visual candidates; grammar evidence
never deletes a candidate or substitutes a reading.

## Stage 6A Contextual Evidence Tensor

Stage 6A constructs four separate inspectable objects. $P_t$ is the immutable
Paddle visual posterior. $X_t$ is a non-probabilistic feature vector that joins
the probability-weighted symbol embedding, deterministic diagnostics, category
probability masses, and positional features. $H_t$ is the Transformer contextual
embedding. $Q_t$ is the residual contextual posterior; it is a model belief and
not a calibrated correctness probability. None of $X$ or $H$ is a probability
distribution, and `raw_ctc_posterior.npy` is never overwritten.

The deterministic diagnostic fields are:

`blank_probability`, `existence_probability`, `normalized_entropy`,
`top1_probability`, `top1_top2_margin`, `best_nonblank_probability`,
`blank_nonblank_gap`, `normalized_source_x`, `valid_content_fraction`,
`maps_to_padding`, `is_branch_candidate`, `is_probe_candidate`,
`weak_top1_probability`, `small_top1_top2_margin`,
`blank_nonblank_competition`, `unstable_symbol_existence`,
`competitive_identity_switch`, `competitive_identity_reversal`,
`very_weak_top1_probability`, `extremely_small_top1_top2_margin`,
`repeated_existence_indecision`, and `multiple_branch_signals`.

The category mass fields are `blank`, `consonant`, `independent_vowel`,
`dependent_vowel`, `virama`, `nukta`, `anusvara`, `candrabindu`, `visarga`,
`vedic_mark`, `digit`, `punctuation`, `whitespace`, `latin`, and `other`.
The explicit positional fields are `normalized_timestep_position` and
`approximate_normalized_source_x_position`; the latter does not imply an exact
glyph alignment.

For the default configuration, the symbol embedding width is $96$, the final
feature width is $39$, and the Transformer has $d_{model}=128$, 3 layers, and 4
heads. It forms $Z=P E$, then projects $[Z,D,C,position]$ into contextual
embeddings. Refinement uses:

$$
Q=\operatorname{softmax}(\log(P+\epsilon)+\alpha\tanh(\Delta)),\quad \alpha=0.10.
$$

The correction head starts at zero, keeping $Q\approx P$ before training.
Each reconstruction output includes `reconstruction_features.pt`, with $P$,
$D$, $C$, positional fields, $X$, padding mask, $H$, $\Delta$, $Q$, symbol
metadata, original timestep ambiguity/coordinate evidence, and immutable
Stage-5 provenance.

`EvidenceScore` retains raw/refined CTC sequence scores separately from future
akshara, morphology, derivation, sandhi, context, and candidate-model evidence.
It only computes `final_score` when explicit experimental weights are provided;
those weights are not treated as calibrated. Sequence-level visual scores must
come from CTC prefix-beam log probabilities, never arbitrary products of
correlated timestep top-1 values.

## Stage 6B Visual Candidate Recall

Stage 6B runs before page, granth, grammar, or semantic interpretation. Its
purpose is to retain plausible local visual alternatives that might be pruned
from whole-line CTC N-best candidates. It does not create Sanskrit target words
or let context delete visual alternatives.

`run_visual_recall.py` creates a separate evidence channel for the original
full line, a conservative horizontally tight crop, and overlapping high-
resolution windows. Every channel stores an independent direct Paddle CTC
sidecar, crop bounds, approximate source-line coordinates, and approximate page
coordinates. Correlated view posteriors are never multiplied or fused by
timestep index.

```powershell
.\.venv-paddle\Scripts\python.exe .\run_visual_recall.py `
  --evidence-json .\research_runs\page_002_ctc_v4\line_002\ctc_evidence.json `
  --output-dir .\reconstruction_runs\line_002_stage6b_visual_recall `
  --window-width 1024 --overlap-fraction 0.50 --safety-padding 12
```

The output contains `visual_recall.json`, `report.html`, and full/tight/window
subdirectories. Each ambiguous visual region has local CTC alternatives and
conservative Unicode akshara compositions with source timestep/X provenance,
view origin, and branch reasons. The recall diagnostic records raw and window
symbol support, local sequence and akshara survival, whole-line top-8 presence,
and window candidates retained despite global beam pruning.

Local CTC decoding uses adaptive per-timestep symbol retention, never the
inspection JSON top-K. Each timestep keeps explicit CTC blank, cumulative
posterior mass, an absolute probability floor, and structurally relevant
Devanagari classes that pass a conditional nonblank threshold. Stable timesteps
default to a 12-class cap and beam width 8; ambiguous timesteps may expand to a
32-class cap and beam width 32. A bounded constrained CTC coverage pass (at
most 64 retained symbols per local search) prevents ordinary beam pruning from being the only
route to a locally supported candidate. Every cap exclusion carries its
thresholds, competing probability, and pruning stage in `visual_recall.json`.
The run-level audit compares that policy with the prior all-vocabulary fixed
beam-12, N-best-6 baseline, including retained counts, CTC states, sequence and
akshara counts, window-only recall, and measured diagnostics for `ॐ` and `श्री`.
Those diagnostics report eligibility under the generic policy; they do not
create a special retention rule or claim a transcription.

The deterministic layout role layer classifies `MAIN_TEXT`, `MARGIN_NUMERIC`,
`MARGIN_NOTE`, `HEADER`, `FOOTER`, `FOLIO_MARK`, `ANNOTATION`, or `UNKNOWN`
from spatial features first. It preserves `MAIN_TEXT_STREAM` and
`AUXILIARY_LAYOUT_STREAM` separately. Only the former is eligible for a future
semantic-context input; the latter remains manuscript and codicological
evidence rather than being deleted or classified by OCR quality.

## Uncertainty-Driven Micro-Crops

`probe_uncertain_regions.py` reads CTC evidence, finds severe probe-candidate
regions, consolidates probe timesteps separated by at most one timestep, makes
overlapping narrow/medium/wide/left/right contextual crops, and stores every
Paddle observation separately. A branch preserves alternatives cheaply; only a
probe requests new OCR computation. It falls back to legacy entropy routing only
for old evidence that lacks the compound state. Use `--selection-mode branch` or
`--selection-mode entropy` to request those broader legacy behaviors explicitly.
Default preprocessing is conservative:
`raw`, `grayscale`, `autocontrast`, and `mild-sharpen`. `clahe`,
`background-normalized`, and `upscale` are supported explicitly.

```powershell
.\.venv-paddle\Scripts\python.exe .\probe_uncertain_regions.py `
  --evidence-json .\research_runs\ctc_probe_example\ctc_evidence.json `
  --output-dir .\research_runs\microcrop_example `
  --entropy-threshold 0.50 --max-regions 1 --preprocessing raw
```

The micro-crop report never selects a winning crop or fuses posteriors. Its
cross-view symbol counts are correlated visual observations, not independent
probability evidence.

## Tests

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
python -m unittest discover -s tests -v
```

The unit suite covers posterior normalization, entropy, top-K and probability
mass retention, blank handling, dictionary indices, CTC collapse, coordinates,
JSON serialization, uncertainty region selection, and all input modes. The
model-backed smoke artifacts in `research_runs/` additionally verify real
Paddle decoder parity on a manuscript line and on every generated micro-crop.

Run the opt-in model-backed single-image and L4 batch integration tests from the
Paddle environment:

```powershell
$env:RUN_PADDLE_CTC_INTEGRATION = "1"
$env:PYTHONPATH = "$PWD\src;$PWD"
.\.venv-paddle\Scripts\python.exe -m unittest tests.test_paddle_ctc_integration -v
```