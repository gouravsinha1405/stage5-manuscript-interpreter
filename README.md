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
visual-uncertainty overlay, and an inspectable HTML timestep report. The v2
artifact stores a transparent multi-feature ambiguity state for every timestep:
entropy, top-1 posterior, top-1/top-2 margin, blank/symbol competition,
symbol-existence probability, and CTC-aware local existence and identity
instability. Blue bars along the overlay's top edge mark branch/probe candidates;
the HTML hover readout shows the exact stored reason list. Use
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
new thresholds automatically.

See [docs/paddle_ctc_visual_evidence_schema.md](docs/paddle_ctc_visual_evidence_schema.md)
for the JSON contract, coordinate provenance, and probability interpretation.

## Uncertainty-Driven Micro-Crops

`probe_uncertain_regions.py` reads CTC evidence, finds contiguous compound
branch-candidate regions, makes overlapping narrow/medium/wide/left/right
contextual crops, and stores every Paddle observation separately. It falls back
to the legacy high-entropy selection only for old v1 evidence that lacks the
compound state. Use `--selection-mode entropy` only to force that legacy routing.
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