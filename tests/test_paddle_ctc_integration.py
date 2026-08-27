"""Model-backed tests; run from .venv-paddle with RUN_PADDLE_CTC_INTEGRATION=1."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PADDLE_INPUT = PROJECT_ROOT / "comparison_runs" / "hastasanjivani_all_pages" / "inputs" / "page_001" / "L4"


@unittest.skipUnless(
    os.environ.get("RUN_PADDLE_CTC_INTEGRATION") == "1",
    "Set RUN_PADDLE_CTC_INTEGRATION=1 in .venv-paddle to run model-backed checks.",
)
class PaddleCtcIntegrationTests(unittest.TestCase):
    def run_probe(self, *arguments: str) -> Path:
        output_directory = Path(tempfile.mkdtemp(prefix="paddle_ctc_probe_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(output_directory, ignore_errors=True))
        subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "paddle_ctc_probe.py"),
                *arguments,
                "--output-dir",
                str(output_directory),
                "--top-k",
                "8",
                "--probability-mass",
                "0.95",
                "--max-candidates",
                "16",
            ],
            check=True,
            cwd=PROJECT_ROOT,
        )
        return output_directory

    def test_single_image_pipeline_preserves_decoder_parity(self) -> None:
        output_directory = self.run_probe(
            "--image", str(PADDLE_INPUT / "lines" / "line_001.png")
        )
        artifact = json.loads((output_directory / "ctc_evidence.json").read_text(encoding="utf-8"))
        self.assertTrue(artifact["decoded_reference"]["ctc_collapse_matches_paddle"])
        self.assertGreater(len(artifact["timesteps"]), 0)

    def test_l4_batch_pipeline_preserves_every_line(self) -> None:
        output_directory = self.run_probe("--l4-dir", str(PADDLE_INPUT))
        summary = json.loads((output_directory / "probe_run_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["line_count"], 5)
        for line in summary["lines"]:
            artifact = json.loads(
                (output_directory / line["line_id"] / "ctc_evidence.json").read_text(encoding="utf-8")
            )
            self.assertTrue(artifact["decoded_reference"]["ctc_collapse_matches_paddle"])


if __name__ == "__main__":
    unittest.main()