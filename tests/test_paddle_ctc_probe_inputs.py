import argparse
import json
from pathlib import Path
import tempfile
import unittest

from paddle_ctc_probe import resolve_inputs


class PaddleCtcProbeInputTests(unittest.TestCase):
    def test_single_image_input_preserves_override_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            image = Path(temporary_directory) / "source.png"
            image.touch()
            inputs = resolve_inputs(
                argparse.Namespace(image=image, lines_dir=None, l4_dir=None, line_id="line_004")
            )
            self.assertEqual(inputs[0][0], "line_004")
            self.assertEqual(inputs[0][1], image.resolve())

    def test_lines_directory_input_uses_supported_image_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "line_002.png").touch()
            (directory / "line_001.jpg").touch()
            (directory / "notes.txt").touch()
            inputs = resolve_inputs(
                argparse.Namespace(image=None, lines_dir=directory, l4_dir=None, line_id=None)
            )
            self.assertEqual([item[0] for item in inputs], ["line_001", "line_002"])

    def test_l4_input_preserves_reading_order_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            l4_directory = Path(temporary_directory)
            lines_directory = l4_directory / "lines"
            lines_directory.mkdir()
            (lines_directory / "line_002.png").touch()
            (lines_directory / "line_001.png").touch()
            (l4_directory / "line_manifest.json").write_text(
                json.dumps(
                    {
                        "lines": [
                            {"line_id": "line_002", "reading_order": 2, "boundary_uncertainty": 0.4},
                            {"line_id": "line_001", "reading_order": 1, "line_confidence": 0.9},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            inputs = resolve_inputs(
                argparse.Namespace(image=None, lines_dir=None, l4_dir=l4_directory, line_id=None)
            )
            self.assertEqual([item[0] for item in inputs], ["line_001", "line_002"])
            self.assertEqual(inputs[0][2]["line_confidence"], 0.9)


if __name__ == "__main__":
    unittest.main()