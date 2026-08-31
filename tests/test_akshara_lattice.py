import unittest

import torch

from stage5_reconstruction.akshara_lattice import build_akshara_lattice, build_span_lattice
from stage5_reconstruction.ctc_prefix_beam import ctc_prefix_beam_search
from stage5_reconstruction.devanagari_akshara import compose_aksharas


class AksharaLatticeTests(unittest.TestCase):
    def test_unicode_cluster_and_matra_composition(self) -> None:
        self.assertEqual(compose_aksharas(["श", "्", "र", "ी"])[0]["akshara_text"], "श्री")
        self.assertEqual(compose_aksharas(["क", "्", "ष"])[0]["akshara_text"], "क्ष")
        self.assertEqual(compose_aksharas(["त", "्", "र"])[0]["akshara_text"], "त्र")
        self.assertEqual(compose_aksharas(["ज", "्", "ञ"])[0]["akshara_text"], "ज्ञ")
        self.assertEqual(compose_aksharas(["म", "ु"])[0]["akshara_text"], "मु")
        self.assertEqual(compose_aksharas(["क", "ि"])[0]["akshara_text"], "कि")

    def test_marks_attach_and_malformed_mark_remains_unresolved(self) -> None:
        composed = compose_aksharas(["क", "ा", "ं", "ः"])[0]
        malformed = compose_aksharas(["ि"])[0]
        self.assertEqual(composed["akshara_text"], "कांः")
        self.assertTrue(composed["is_well_formed"])
        self.assertFalse(malformed["is_well_formed"])
        self.assertIn("Preserved", malformed["normalization_notes"][0])

    def test_beam_hypothesis_has_recoverable_timestep_spans(self) -> None:
        beams = ctc_prefix_beam_search(torch.tensor([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9]]), ["", "क"], beam_width=4, nbest=1)
        self.assertEqual(beams[0]["text"], "कक")
        self.assertEqual(len(beams[0]["contributing_timestep_spans"]), 2)

    def test_lattice_preserves_beam_and_timestep_provenance(self) -> None:
        beam = {"rank": 1, "text": "कि", "log_score": -1.0, "contributing_timestep_spans": [{"symbol_position": 0, "class_index": 1, "timestep_start": 2, "timestep_end": 3}, {"symbol_position": 1, "class_index": 2, "timestep_start": 4, "timestep_end": 4}]}
        timesteps = [{"timestep": index, "maps_to_padding": False, "source_line_x_start_estimate": index * 10, "source_line_x_end_estimate": index * 10 + 10, "is_branch_candidate": False, "is_probe_candidate": False, "branch_reasons": [], "probe_reasons": []} for index in range(5)]
        candidate = build_akshara_lattice([beam], timesteps, posterior_kind="raw")[0]
        self.assertEqual(candidate["akshara_text"], "कि")
        self.assertEqual(candidate["source_timestep_start"], 2)
        self.assertEqual(candidate["source_x_end"], 50)

    def test_span_lattice_keeps_observed_and_no_space_interpretations(self) -> None:
        aksharas = [
            {"candidate_id": "a", "source_sequence_id": "raw-beam-1", "akshara_text": "क", "composition_rule": "consonant", "source_timestep_start": 0, "source_timestep_end": 1, "source_x_start": 0, "source_x_end": 10, "raw_visual_log_score": -1.0, "refined_visual_log_score": None},
            {"candidate_id": "space", "source_sequence_id": "raw-beam-1", "akshara_text": " ", "composition_rule": "observed_whitespace", "source_timestep_start": 2, "source_timestep_end": 2, "source_x_start": 10, "source_x_end": 12, "raw_visual_log_score": -1.0, "refined_visual_log_score": None},
            {"candidate_id": "b", "source_sequence_id": "raw-beam-1", "akshara_text": "ग", "composition_rule": "consonant", "source_timestep_start": 3, "source_timestep_end": 4, "source_x_start": 12, "source_x_end": 20, "raw_visual_log_score": -1.0, "refined_visual_log_score": None},
        ]
        spans = build_span_lattice(aksharas)
        self.assertEqual([span["text"] for span in spans], ["क", "ग", "कग"])
        self.assertEqual([span["boundary_interpretation"] for span in spans], ["observed_space_segmentation", "observed_space_segmentation", "no_space_interpretation"])
        self.assertEqual(spans[-1]["boundary_provenance"][0]["boundary_type"], "observed_whitespace")


if __name__ == "__main__":
    unittest.main()