import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from stage6b_visual_recall.layout_roles import INLINE_NUMERIC, MAIN_TEXT, MARGIN_NUMERIC, LayoutRegion, classify_layout_roles, classify_local_region_roles, layout_streams, local_context_streams
from stage6b_visual_recall.span_lattice import build_source_x_akshara_dag, build_visual_span_candidates
from stage6b_visual_recall.visual_recall import AdaptiveRetentionPolicy, adaptive_symbol_retention, add_page_coordinate_provenance, candidate_observation, candidate_union, dynamic_local_beam_width, local_ctc_candidates, local_searches, overlapping_windows, recall_diagnostics, source_line_to_page_x, tight_line_bbox


class VisualRecallTests(unittest.TestCase):
    def test_layout_roles_are_spatial_first_and_auxiliary_is_preserved(self) -> None:
        regions = [
            LayoutRegion("main_1", {"x": 200, "y": 100, "w": 1000, "h": 50}, digit_posterior_mass=0.8),
            LayoutRegion("main_2", {"x": 200, "y": 200, "w": 1000, "h": 50}),
            LayoutRegion("main_3", {"x": 200, "y": 300, "w": 1000, "h": 50}),
            LayoutRegion("margin_number", {"x": 0, "y": 250, "w": 90, "h": 30}, digit_posterior_mass=0.9),
        ]
        classified = classify_layout_roles(regions)
        roles = {item["line_id"]: item["layout_role"] for item in classified}
        streams = layout_streams(classified)
        self.assertEqual(roles["main_1"], MAIN_TEXT)
        self.assertEqual(roles["margin_number"], MARGIN_NUMERIC)
        self.assertNotIn("margin_number", [item["line_id"] for item in streams["MAIN_TEXT_STREAM"]])
        self.assertIn("margin_number", [item["line_id"] for item in streams["AUXILIARY_LAYOUT_STREAM"]])

    def test_tight_crop_and_overlapping_windows_keep_source_mapping(self) -> None:
        image = Image.new("L", (100, 20), 255)
        for x in range(30, 70):
            image.putpixel((x, 10), 0)
        tight = tight_line_bbox(image, safety_padding=10)
        self.assertEqual((tight["x_start"], tight["x_end"]), (20, 80))
        self.assertFalse(tight["used_full_line"])
        self.assertEqual(tight["removed_left_pixels"], 20)
        self.assertEqual(tight["removed_right_pixels"], 20)
        windows = overlapping_windows(2400, window_width=1000, overlap_fraction=0.5)
        self.assertEqual(len(windows), 4)
        self.assertLess(windows[1]["x_start"], windows[0]["x_end"])
        self.assertEqual(source_line_to_page_x(25.0, {"x": 100, "htr_padding_x": 12}), 113.0)

    def test_tight_crop_does_not_claim_reduction_when_edge_ink_requires_full_line(self) -> None:
        image = Image.new("L", (100, 20), 255)
        for x in range(100):
            image.putpixel((x, 10), 0)
        tight = tight_line_bbox(image)
        self.assertTrue(tight["used_full_line"])
        self.assertEqual((tight["x_start"], tight["x_end"]), (0, 100))
        self.assertEqual(tight["source_line_mapping"], "identity")

    def test_page_coordinate_provenance_preserves_padding_as_unmapped(self) -> None:
        artifact = {"timesteps": [{"source_line_x_center_estimate": 25.0}, {"source_line_x_center_estimate": None}]}
        add_page_coordinate_provenance(artifact, {"x": 100, "htr_padding_x": 12})
        self.assertEqual(artifact["timesteps"][0]["page_x_center_estimate"], 113.0)
        self.assertFalse(artifact["timesteps"][0]["page_alignment_is_exact"])
        self.assertIsNone(artifact["timesteps"][1]["page_x_center_estimate"])

    def test_local_candidates_and_union_preserve_correlated_view_observations(self) -> None:
        characters = ["", "क", "ि"]
        digest = hashlib.sha256("\n".join(characters).encode("utf-8")).hexdigest()
        posterior = np.asarray([[0.1, 0.8, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sidecar = root / "raw_ctc_posterior.npy"
            np.save(sidecar, posterior)
            evidence = {
                "model": {"vocab_size": 3, "blank_class_index": 0, "character_list": characters, "dictionary_sha256": digest},
                "raw_posterior_tensor": {"storage": "npy_sidecar", "file": sidecar.name, "shape": [3, 3], "blank_class_index": 0, "dictionary_sha256": digest},
                "timesteps": [{"timestep": index, "maps_to_padding": False, "source_line_x_start_estimate": index * 10, "source_line_x_end_estimate": index * 10 + 10, "candidates": [{"symbol": characters[int(row.argmax())]}]} for index, row in enumerate(posterior)],
            }
            path = root / "ctc_evidence.json"
            path.write_text(json.dumps(evidence), encoding="utf-8")
            view = {"view_id": "window_00", "view_type": "window", "artifact_path": path, "ctc_evidence": evidence}
            region = {"source_x_start": 0, "source_x_end": 30, "branch_reasons": ["small_top1_top2_margin"], "probe_reasons": []}
            candidates = local_ctc_candidates(view, region, beam_width=4, nbest=2)
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["view_type"], "window")
        duplicate = {**candidates[0], "view_id": "tight_line", "view_type": "tight_line"}
        union = candidate_union([candidates[0], duplicate])
        self.assertEqual(len(union), 1)
        self.assertEqual(union[0]["contributing_views"], ["window_00", "tight_line"])
        self.assertNotIn("adaptive_timestep_retention", union[0]["observations"][0])
        self.assertNotIn("local_search", union[0]["observations"][0])
        self.assertIn("local_search_id", candidate_observation(candidates[0]))
        self.assertEqual(len(local_searches(candidates)), 1)

    def test_recall_diagnostic_marks_window_candidate_not_in_global_beams(self) -> None:
        region = {"region_index": 0, "source_x_start": 0.0, "source_x_end": 10.0, "branch_reasons": [], "probe_reasons": []}
        record = {"timestep": 0, "maps_to_padding": False, "source_line_x_start_estimate": 0.0, "source_line_x_end_estimate": 10.0, "candidates": [{"symbol": "क"}]}
        full = {"ctc_evidence": {"timesteps": [record]}}
        window = {"view_id": "window_00", "ctc_evidence": {"timesteps": [record]}}
        candidate = {"unicode_sequence": "क", "view_id": "window_00", "view_type": "window", "aksharas": [{"akshara_text": "क"}]}
        diagnostic = recall_diagnostics(region, full, [window], [candidate], ["ग"])
        self.assertTrue(diagnostic["raw_symbol_present"])
        self.assertTrue(diagnostic["window_symbol_present"])
        self.assertTrue(diagnostic["local_sequence_present"])
        self.assertFalse(diagnostic["whole_line_beam_present"])
        self.assertEqual(diagnostic["reason_pruned"], "not_in_whole_line_top8_but_retained_as_local_visual_candidate")

    def test_conditional_structural_retention_keeps_blank_and_supported_om_without_exception(self) -> None:
        characters = ["", "क", "ॐ", "x"]
        posterior = np.asarray([[0.85, 0.06, 0.03, 0.06]], dtype=np.float32)
        original = posterior.copy()
        records = [{"normalized_entropy": 0.1, "top1_top2_margin": 0.79, "blank_nonblank_gap": 0.79, "is_branch_candidate": False, "is_probe_candidate": False}]
        policy = AdaptiveRetentionPolicy(stable_target_mass=0.88, stable_probability_floor=0.07, stable_conditional_nonblank_floor=0.10, stable_max_classes=4)
        retention = adaptive_symbol_retention(posterior, records, characters, 0, policy)
        retained = {item["symbol"]: item for item in retention[0]["retained_candidates"]}
        self.assertIn("", retained)
        self.assertIn("ॐ", retained)
        self.assertEqual(retained["ॐ"]["category"], "vedic_mark")
        self.assertIn("conditional_nonblank_structural_support", retained["ॐ"]["retention_reasons"])
        self.assertTrue(np.array_equal(posterior, original))

    def test_adaptive_retention_obeys_caps_and_expands_only_for_ambiguous_timesteps(self) -> None:
        characters = ["", "क", "्", "ी", "ं", "x", "y"]
        posterior = np.asarray([[0.90, 0.04, 0.03, 0.02, 0.01, 0.0, 0.0], [0.20, 0.19, 0.18, 0.17, 0.16, 0.05, 0.05]], dtype=np.float32)
        records = [{"normalized_entropy": 0.1, "top1_top2_margin": 0.86, "blank_nonblank_gap": 0.86}, {"normalized_entropy": 0.9, "top1_top2_margin": 0.01, "blank_nonblank_gap": 0.01, "is_branch_candidate": True}]
        policy = AdaptiveRetentionPolicy(stable_max_classes=2, ambiguous_max_classes=4, max_forced_structural_classes=6, stable_beam_width=3, ambiguous_beam_width=9)
        retention = adaptive_symbol_retention(posterior, records, characters, 0, policy)
        self.assertEqual(retention[0]["retained_symbol_count"], 2)
        self.assertLessEqual(retention[1]["retained_symbol_count"], 4)
        self.assertIn(0, retention[0]["retained_class_indices"])
        self.assertTrue(retention[1]["is_ambiguity_expanded"])
        self.assertEqual(dynamic_local_beam_width(retention, policy), 9)
        self.assertTrue(any(item["pruning_rule"] == "maximum_safety_cap" for item in retention[1]["supported_but_pruned"]))

    def test_local_numeric_role_is_preserved_outside_linguistic_stream(self) -> None:
        roles = classify_local_region_roles([{"region_index": 0, "source_x_start": 400, "source_x_end": 420, "visual_category_mass": {"digit": 0.8, "consonant": 0.1}}], line_width=1000)
        streams = local_context_streams(roles)
        self.assertEqual(roles[0]["local_role"], INLINE_NUMERIC)
        self.assertFalse(streams["LINGUISTIC_MAIN_TEXT_STREAM"])
        self.assertEqual(streams["AUXILIARY_MANUSCRIPT_STREAM"][0]["region_index"], 0)

    def test_constrained_local_ctc_retains_structural_and_conjunct_paths(self) -> None:
        characters = ["", "श", "्", "र", "ी", "x", "y", "z"]
        digest = hashlib.sha256("\n".join(characters).encode("utf-8")).hexdigest()
        posterior = np.asarray([[0.05, 0.90, 0.02, 0.01, 0.02, 0.0, 0.0, 0.0], [0.05, 0.01, 0.90, 0.02, 0.02, 0.0, 0.0, 0.0], [0.05, 0.01, 0.03, 0.89, 0.02, 0.0, 0.0, 0.0], [0.05, 0.01, 0.01, 0.02, 0.91, 0.0, 0.0, 0.0]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "raw_ctc_posterior.npy", posterior)
            evidence = {"model": {"vocab_size": 8, "blank_class_index": 0, "character_list": characters, "dictionary_sha256": digest}, "raw_posterior_tensor": {"storage": "npy_sidecar", "file": "raw_ctc_posterior.npy", "shape": [4, 8], "blank_class_index": 0, "dictionary_sha256": digest}, "timesteps": [{"timestep": index, "maps_to_padding": False, "source_line_x_start_estimate": index * 10, "source_line_x_end_estimate": index * 10 + 10, "normalized_entropy": 0.7, "top1_top2_margin": 0.1, "blank_nonblank_gap": 0.1, "is_branch_candidate": True, "is_probe_candidate": False, "candidates": [{"symbol": characters[int(row.argmax())]}]} for index, row in enumerate(posterior)]}
            path = root / "ctc_evidence.json"
            path.write_text(json.dumps(evidence), encoding="utf-8")
            view = {"view_id": "window_00", "view_type": "window", "artifact_path": path, "ctc_evidence": evidence}
            candidates = local_ctc_candidates(view, {"source_x_start": 0, "source_x_end": 40, "branch_reasons": ["small_top1_top2_margin"], "probe_reasons": []})
        texts = {candidate["unicode_sequence"] for candidate in candidates}
        aksharas = {akshara["akshara_text"] for candidate in candidates for akshara in candidate["aksharas"]}
        self.assertIn("श्री", texts)
        self.assertIn("श्री", aksharas)
        self.assertTrue(any(candidate["local_search"]["mean_allowed_classes_per_timestep"] < len(characters) for candidate in candidates))

    def test_selective_and_exhaustive_rescue_modes_remain_available(self) -> None:
        characters = ["", "क", "ि", "x"]
        digest = hashlib.sha256("\n".join(characters).encode("utf-8")).hexdigest()
        posterior = np.asarray([[0.10, 0.75, 0.10, 0.05], [0.10, 0.10, 0.75, 0.05]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "raw_ctc_posterior.npy", posterior)
            evidence = {"model": {"vocab_size": 4, "blank_class_index": 0, "character_list": characters, "dictionary_sha256": digest}, "raw_posterior_tensor": {"storage": "npy_sidecar", "file": "raw_ctc_posterior.npy", "shape": [2, 4], "blank_class_index": 0, "dictionary_sha256": digest}, "timesteps": [{"timestep": index, "maps_to_padding": False, "source_line_x_start_estimate": index * 10, "source_line_x_end_estimate": index * 10 + 10, "normalized_entropy": 0.7, "top1_top2_margin": 0.1, "blank_nonblank_gap": 0.1, "is_branch_candidate": True, "candidates": []} for index in range(2)]}
            path = root / "ctc_evidence.json"
            path.write_text(json.dumps(evidence), encoding="utf-8")
            view = {"view_id": "window_00", "view_type": "window", "artifact_path": path, "ctc_evidence": evidence}
            region = {"region_index": 0, "source_x_start": 0, "source_x_end": 20, "branch_reasons": [], "probe_reasons": []}
            policy = AdaptiveRetentionPolicy(selective_rescue_max_classes=1)
            selective = local_ctc_candidates(view, region, policy=policy, anchored_rescue_mode="selective")
            exhaustive = local_ctc_candidates(view, region, policy=policy, anchored_rescue_mode="exhaustive")
        selective_search = next(candidate["local_search"] for candidate in selective if "coverage_mode" not in candidate["local_search"])
        exhaustive_search = next(candidate["local_search"] for candidate in exhaustive if "coverage_mode" not in candidate["local_search"])
        self.assertEqual(selective_search["anchored_rescue_mode"], "selective")
        self.assertEqual(exhaustive_search["anchored_rescue_mode"], "exhaustive")
        self.assertLessEqual(len(selective_search["coverage_anchored_symbols"]), len(exhaustive_search["coverage_anchored_symbols"]))

    def test_source_x_dag_associates_views_and_preserves_malformed_candidates(self) -> None:
        base = {"source_x_start": 10.0, "source_x_end": 30.0, "source_timestep_spans": [{"symbol_position": 0, "source_timestep_start": 1, "source_timestep_end": 2}], "local_symbol_visual_scores": [{"symbol_position": 0, "local_visual_log_score": -0.2}], "aksharas": [{"akshara_text": "क", "constituent_symbols": ["क"], "symbol_start": 0, "symbol_end": 0, "composition_rule": "unicode_consonant_or_vowel_cluster", "is_well_formed": True, "normalization_notes": []}], "origin": "adaptive_local_ctc_alternative", "local_search_id": "search-1"}
        malformed = {**base, "unicode_sequence": "ि", "view_id": "window_00", "view_type": "window", "aksharas": [{"akshara_text": "ि", "constituent_symbols": ["ि"], "symbol_start": 0, "symbol_end": 0, "composition_rule": "unresolved_malformed_or_detached_mark", "is_well_formed": False, "normalization_notes": ["preserved"]}]}
        matching = {**base, "unicode_sequence": "क", "view_id": "full_line", "view_type": "full_line"}
        window = {**base, "unicode_sequence": "क", "view_id": "window_00", "view_type": "window"}
        dag = build_source_x_akshara_dag([{"candidate_observations": [matching, window, malformed]}], [{"source_x_start": 0, "source_x_end": 100, "local_role": MAIN_TEXT, "role_confidence": 0.8}], line_width=100)
        akshara_edges = [edge for edge in dag["edges"] if edge["edge_type"] == "akshara"]
        self.assertFalse(dag["disconnected_node_ids"])
        self.assertEqual(next(edge for edge in akshara_edges if edge["akshara_text"] == "क")["agreement_count"], 2)
        self.assertTrue(any(not edge["is_well_formed"] for edge in akshara_edges))
        spans = build_visual_span_candidates(dag)
        self.assertTrue(spans["span_candidates"])
        self.assertTrue(all(candidate["final_score"] is None for candidate in spans["span_candidates"]))


if __name__ == "__main__":
    unittest.main()