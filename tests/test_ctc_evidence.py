import json
import unittest

from stage5_compare.ctc_evidence import (
    AmbiguityPolicy,
    CoordinateMap,
    ambiguity_feature_percentiles,
    ambiguity_states,
    ctc_collapse,
    ctc_regions,
    normalize_ctc_scores,
    posterior_diagnostics,
    retained_candidates,
    source_line_geometry,
    stable_softmax,
)


class CtcEvidenceTests(unittest.TestCase):
    def test_softmax_normalizes(self) -> None:
        posterior = stable_softmax([2.0, 1.0, 0.0])
        self.assertAlmostEqual(sum(posterior), 1.0)
        self.assertGreater(posterior[0], posterior[1])

    def test_existing_model_posterior_is_not_softmaxed_again(self) -> None:
        posterior, source = normalize_ctc_scores([0.8, 0.1, 0.1])
        self.assertEqual(source, "model_posterior")
        self.assertEqual(posterior, [0.8, 0.1, 0.1])

    def test_entropy_and_blank_are_diagnostic_fields(self) -> None:
        diagnostics = posterior_diagnostics([0.1, 0.7, 0.2])
        self.assertEqual(diagnostics["blank_probability"], 0.1)
        self.assertGreater(diagnostics["raw_entropy"], 0)
        self.assertLess(diagnostics["normalized_entropy"], 1)

    def test_probability_mass_retention_keeps_blank(self) -> None:
        candidates = retained_candidates(
            [0.03, 0.92, 0.03, 0.02],
            ["blank", "क", "ख", "ग"],
            top_k=None,
            probability_mass=0.9,
            max_candidates=8,
        )
        self.assertEqual([candidate["symbol"] for candidate in candidates], ["क", "blank"])

    def test_ctc_collapse_respects_repeat_and_blank_boundaries(self) -> None:
        self.assertEqual(ctc_collapse([1, 1, 0, 1, 2, 2, 0, 3]), [1, 1, 2, 3])

    def test_regions_preserve_separate_emissions_across_blank(self) -> None:
        records = [
            {"x_start_estimate": 0, "x_end_estimate": 10, "candidates": [{"symbol": "क"}]},
            {"x_start_estimate": 10, "x_end_estimate": 20, "candidates": [{"symbol": "क"}]},
            {"x_start_estimate": 20, "x_end_estimate": 30, "candidates": [{"symbol": "blank"}]},
            {"x_start_estimate": 30, "x_end_estimate": 40, "candidates": [{"symbol": "क"}]},
        ]
        regions = ctc_regions([1, 1, 0, 1], records, ["blank", "क"])
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0]["timestep_end"], 1)
        self.assertEqual(regions[1]["timestep_start"], 3)
        json.dumps(regions, ensure_ascii=False)

    def test_coordinate_mapping_is_bounded(self) -> None:
        mapping = CoordinateMap(100, 30, 320, 48, 240, 10)
        self.assertEqual(mapping.timestep_bounds(0), (0, 14, 7))
        self.assertTrue(mapping.timestep_geometry(8)["maps_to_padding"])
        self.assertTrue(mapping.timestep_geometry(9)["maps_to_padding"])
        with self.assertRaises(ValueError):
            mapping.timestep_bounds(9)
        self.assertEqual(mapping.valid_ratio, 0.75)

    def test_microcrop_geometry_maps_back_through_scale_and_offset(self) -> None:
        geometry = CoordinateMap(100, 30, 320, 48, 320, 10).timestep_geometry(2)
        mapped = source_line_geometry(geometry, crop_x_start=40, scale_factor=2.0)
        self.assertEqual(mapped["source_line_x_start_estimate"], 50.0)
        self.assertEqual(mapped["source_line_x_end_estimate"], 55.0)
        self.assertFalse(mapped["source_line_alignment_is_exact"])

    def test_confident_ctc_pulse_is_not_locally_unstable(self) -> None:
        states = ambiguity_states([[0.98, 0.01, 0.01], [0.02, 0.97, 0.01], [0.02, 0.97, 0.01], [0.98, 0.01, 0.01], [0.02, 0.01, 0.97]])
        self.assertTrue(all("unstable_nonblank_identity" not in state["branch_reasons"] for state in states))
        self.assertTrue(all("unstable_symbol_existence" not in state["branch_reasons"] for state in states))

    def test_two_symbol_tie_is_branchable_despite_low_normalized_entropy(self) -> None:
        state = ambiguity_states([[0.0, 0.5, 0.5] for _ in range(5)])[2]
        self.assertLess(state["normalized_entropy"], 0.7)
        self.assertTrue(state["is_branch_candidate"])
        self.assertIn("small_top1_top2_margin", state["branch_reasons"])

    def test_blank_symbol_tie_is_branchable(self) -> None:
        state = ambiguity_states([[0.49, 0.48, 0.03] for _ in range(5)])[2]
        self.assertIn("blank_nonblank_competition", state["branch_reasons"])
        self.assertAlmostEqual(state["existence_probability"], 0.51)

    def test_confident_forward_identity_progression_is_not_instability(self) -> None:
        states = ambiguity_states([[0.02, 0.97, 0.01, 0.0], [0.02, 0.01, 0.97, 0.0], [0.02, 0.01, 0.0, 0.97]])
        self.assertGreaterEqual(states[1]["local_instability"]["identity"]["nonblank_top1_flip_count"], 2)
        self.assertEqual(states[1]["local_instability"]["identity"]["competitive_identity_switch_count"], 0)
        self.assertNotIn("competitive_identity_switch", states[1]["branch_reasons"])

    def test_competitive_identity_switch_is_a_branch_not_automatically_a_probe(self) -> None:
        states = ambiguity_states([[0.02, 0.52, 0.43, 0.03], [0.02, 0.44, 0.51, 0.03]])
        state = states[0]
        transition = state["local_instability"]["identity"]["adjacent_transitions"][0]
        self.assertTrue(transition["competitive_identity_switch"])
        self.assertIn("competitive_identity_switch", state["branch_reasons"])
        self.assertFalse(state["is_probe_candidate"])

    def test_competitive_identity_reversal_is_a_probe_candidate(self) -> None:
        states = ambiguity_states([[0.02, 0.52, 0.43], [0.02, 0.44, 0.51], [0.02, 0.50, 0.46]])
        center = states[1]
        self.assertEqual(center["local_instability"]["identity"]["competitive_identity_reversal_count"], 1)
        self.assertIn("competitive_identity_reversal", center["branch_reasons"])
        self.assertIn("competitive_identity_reversal", center["probe_reasons"])

    def test_moderate_posterior_ambiguity_can_branch_without_probing(self) -> None:
        state = ambiguity_states([[0.02, 0.54, 0.43, 0.01]])[0]
        self.assertTrue(state["is_branch_candidate"])
        self.assertFalse(state["is_probe_candidate"])

    def test_severe_blank_symbol_ambiguity_branches_and_probes(self) -> None:
        state = ambiguity_states([[0.49, 0.48, 0.03]])[0]
        self.assertTrue(state["is_branch_candidate"])
        self.assertTrue(state["is_probe_candidate"])
        self.assertIn("severe_blank_nonblank_competition", state["probe_reasons"])

    def test_repeated_existence_indecision_is_detected(self) -> None:
        states = ambiguity_states([[0.52, 0.48], [0.47, 0.53], [0.53, 0.47], [0.45, 0.55], [0.51, 0.49]])
        center = states[2]
        self.assertGreaterEqual(center["local_instability"]["existence"]["near_half_count"], 5)
        self.assertIn("unstable_symbol_existence", center["branch_reasons"])

    def test_identity_changes_in_blank_space_have_little_weight(self) -> None:
        states = ambiguity_states([[0.99, 0.01, 0.0], [0.99, 0.0, 0.01], [0.99, 0.01, 0.0]])
        self.assertLess(states[1]["local_instability"]["identity"]["weighted_js_mean"], 0.02)
        self.assertNotIn("unstable_nonblank_identity", states[1]["branch_reasons"])

    def test_feature_percentiles_expose_empirical_distributions(self) -> None:
        states = ambiguity_states([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]])
        summary = ambiguity_feature_percentiles(states)
        self.assertIn("95", summary["weighted_identity_js_mean"])
        self.assertGreaterEqual(summary["top1_probability"]["50"], 0.5)


if __name__ == "__main__":
    unittest.main()