import unittest

from stage5_compare.microcrop import (
    branch_candidate_regions,
    crop_hypotheses,
    descriptive_view_agreement,
    high_uncertainty_regions,
    probe_candidate_regions,
    selected_ambiguity_regions,
    selected_probe_regions,
)


class MicrocropTests(unittest.TestCase):
    def test_high_entropy_timesteps_become_contiguous_regions(self) -> None:
        timesteps = [
            {"timestep": 0, "normalized_entropy": 0.2, "x_start_estimate": 0, "x_end_estimate": 10},
            {"timestep": 1, "normalized_entropy": 0.8, "x_start_estimate": 10, "x_end_estimate": 20},
            {"timestep": 2, "normalized_entropy": 0.9, "x_start_estimate": 20, "x_end_estimate": 30},
            {"timestep": 3, "normalized_entropy": 0.4, "x_start_estimate": 30, "x_end_estimate": 40},
        ]
        regions = high_uncertainty_regions(timesteps, 0.67)
        self.assertEqual(regions[0]["timestep_start"], 1)
        self.assertEqual(regions[0]["timestep_end"], 2)
        self.assertEqual(regions[0]["x_start"], 10)
        self.assertEqual(regions[0]["x_end"], 30)

    def test_hypotheses_are_overlapping_and_bounded(self) -> None:
        crops = crop_hypotheses({"x_start": 40, "x_end": 60}, 100, min_width=24)
        self.assertGreaterEqual(len(crops), 3)
        self.assertTrue(all(0 <= item["x_start"] < item["x_end"] <= 100 for item in crops))
        self.assertGreater(len({(item["x_start"], item["x_end"]) for item in crops}), 3)

    def test_agreement_is_descriptive_not_probability_fusion(self) -> None:
        result = descriptive_view_agreement(["क", "क", "प"])
        self.assertEqual(result["dominant_symbol_counts"][0], {"symbol": "क", "view_count": 2})
        self.assertIn("not probability fusion", result["interpretation"])

    def test_compound_branch_regions_route_low_entropy_ties(self) -> None:
        timesteps = [
            {"timestep": 0, "normalized_entropy": 0.1, "x_start_estimate": 0, "x_end_estimate": 10, "is_branch_candidate": False, "branch_reasons": []},
            {"timestep": 1, "normalized_entropy": 0.1, "x_start_estimate": 10, "x_end_estimate": 20, "is_branch_candidate": True, "branch_reasons": ["small_top1_top2_margin"]},
            {"timestep": 2, "normalized_entropy": 0.1, "x_start_estimate": 20, "x_end_estimate": 30, "is_branch_candidate": True, "branch_reasons": ["weak_top1_probability"]},
        ]
        regions = branch_candidate_regions(timesteps)
        self.assertEqual(regions[0]["timestep_start"], 1)
        self.assertEqual(regions[0]["branch_reason_counts"]["small_top1_top2_margin"], 1)
        selected, method = selected_ambiguity_regions(timesteps, selection_mode="compound", entropy_threshold=0.67)
        self.assertEqual(method, "compound_branch_policy")
        self.assertEqual(selected, regions)

    def test_probe_regions_consolidate_one_timestep_gap_and_preserve_contributors(self) -> None:
        timesteps = [
            {"timestep": 0, "normalized_entropy": 0.1, "x_start_estimate": 0, "x_end_estimate": 10, "is_probe_candidate": True, "probe_reasons": ["very_weak_top1_probability"]},
            {"timestep": 1, "normalized_entropy": 0.1, "x_start_estimate": 10, "x_end_estimate": 20, "is_probe_candidate": False, "probe_reasons": []},
            {"timestep": 2, "normalized_entropy": 0.2, "x_start_estimate": 20, "x_end_estimate": 30, "is_probe_candidate": True, "probe_reasons": ["competitive_identity_reversal"]},
        ]
        regions = probe_candidate_regions(timesteps, max_gap_timesteps=1)
        self.assertEqual(regions[0]["contributing_probe_timesteps"], [0, 2])
        self.assertEqual(regions[0]["merged_gap_timestep_count"], 1)
        selected, method = selected_probe_regions(timesteps, selection_mode="probe", entropy_threshold=0.67, max_gap_timesteps=1)
        self.assertEqual(method, "compound_probe_policy")
        self.assertEqual(selected, regions)


if __name__ == "__main__":
    unittest.main()