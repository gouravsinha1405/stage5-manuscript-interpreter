import unittest

from stage5_compare.selection import choose_candidate, devanagari_ratio


class CandidateSelectionTests(unittest.TestCase):
    def test_matching_candidates_are_selected_as_agreement(self) -> None:
        result = choose_candidate(
            {
                "status": "ok",
                "devanagari_text": "नमः",
                "hypotheses": [{"relative_score": 0.9}],
                "quality": {"decoder_stability": 0.9, "script_purity": 1.0, "warnings": []},
            },
            {"text": "नमः", "mean_confidence": 0.8},
        )

        self.assertEqual(result["selected_source"], "agreement")
        self.assertFalse(result["review_required"])

    def test_stronger_paddle_candidate_is_selected(self) -> None:
        result = choose_candidate(
            {
                "status": "ok",
                "devanagari_text": "abc",
                "hypotheses": [{"relative_score": 0.2}],
                "quality": {"decoder_stability": 0.2, "script_purity": 0.0, "warnings": ["bad"]},
            },
            {"text": "देवनागरी", "mean_confidence": 0.95},
        )

        self.assertEqual(result["selected_source"], "paddle")
        self.assertEqual(result["selected_text"], "देवनागरी")
        self.assertTrue(result["review_required"])

    def test_devanagari_ratio_excludes_non_letters(self) -> None:
        self.assertEqual(devanagari_ratio("नमः 123"), 1.0)


if __name__ == "__main__":
    unittest.main()