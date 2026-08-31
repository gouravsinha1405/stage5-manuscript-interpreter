import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from stage5_reconstruction.candidate_evidence import EvidenceScore
from stage5_reconstruction.contextual_refiner import ContextualPosteriorRefiner
from stage5_reconstruction.ctc_prefix_beam import ctc_prefix_beam_search
from stage5_reconstruction.reconstruction_tensor import DIAGNOSTIC_FEATURES, POSITIONAL_FEATURES, build_reconstruction_features, build_timestep_features, load_evidence_tensor
from stage5_reconstruction.symbol_metadata import CATEGORIES, classify_symbol


class ReconstructionCoreTests(unittest.TestCase):
    def test_symbol_metadata_classifies_devanagari_components(self) -> None:
        self.assertEqual(classify_symbol("क")["category"], "consonant")
        self.assertEqual(classify_symbol("ि")["category"], "dependent_vowel")
        self.assertTrue(classify_symbol("्")["is_virama"])
        self.assertEqual(classify_symbol("A")["category"], "latin")
        self.assertEqual(classify_symbol("", is_blank=True)["category"], "blank")

    def test_full_posterior_features_include_categories_and_padding_mask(self) -> None:
        evidence = {
            "model": {"blank_class_index": 0, "character_list": ["", "क", "ि", "्"]},
            "image": {"original_width": 100},
            "timesteps": [
                {"timestep": 0, "blank_probability": 0.1, "existence_probability": 0.9, "normalized_entropy": 0.2, "top1_probability": 0.8, "top1_top2_margin": 0.7, "best_nonblank_probability": 0.8, "blank_nonblank_gap": 0.7, "is_branch_candidate": True, "is_probe_candidate": False, "branch_reasons": ["weak_top1_probability", "competitive_identity_switch"], "probe_reasons": [], "x_center_estimate": 25, "valid_content_fraction": 1, "maps_to_padding": False},
                {"timestep": 1, "blank_probability": 1.0, "existence_probability": 0.0, "normalized_entropy": 0.0, "top1_probability": 1.0, "top1_top2_margin": 1.0, "best_nonblank_probability": 0.0, "blank_nonblank_gap": 1.0, "is_branch_candidate": False, "is_probe_candidate": False, "branch_reasons": [], "probe_reasons": [], "x_center_estimate": None, "valid_content_fraction": 0, "maps_to_padding": True},
            ],
        }
        posterior = torch.tensor([[0.1, 0.8, 0.1, 0.0], [1.0, 0.0, 0.0, 0.0]])
        representation = build_reconstruction_features(evidence, posterior)
        features, padding_mask, metadata = build_timestep_features(evidence, posterior)
        self.assertEqual(features.shape, (2, len(DIAGNOSTIC_FEATURES) + len(CATEGORIES) + len(POSITIONAL_FEATURES)))
        self.assertEqual(representation.diagnostic_features.shape, (2, len(DIAGNOSTIC_FEATURES)))
        self.assertEqual(representation.category_features.shape, (2, len(CATEGORIES)))
        self.assertEqual(representation.positional_features.shape, (2, len(POSITIONAL_FEATURES)))
        self.assertEqual(representation.feature_names[-2:], POSITIONAL_FEATURES)
        self.assertAlmostEqual(float(features[0, len(DIAGNOSTIC_FEATURES) + CATEGORIES.index("consonant")]), 0.8)
        self.assertAlmostEqual(float(representation.category_features[0].sum()), 1.0)
        self.assertEqual(float(representation.diagnostic_features[0, DIAGNOSTIC_FEATURES.index("competitive_identity_switch")]), 1.0)
        self.assertTrue(bool(padding_mask[1]))
        self.assertEqual(metadata[1]["category"], "consonant")

    def test_source_line_center_overrides_recognizer_local_center(self) -> None:
        evidence = {
            "model": {"blank_class_index": 0, "character_list": ["", "क"]},
            "image": {"original_width": 100},
            "timesteps": [{"timestep": 0, "blank_probability": 0.1, "existence_probability": 0.9, "normalized_entropy": 0.2, "top1_probability": 0.9, "top1_top2_margin": 0.8, "best_nonblank_probability": 0.9, "blank_nonblank_gap": 0.8, "is_branch_candidate": False, "is_probe_candidate": False, "branch_reasons": [], "probe_reasons": [], "x_center_estimate": 10, "source_line_x_center_estimate": 75, "valid_content_fraction": 1.0, "maps_to_padding": False}],
        }
        representation = build_reconstruction_features(evidence, torch.tensor([[0.1, 0.9]]))
        source_position = representation.positional_features[0, 1]
        diagnostic_position = representation.diagnostic_features[0, DIAGNOSTIC_FEATURES.index("normalized_source_x")]
        self.assertEqual(float(source_position), 0.75)
        self.assertEqual(float(diagnostic_position), 0.75)

    def test_zero_initialized_residual_refiner_preserves_posterior_and_gradients(self) -> None:
        raw = torch.tensor([[[0.1, 0.8, 0.1], [0.2, 0.2, 0.6]]])
        features = torch.randn(1, 2, 5)
        raw_before = raw.clone()
        model = ContextualPosteriorRefiner(3, 5, d_model=16, layers=1, heads=4, d_symbol=8, residual_scale=0.1, dropout=0.0)
        model.eval()
        output = model(raw, features, torch.tensor([[False, True]]))
        self.assertEqual(output["symbol_embedding"].shape, (1, 2, 8))
        self.assertEqual(output["contextual_embedding"].shape, (1, 2, 16))
        self.assertEqual(output["delta_logits"].shape, raw.shape)
        self.assertTrue(torch.allclose(output["refined_posterior"], raw, atol=1e-6))
        self.assertTrue(torch.allclose(output["refined_posterior"].sum(-1), torch.ones(1, 2)))
        self.assertTrue(torch.equal(raw, raw_before))
        loss = -torch.log(output["refined_posterior"][0, 0, 1])
        loss.backward()
        self.assertIsNotNone(model.correction_head.weight.grad)

    def test_probability_weighted_embedding_retains_competing_symbols(self) -> None:
        model = ContextualPosteriorRefiner(3, 1, d_model=4, layers=1, heads=2, d_symbol=2, dropout=0.0)
        with torch.no_grad():
            model.symbol_embedding.weight.copy_(torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 4.0]]))
        posterior = torch.tensor([[[0.12, 0.46, 0.42]]])
        embedding = model.probability_weighted_embedding(posterior)
        self.assertTrue(torch.allclose(embedding, torch.tensor([[[0.92, 1.68]]])))

    def test_loader_rejects_blank_index_mismatch(self) -> None:
        characters = ["", "क"]
        digest = hashlib.sha256("\n".join(characters).encode("utf-8")).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "raw_ctc_posterior.npy", np.asarray([[0.2, 0.8]], dtype=np.float32))
            evidence = {"model": {"vocab_size": 2, "blank_class_index": 0, "dictionary_sha256": digest}, "timesteps": [{}], "raw_posterior_tensor": {"storage": "npy_sidecar", "file": "raw_ctc_posterior.npy", "shape": [1, 2], "blank_class_index": 1, "dictionary_sha256": digest}}
            path = root / "ctc_evidence.json"
            path.write_text(json.dumps(evidence), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "blank class index"):
                load_evidence_tensor(path)

    def test_loader_rejects_hash_and_row_normalization_mismatches(self) -> None:
        characters = ["", "क"]
        digest = hashlib.sha256("\n".join(characters).encode("utf-8")).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "raw_ctc_posterior.npy", np.asarray([[0.2, 0.9]], dtype=np.float32))
            evidence = {"model": {"vocab_size": 2, "blank_class_index": 0, "dictionary_sha256": digest}, "timesteps": [{}], "raw_posterior_tensor": {"storage": "npy_sidecar", "file": "raw_ctc_posterior.npy", "shape": [1, 2], "blank_class_index": 0, "dictionary_sha256": "wrong"}}
            path = root / "ctc_evidence.json"
            path.write_text(json.dumps(evidence), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dictionary hash"):
                load_evidence_tensor(path)
            evidence["raw_posterior_tensor"]["dictionary_sha256"] = digest
            path.write_text(json.dumps(evidence), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not normalized"):
                load_evidence_tensor(path)

    def test_evidence_score_preserves_components_until_explicit_combination(self) -> None:
        score = EvidenceScore(raw_visual_score=-4.2, refined_visual_score=-3.9, akshara_structure_score=0.7, context_score=0.2)
        self.assertIsNone(score.final_score)
        combined = score.with_configured_final_score({"raw_visual_score": 1.0, "akshara_structure_score": 0.5})
        self.assertEqual(combined.raw_visual_score, -4.2)
        self.assertAlmostEqual(float(combined.final_score), -3.85)

    def test_prefix_beam_preserves_repeat_and_blank_separated_repeat(self) -> None:
        vocabulary = ["", "क"]
        repeated = ctc_prefix_beam_search(torch.tensor([[0.1, 0.9], [0.1, 0.9]]), vocabulary, beam_width=4, nbest=2)
        separated = ctc_prefix_beam_search(torch.tensor([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9]]), vocabulary, beam_width=4, nbest=2)
        self.assertEqual(repeated[0]["text"], "क")
        self.assertEqual(separated[0]["text"], "कक")
        self.assertGreater(repeated[0]["log_score"], repeated[1]["log_score"])


if __name__ == "__main__":
    unittest.main()