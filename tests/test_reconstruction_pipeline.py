import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from stage5_reconstruction.contextual_refiner import ContextualPosteriorRefiner
from stage5_reconstruction.reconstruction_pipeline import ReconstructionConfig, reconstruct_evidence_line, validate_checkpoint_compatibility
from stage5_reconstruction.reconstruction_report import write_reconstruction_report
from stage5_reconstruction.self_supervised_losses import (
    corrupt_posterior_input,
    high_confidence_anchor_loss,
    posterior_kl_loss,
    visual_tether_loss,
)
from stage5_reconstruction.vidyut_evidence import VidyutEvidenceProvider


class ReconstructionPipelineTests(unittest.TestCase):
    def test_self_supervised_losses_and_optimizer_change_parameters(self) -> None:
        raw = torch.tensor([[[0.1, 0.8, 0.1], [0.2, 0.2, 0.6]]])
        padding = torch.tensor([[False, False]])
        corrupted, masked = corrupt_posterior_input(raw, padding, mask_probability=1.0, span_length=1)
        self.assertTrue(masked.all())
        model = ContextualPosteriorRefiner(3, 2, d_model=16, layers=1, heads=4, dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        before = model.correction_head.weight.detach().clone()
        output = model(corrupted, torch.zeros(1, 2, 2), padding)["refined_posterior"]
        target = raw.flip(1)
        losses = {
            "masked_loss": posterior_kl_loss(output, target, masked),
            "denoise_loss": posterior_kl_loss(output, raw, ~padding),
            "tether_loss": visual_tether_loss(output, corrupted, torch.tensor([[True, False]]), padding),
            "anchor_loss": high_confidence_anchor_loss(output, raw, torch.tensor([[0.95, 0.95]]), torch.tensor([[False, False]]), padding),
        }
        total = sum(losses.values())
        optimizer.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        self.assertGreaterEqual(float(total.detach()), 0.0)
        self.assertFalse(torch.equal(before, model.correction_head.weight))

    def test_vidyut_unavailable_and_available_evidence_never_deletes_candidate(self) -> None:
        unavailable = VidyutEvidenceProvider().assess("क")
        available = VidyutEvidenceProvider(lambda text: {"kosha_match": text == "क", "analyses": [{"lemma": text}]}).assess("क")
        self.assertFalse(unavailable["engine_available"])
        self.assertTrue(unavailable["candidate_retained"])
        self.assertTrue(available["engine_available"])
        self.assertTrue(available["candidate_retained"])

    def test_checkpoint_contract_rejects_older_feature_architecture(self) -> None:
        config = ReconstructionConfig(d_symbol=96, d_model=128, transformer_layers=3, attention_heads=4)
        evidence = {"model": {"dictionary_sha256": "current-hash", "blank_class_index": 0}}
        valid_contract = {"vocab_size": 570, "feature_dim": 39, "d_symbol": 96, "d_model": 128, "transformer_layers": 3, "attention_heads": 4, "dictionary_sha256": "current-hash", "blank_class_index": 0}
        validate_checkpoint_compatibility({"contract": valid_contract}, raw=torch.zeros(186, 570), feature_dim=39, evidence=evidence, config=config)
        invalid_values = {"vocab_size": 569, "feature_dim": 25, "d_symbol": 64, "d_model": 64, "transformer_layers": 2, "attention_heads": 2, "dictionary_sha256": "old-hash", "blank_class_index": 1}
        for field, invalid_value in invalid_values.items():
            with self.subTest(field=field):
                mismatch = {**valid_contract, field: invalid_value}
                with self.assertRaisesRegex(ValueError, field):
                    validate_checkpoint_compatibility({"contract": mismatch}, raw=torch.zeros(186, 570), feature_dim=39, evidence=evidence, config=config)

    def test_pipeline_uses_mandatory_sidecar_and_preserves_untrained_raw_beam(self) -> None:
        characters = ["", "क", "ि"]
        posterior = np.asarray([[0.1, 0.8, 0.1], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
        dictionary_hash = hashlib.sha256("\n".join(characters).encode("utf-8")).hexdigest()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            np.save(root / "raw_ctc_posterior.npy", posterior)
            timesteps = []
            for index, row in enumerate(posterior):
                timesteps.append({"timestep": index, "blank_probability": float(row[0]), "existence_probability": float(1 - row[0]), "normalized_entropy": 0.1, "top1_probability": float(row.max()), "top1_top2_margin": 0.7, "blank_nonblank_gap": 0.7, "is_branch_candidate": False, "is_probe_candidate": False, "branch_reasons": [], "probe_reasons": [], "maps_to_padding": False, "valid_content_fraction": 1.0, "x_center_estimate": index * 10 + 5, "source_line_x_start_estimate": index * 10, "source_line_x_end_estimate": index * 10 + 10})
            evidence = {"line_id": "synthetic_line", "model": {"vocab_size": 3, "blank_class_index": 0, "character_list": characters, "dictionary_sha256": dictionary_hash}, "image": {"original_width": 40}, "decoded_reference": {"paddle_top1_text": "कि", "paddle_reported_score": 0.9, "ctc_collapse_matches_paddle": True}, "raw_posterior_tensor": {"storage": "npy_sidecar", "file": "raw_ctc_posterior.npy", "shape": [4, 3], "dtype": "float32", "blank_class_index": 0, "dictionary_sha256": dictionary_hash}, "timesteps": timesteps}
            path = root / "ctc_evidence.json"
            path.write_text(json.dumps(evidence), encoding="utf-8")
            feature_path = root / "reconstruction_features.pt"
            result = reconstruct_evidence_line(path, ReconstructionConfig(d_symbol=8, d_model=16, transformer_layers=1, attention_heads=4, beam_width=4, nbest=2), feature_output_path=feature_path)
            feature_artifact = torch.load(feature_path, weights_only=True)
            report_path = root / "report.html"
            write_reconstruction_report(result, report_path)
            report = report_path.read_text(encoding="utf-8")
        self.assertEqual(result["raw_ctc_nbest"][0]["text"], result["refined_ctc_nbest"][0]["text"])
        self.assertEqual(result["paddle_decoder_reference"]["paddle_top1_text"], "कि")
        self.assertEqual(result["refined_ctc_nbest"][0]["source_posterior"], "torch_contextual_refinement_untrained_zero_initialized")
        self.assertLess(result["model"]["refiner"]["raw_refined_max_abs_drift"], 1e-6)
        self.assertFalse(result["normalized_interpreted_reconstruction"]["candidate_text"])
        self.assertIn("Paddle Decoder Reference", report)
        self.assertIn("Akshara Provenance", report)
        self.assertEqual(feature_artifact["raw_posterior"].shape, (4, 3))
        self.assertEqual(feature_artifact["derived_features"].shape[0], 4)
        self.assertEqual(feature_artifact["category_features"].shape[0], 4)
        self.assertEqual(feature_artifact["contextual_embeddings"].shape, (4, 16))
        self.assertTrue(torch.allclose(feature_artifact["refined_posterior"].sum(-1), torch.ones(4)))
        self.assertEqual(feature_artifact["metadata"]["source_stage5_artifact"], str(path.resolve()))
        self.assertEqual(feature_artifact["symbol_metadata"][1]["category"], "consonant")
        self.assertEqual(feature_artifact["timestep_evidence"][0]["source_line_x_start_estimate"], 0)


if __name__ == "__main__":
    unittest.main()