import unittest
import tempfile
from pathlib import Path

import lmdb

import numpy as np

from scripts.harmospec.match_legacy_nist_metadata import match_one
from scripts.harmospec.build_legacy_nist_harmonet import training_record
from scripts.harmospec.prepare_legacy_joint_harmonet import mask_nist_holdout_metadata
from utils.dataloader import ExpSpecDataset


def candidate(identifier, spectrum, mask, phase="gas"):
    return {
        "experimental_id": identifier,
        "source": "nist", "modality": "ir", "canonical_smiles": "CCO",
        "experimental_spectrum": spectrum,
        "valid_mask": mask,
        "sample_phase": phase, "preparation": "gas_cell",
        "matrix_high": "none", "matrix_low": "none",
        "matrix_boundary_cm1": None,
    }


class NistMetadataTests(unittest.TestCase):
    def setUp(self):
        self.spectrum = np.zeros(1024, dtype=np.float32)
        self.spectrum[100] = 1
        self.spectrum[500] = 0.6
        self.mask = np.ones(1024, dtype=bool)
        self.mask[:70] = False

    def test_common_mask_selects_spectrum_supported_candidate(self):
        alternative = np.zeros(1024, dtype=np.float32)
        alternative[250] = 1
        lookup = {
            "good": candidate("good", self.spectrum, self.mask),
            "bad": candidate("bad", alternative, self.mask, phase="liquid"),
        }
        result = match_one(
            {"smiles": "CCO", "ir": self.spectrum},
            {"status": "ambiguous_kept", "candidate_ids": ["bad", "good"]},
            lookup, .9, .95, .05, .9,
        )
        self.assertEqual(result["match_status"], "spectrum_inferred")
        self.assertEqual(result["selected_experimental_id"], "good")
        self.assertGreater(result["common_coverage"], .9)

    def test_disagreement_without_margin_stays_unknown(self):
        lookup = {
            "one": candidate("one", self.spectrum, self.mask),
            "two": candidate("two", self.spectrum.copy(), self.mask, phase="liquid"),
        }
        result = match_one(
            {"smiles": "CCO", "ir": self.spectrum},
            {"status": "ambiguous_kept", "candidate_ids": ["one", "two"]},
            lookup, .9, .95, .05, .9,
        )
        self.assertEqual(result["match_status"], "unresolved")
        self.assertIsNone(result["selected_metadata"])

    def test_training_record_uses_field_level_metadata_masks(self):
        sidecar = {
            "selected_metadata": {
                "sample_phase": "gas", "preparation": "gas_cell",
                "matrix_high": "none", "matrix_low": "none",
                "matrix_boundary_cm1": None,
            },
            "selected_experimental_id": "nist-image",
            "match_status": "unique_spectrum_supported",
            "candidates": [{"cosine_common_mask": 0.98}],
            "best_minus_second_cosine": None,
            "common_coverage": 0.95,
        }
        row = training_record(
            {"ir": self.spectrum}, sidecar, "CCO", {"ir": self.spectrum},
            "train", 0, 3, "direct", None,
        )
        self.assertIsInstance(row["metadata_available"], dict)
        self.assertIsInstance(row["metadata_inferred"], dict)
        self.assertTrue(row["metadata_available"]["sample_phase"])
        self.assertFalse(row["metadata_available"]["matrix_boundary_cm1"])

    def test_joint_harmospec_name_keeps_both_modalities(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "harmospec-legacy-nist-sdbs-joint-available-v1/train.lmdb"
            path.parent.mkdir()
            lmdb.open(str(path), subdir=False, map_size=1 << 20).close()
            dataset = ExpSpecDataset(str(path))
        self.assertEqual(
            dataset.target_keys, ("ir", "raman", "exp_ir", "exp_raman"),
        )

    def test_nist_holdout_metadata_does_not_use_target_inference(self):
        record = {
            "sample_phase": "gas", "preparation": "gas_cell",
            "matrix_high": "none", "matrix_low": "none",
            "matrix_boundary_cm1": None,
            "metadata_available": {"sample_phase": True},
            "metadata_inferred": {"sample_phase": True},
            "metadata_match_status": "spectrum_inferred",
        }
        masked = mask_nist_holdout_metadata(record)
        self.assertEqual(record["sample_phase"], "gas")
        self.assertEqual(masked["sample_phase"], "unknown")
        self.assertFalse(any(masked["metadata_available"].values()))
        self.assertFalse(any(masked["metadata_inferred"].values()))
        self.assertEqual(masked["metadata_match_status"], "spectrum_inferred")


if __name__ == "__main__":
    unittest.main()
