"""Regression test for batches with heterogeneous scientific metadata."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch_geometric.data import Data

from utils.metadata import MetadataCollater


class MixedMetadataCollaterTests(unittest.TestCase):
    def test_optional_fields_are_encoded_without_raw_dict_collation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metadata_schema.json").write_text(json.dumps({
                "version": "harmospec-metadata-v3",
                "categorical_fields": ["sample_phase"],
                "continuous_fields": ["matrix_boundary_cm1"],
                "processing_flags": ["baseline"],
            }))
            (root / "metadata_vocab.json").write_text(json.dumps({
                "sample_phase": {"unknown": 0, "gas": 1},
            }))
            (root / "metadata_train_stats.json").write_text(json.dumps({
                "matrix_boundary_cm1": {"mean": 1000.0, "std": 100.0},
            }))
            samples = [
                Data(
                    x=torch.ones((1, 2)),
                    metadata_record={
                        "sample_phase": "gas",
                        "matrix_boundary_cm1": 1100.0,
                        "processing_flags": {"baseline": True},
                    },
                ),
                Data(
                    x=torch.ones((1, 2)),
                    metadata_record={
                        "sample_phase": "unknown",
                        "matrix_boundary_cm1": None,
                        "processing_flags": {},
                    },
                ),
            ]
            batch = MetadataCollater(root)(samples)
            self.assertEqual(tuple(batch.metadata_categorical.shape), (2, 12))
            self.assertEqual(batch.metadata_continuous_mask[:, 0].tolist(), [True, False])
            self.assertEqual(batch.metadata_processing_flags[:, 0].tolist(), [1.0, 0.0])
            self.assertEqual(samples[0].metadata_record["sample_phase"], "gas")


if __name__ == "__main__":
    unittest.main()
