"""Tests for the same-pool legacy SpecGNN comparison."""

import json
import tempfile
import unittest
from pathlib import Path

from vib2mol_harmony.legacy_specgnn_rerank import compare_same_pool, verify_scope


class LegacySpecGNNRerankTests(unittest.TestCase):
    def test_clean_scope_requires_clean_dataset_path(self):
        with self.assertRaises(ValueError):
            verify_scope(Path("checkpoints/harmospec-v3/specgnn/epoch1.pth"),
                         "clean-heldout")
        verify_scope(Path("checkpoints/harmospec-v3/specgnn/epoch1.pth"),
                     "overlap-exploratory")

    def test_comparison_checks_pool_and_record_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "manifest.json").write_text(json.dumps({
                "candidate_file_sha256": "pool-a"}))
            (path / "per_record.jsonl").write_text(json.dumps({
                "index": 0, "filename": "3", "harmony_correct": True}) + "\n")
            spec = [{"index": 0, "filename": "3", "specgnn_correct": False,
                     "scores": [0.2, 0.8]}]
            result = compare_same_pool(spec, path, "pool-a")
            self.assertEqual(result["harmony_minus_specgnn"], 1.0)
            with self.assertRaises(ValueError):
                compare_same_pool(spec, path, "pool-b")


if __name__ == "__main__":
    unittest.main()
