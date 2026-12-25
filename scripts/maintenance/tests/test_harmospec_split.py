"""Offline contract checks for the optional HarmoSpec test split."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluation.check_harmospec_scores import REFERENCE, check_scores
from scripts.maintenance.verify_models import PINNED, TEST_PINNED, split_files


class TestSplit(unittest.TestCase):
    def test_separate_asset_lists(self):
        model = json.loads(PINNED.read_text())
        split = json.loads(TEST_PINNED.read_text())
        self.assertEqual(len(model["files"]), 10)
        self.assertEqual(split["grid"], model["grid"])
        self.assertEqual({item["path"] for item in split_files()},
                         {"test/records.jsonl", "test/spectra.npz"})
        self.assertEqual(sum(split["by_source_and_modality"].values()), split["records"])
        self.assertEqual(sum(v[0] for v in REFERENCE.values()), split["records"])

    def test_score_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            offset = 0
            for task, (size, score, _) in REFERENCE.items():
                path = folder / f"harmonet_{task}_per_sample.csv"
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["sample_index", "canonical_smiles", "cosine", "task",
                                     "sample_phase", "preparation", "matrix_high", "matrix_low"])
                    for i in range(size):
                        writer.writerow([offset+i, f"M{(offset+i) % 1921}", score, task,
                                         str(i % 9), "unknown", "none", "none"])
                offset += size
            self.assertEqual(check_scores(folder)["condition_groups"], 18)
            lines = path.read_text().splitlines()
            duplicate = lines.copy()
            duplicate[-1] = duplicate[-2]
            path.write_text("\n".join(duplicate))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                check_scores(folder)
            path.write_text("\n".join(lines[:-1]))
            with self.assertRaisesRegex(ValueError, "expected 252"):
                check_scores(folder)
