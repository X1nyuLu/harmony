"""Offline contract checks for the HarmoSpec test split bundled with the source."""
import csv
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

from scripts.evaluation.check_harmospec_scores import REFERENCE, check_scores
from scripts.maintenance import verify_models
from scripts.maintenance.verify_models import PINNED, TEST_PINNED, ROOT, forward_files, split_files, verify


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

    def test_source_assets_have_materialized_bytes(self):
        weights, local = forward_files()
        self.assertEqual(len(weights), 7)
        self.assertEqual(len(local), 3)
        self.assertTrue(all(f["path"].startswith("checkpoints/") for f in weights))
        self.assertTrue(all(f["path"].startswith("metadata/") for f in local))
        verify(ROOT, local + split_files())
        self.assertEqual(TEST_PINNED.read_bytes(), (ROOT / "test/manifest.json").read_bytes())

    def test_hub_request_only_downloads_weights(self):
        fetch = Mock()
        weights, local = forward_files()
        with tempfile.TemporaryDirectory() as temp:
            args = ["verify_models.py", "--model-dir", temp, "--repo-id", "example/harmony",
                    "--revision", "fixed", "--with-test"]
            hub = SimpleNamespace(snapshot_download=fetch)
            with patch.dict("sys.modules", {"huggingface_hub": hub}), patch("sys.argv", args), \
                    patch.object(verify_models, "verify") as check, patch("builtins.print"):
                verify_models.main()
            fetch.assert_called_once_with(repo_id="example/harmony", revision="fixed",
                                          local_dir=str(Path(temp).resolve()),
                                          allow_patterns=[f["path"] for f in weights])
            self.assertEqual(check.call_count, 2)
            self.assertEqual(check.call_args_list[0].args, (ROOT, local + split_files()))
            self.assertEqual(check.call_args_list[1].args, (Path(temp).resolve(), weights))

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
