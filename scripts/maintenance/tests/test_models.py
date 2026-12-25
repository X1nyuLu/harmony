"""Offline release tests with no torch, model weights or Hub account."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.maintenance.verify_models import ROOT, PINNED, forward_files, verify


class ModelTests(unittest.TestCase):
    def test_deployment_and_manifest_agree(self):
        manifest = json.loads(PINNED.read_text())
        checkpoints, metadata = forward_files()
        self.assertEqual(len(checkpoints), 7)
        self.assertCountEqual([f["path"] for f in metadata], [
            "metadata/metadata_schema.json", "metadata/metadata_train_stats.json",
            "metadata/metadata_vocab.json"])
        verify(ROOT, metadata)
        models = {Path(f["path"]).stem: f for f in checkpoints}
        self.assertEqual(len(models), 7)
        self.assertEqual(models["harmonet"]["epoch"], 99)
        self.assertTrue(models["harmonet"]["model_name"].endswith("_seam"))
        for file in ("harmony_mcp/deployment.json", "examples/mcp.deployment.json"):
            config = json.loads((ROOT / file).read_text())
            self.assertEqual(config["checkpoints"], {
                key: "../harmony-hf/" + item["path"] for key, item in models.items()})
            base = (ROOT / file).parent / config["base_dir"]
            self.assertEqual((base / config["metadata_dir"]).resolve(), ROOT / "metadata")
            for key in ("sg_order", "sg_window"):
                self.assertEqual(config[key], manifest["protocol"][key])

    def test_wrong_content_and_unresolved_lfs(self):
        item = {"path": "example", "sha256": hashlib.sha256(b"test").hexdigest(), "size": 4}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            file = root / item["path"]
            with self.assertRaisesRegex(ValueError, "Missing"):
                verify(root, [item])
            file.write_bytes(b"test")
            verify(root, [item])
            file.write_bytes(b"fail")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify(root, [item])
            file.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaisesRegex(ValueError, "git lfs pull"):
                verify(root, [item])
