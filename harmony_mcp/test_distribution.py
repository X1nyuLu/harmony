"""Archive tests use fake weights; no model deserialization or GPU required."""
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from .configuration import CHECKPOINT_FLAGS, METADATA_FILES, load_config, load_vib2mol_config
from .distribution import build, client_config, collect_files, json_bytes, safe_relative, verify


class DistributionTests(unittest.TestCase):
    def fixture(self, directory):
        source = directory / "weight.bin"
        source.write_bytes(b"fake weight")
        files = {f"checkpoints/{key}.pth": source for key in CHECKPOINT_FLAGS}
        files.update({f"vib2mol_runtime/checkpoints/{key}.pth": source for key in ("best", "final")})
        files.update({"metadata/" + name: source for name in METADATA_FILES})
        config = {"schema": "harmony-mcp-deployment-v1", "base_dir": "..", "device": "cpu",
                  "metadata_dir": "metadata", "output_dir": "results", "sg_window": 7, "sg_order": 3,
                  "checkpoints": {key: f"checkpoints/{key}.pth" for key in CHECKPOINT_FLAGS},
                  "vib2mol": {"repo": "vib2mol_runtime", "python": ".venv-inverse/bin/python",
                              "default_generator": "best", "checkpoints": {
                                  "best": "checkpoints/best.pth", "final": "checkpoints/final.pth"}}}
        return files, {"harmony_mcp/deployment.json": json_bytes(config)}, [], config

    def test_full_archive_relocation_integrity_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            files, generated, resources, config = self.fixture(directory)
            output = directory / "bundle.tar.gz"
            with patch("harmony_mcp.distribution.load_config", return_value=config), patch(
                "harmony_mcp.distribution.collect_files", return_value=(files, generated, resources)
            ):
                build(output, include_weights=True)
                with self.assertRaises(FileExistsError):
                    build(output, include_weights=True)
            with tarfile.open(output) as archive:
                self.assertTrue(all(name.startswith("harmony-mcp/") for name in archive.getnames()))
                archive.extractall(directory / "moved", filter="data")
            target = directory / "moved/harmony-mcp"
            with patch.dict("os.environ", {}, clear=True):
                self.assertTrue(verify(target)["weights_included"])
                native = load_vib2mol_config(load_config(target / "harmony_mcp/deployment.json"))
                self.assertEqual(native["checkpoints"]["best"], str(target.resolve() / "vib2mol_runtime/checkpoints/best.pth"))
            (target / "checkpoints/energy.pth").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Integrity check failed"):
                verify(target)

    def test_source_collection_has_native_tokens_but_no_private_artifacts(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            # Exercise the allowlist without requiring a private sibling checkout.
            config = load_config()
            root = Path(directory)
            config["metadata_dir"] = str(root / "metadata")
            config["vib2mol"]["repo"] = str(root)
            for relative in ("scripts/infer_lm.py", "LICENSE", "metadata/metadata_vocab.json",
                             "metadata/metadata_train_stats.json", "metadata/metadata_schema.json"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")
            for name in ("FormulaTokenizer", "MolTokenizer"):
                folder = root / "models" / name
                folder.mkdir(parents=True)
                (folder / "tokenizer.json").write_text("{}")
                (folder / "tokenizer_config.json").write_text("{}")
            files, generated, resources = collect_files(config)
        self.assertIn("vib2mol_runtime/models/FormulaTokenizer/tokenizer.json", files)
        self.assertIn("vib2mol_runtime/scripts/infer_lm.py", files)
        self.assertIn("launch.py", files)
        self.assertFalse(any(name.endswith((".pth", ".safetensors")) for name in files))
        self.assertFalse(any("datasets" in Path(name).parts or "results" in Path(name).parts
                             or "codex" in name or name.endswith(".lmdb") for name in files))
        self.assertEqual(len(resources), 9)
        config = json.loads(generated["harmony_mcp/deployment.json"])
        self.assertEqual((config["sg_window"], config["sg_order"]), (14, 3))
        for name in ("LICENSE", "NOTICE", "licenses/e3nn-MIT.txt", "licenses/EquiformerV2-MIT.txt"):
            self.assertIn(name, files)
        self.assertEqual(config["checkpoints"]["harmonet"], "checkpoints/harmonet.safetensors")
        self.assertEqual(config["vib2mol"]["repo"], "vib2mol_runtime")

    def test_client_schemas_and_cpu_policy(self):
        local = client_config(Path("/tmp/a bundle"), "opencode", device="cpu")["mcp"]["harmony"]
        self.assertEqual(local["type"], "local")
        self.assertEqual(local["command"][1], str(Path("/tmp/a bundle/launch.py").resolve()))
        self.assertEqual(local["environment"]["HARMONY_CPU_ONLY"], "1")
        generic = client_config(Path("/tmp/bundle"), "generic")["mcpServers"]["harmony"]
        self.assertEqual(generic["args"], [str(Path("/tmp/bundle/launch.py").resolve())])
        self.assertNotIn("HARMONY_CPU_ONLY", generic["env"])

    def test_manifest_path_safety(self):
        for name in ("../secret", "/etc/passwd", "a/../../x", "a\\b", ""):
            with self.assertRaises(ValueError):
                safe_relative(name)


if __name__ == "__main__":
    unittest.main()
