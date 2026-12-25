import argparse
import ast
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from .configuration import ROOT, CHECKPOINT_FLAGS, METADATA_FILES, load_config
from .deploy import sha256, verify, write_json


class DeploymentTests(unittest.TestCase):
    def test_relocation_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            (source / "harmony_mcp").mkdir(parents=True)
            (source / "metadata").mkdir()
            for name in METADATA_FILES:
                (source / "metadata" / name).write_text("{}")
            (source / "weight.pth").write_bytes(b"test weight, not torch data")
            config = {"schema": "harmony-mcp-deployment-v1", "base_dir": "..",
                      "checkpoints": dict.fromkeys(CHECKPOINT_FLAGS, "weight.pth"),
                      "metadata_dir": "metadata", "output_dir": "results", "device": "cpu",
                      "sg_window": 19, "sg_order": 4}
            write_json(source / "harmony_mcp/deployment.json", config)
            entries = {p.relative_to(source).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                       for p in source.rglob("*") if p.is_file()}
            write_json(source / "manifest.json", {"schema": "harmony-mcp-bundle-v1", "status": "complete", "files": entries})
            target = Path(tmp) / "moved"
            shutil.move(str(source), target)
            with patch.dict("os.environ", {"HARMONY_MODEL_DIR": str(source)}, clear=True), \
                    patch("harmony_mcp.configuration.ROOT", target.resolve()):
                verify(target)
                loaded = load_config()
            self.assertEqual(loaded["checkpoints"]["energy"], str(target.resolve() / "weight.pth"))
            self.assertEqual(loaded["metadata_dir"], str(target.resolve() / "metadata"))
            (target / "weight.pth").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Integrity check failed"):
                verify(target)

    def test_explicit_deployment_keeps_its_asset_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            custom = json.loads((ROOT / "harmony_mcp/deployment.json").read_text())
            custom.update(base_dir=".", metadata_dir="encoding")
            custom["checkpoints"]["harmonet"] = "local/model.pth"
            write_json(root / "custom.json", custom)
            with patch.dict("os.environ", {"HARMONY_MODEL_DIR": "other-models",
                                           "HARMONY_DEPLOYMENT_CONFIG": str(root / "custom.json")}, clear=True):
                loaded = load_config()
            self.assertEqual(Path(loaded["metadata_dir"]), root / "encoding")
            for key, value in loaded["checkpoints"].items():
                self.assertEqual(Path(value), (root / custom["checkpoints"][key]).resolve())

    def test_explicit_metadata_requires_no_training_lmdb(self):
        # Isolate validation from GPU/PyG imports; test the actual production function.
        tree = ast.parse((ROOT / "scripts/harmospec/predict_smiles.py").read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "validate_args")
        module = ast.Module(body=[function], type_ignores=[])
        namespace = {"argparse": argparse, "Path": Path, "Chem": Mock(), "validate_sg": Mock()}
        exec(compile(module, "predict_smiles.validate_args", "exec"), namespace)
        with tempfile.TemporaryDirectory() as tmp:
            for name in METADATA_FILES:
                (Path(tmp) / name).write_text("{}")
            args = argparse.Namespace(top_metadata=1, min_metadata_count=1, num_conformers=1,
                                      max_opt_conformers=1, sg_window=19, sg_order=4,
                                      smiles="CCO", metadata_json="{}", metadata_dataset_dir=Path(tmp),
                                      list_metadata=True)
            namespace["validate_args"](args)
            args.metadata_json = None
            with self.assertRaises(FileNotFoundError):
                namespace["validate_args"](args)


if __name__ == "__main__":
    unittest.main()
