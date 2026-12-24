"""Release-format compatibility tests using synthetic model state only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from harmony_mcp.configuration import load_config
from physical_validation.utils import resolve_checkpoint
from scripts.harmospec.predict_smiles import parse_args, explicit_metadata
from utils.checkpoints import load_weights


class ForwardReleaseTest(unittest.TestCase):
    def test_weights_preserve_buffers_and_check_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "arbitrary.safetensors"
            state = {"x": torch.arange(8), "y": torch.randn(2, 4)}
            model_name = "equiformer_v3_l6_c128_d6"
            save_file(state, path, metadata={"model_name": model_name, "task": "forces", "epoch": "185"})
            self.assertEqual(resolve_checkpoint(checkpoint=path)[1:], (model_name, "qme14s-sp", "forces"))
            with self.assertRaisesRegex(ValueError, "expected energy"):
                load_weights(path, "cpu", task="energy")
            with self.assertRaisesRegex(ValueError, "expected other"):
                load_weights(path, "cpu", model_name="other")
            legacy = path.with_suffix(".pth")
            torch.save({"model": state, "epoch": 185}, legacy)
            for source in (path, legacy):
                new = load_weights(source, "cpu", task="forces")
                self.assertEqual(set(state), set(new))
                for k in new:
                    self.assertTrue(torch.equal(new[k], state[k]))

    def test_condition_defaults_and_validation(self):
        args = parse_args(["--smiles", "CCO"])
        self.assertEqual(json.loads(args.metadata_json), {})
        self.assertIsNone(parse_args(["--smiles", "CCO", "--common-metadata"]).metadata_json)
        for value in ({"ir": {}, "sample_phase": "solid"}, {"matrix_boundary_cm1": 5000}):
            with self.assertRaises(ValueError):
                explicit_metadata(json.dumps(value), None)

    def test_mcp_model_directory_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                "os.environ", {"HARMONY_MODEL_DIR": tmp}, clear=True):
            config = load_config()
            root = Path(tmp).resolve()
            self.assertEqual(Path(config["metadata_dir"]), root / "metadata")
            for key, path in config["checkpoints"].items():
                self.assertEqual(Path(path), root / "checkpoints" / f"{key}.safetensors")
