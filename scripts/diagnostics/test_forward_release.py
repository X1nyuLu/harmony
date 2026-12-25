"""Release-format compatibility tests using synthetic model state only."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from harmony_mcp.configuration import ROOT, load_config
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

    def test_model_directory_only_relocates_weights(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                "os.environ", {"HARMONY_MODEL_DIR": tmp}, clear=True):
            config = load_config()
            root = Path(tmp).resolve()
            self.assertEqual(Path(config["metadata_dir"]), ROOT / "metadata")
            # Emulate CLI startup with the environment set before import.
            cli = runpy.run_path(str(ROOT / "scripts/harmospec/predict_smiles.py"))
            args = cli["parse_args"](["--smiles", "CCO"])
            self.assertEqual(args.metadata_dataset_dir, ROOT / "metadata")
            for key, path in config["checkpoints"].items():
                self.assertEqual(Path(path), root / "checkpoints" / f"{key}.safetensors")
                self.assertEqual(cli["DEFAULT_CHECKPOINTS"][key], Path(path))
            self.assertEqual(args.harmonet_ckpt, Path(config["checkpoints"]["harmonet"]))

    def test_paired_harmonet_overrides_and_explicit_cli_paths(self):
        overrides = {"HARMONY_HARMONET_CKPT": "legacy/model.pth",
                     "HARMONY_METADATA_DIR": "legacy/encoding"}
        with patch.dict("os.environ", overrides, clear=True):
            config = load_config()
            args = parse_args(["--smiles", "CCO"])
            self.assertEqual(args.harmonet_ckpt, ROOT / "legacy/model.pth")
            self.assertEqual(args.metadata_dataset_dir, ROOT / "legacy/encoding")
            self.assertEqual(Path(config["checkpoints"]["harmonet"]), args.harmonet_ckpt)
            self.assertEqual(Path(config["metadata_dir"]), args.metadata_dataset_dir)
            args = parse_args(["--smiles", "CCO", "--harmonet-ckpt", "custom/model.pth",
                               "--metadata-dataset-dir", "custom/encoding"])
            self.assertEqual(args.harmonet_ckpt, Path("custom/model.pth"))
            self.assertEqual(args.metadata_dataset_dir, Path("custom/encoding"))
        for key, value in overrides.items():
            with self.subTest(key=key), patch.dict("os.environ", {key: value}, clear=True):
                with self.assertRaisesRegex(ValueError, "together"):
                    load_config()
                with self.assertRaisesRegex(ValueError, "together"):
                    parse_args(["--smiles", "CCO"])
