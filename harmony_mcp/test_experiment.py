"""CPU-only checks for frozen backend identities and no-cost initialization."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import codex_batch, experiment
from .configuration import load_vib2mol_config
from .experiment import capture_backend_protocol, validate_backend_protocol


class ExperimentTests(unittest.TestCase):
    def test_checkpoint_and_sg_changes_reject_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "weights"
            weights.write_bytes(b"best")
            (root / "metadata").mkdir()
            for name in experiment.METADATA_FILES:
                (root / "metadata" / name).write_text("{}")
            (root / "scripts").mkdir()
            (root / "scripts/infer_lm.py").write_text("# legacy")
            for name in ("pred_spectrum.py", "regression_eval.py"):
                (root / name).write_text("# forward")
            config = {"checkpoints": {"harmonet": str(weights)}, "sg_window": 7,
                      "sg_order": 3, "device": "cuda:0", "metadata_dir": str(root / "metadata")}
            inverse = {"repo": str(root), "checkpoints": {"best": str(weights), "final": str(weights)},
                       "default_generator": "best"}
            with patch.object(experiment, "ROOT", root), \
                 patch.object(experiment, "load_config", return_value=config), \
                 patch.object(experiment, "validate_assets"), \
                 patch.object(experiment, "validate_vib2mol_assets", return_value=inverse):
                saved = capture_backend_protocol("inverse-search-v4")
                validate_backend_protocol(saved, capture_backend_protocol("inverse-search-v4"))
                config["sg_window"] = 19
                with self.assertRaisesRegex(ValueError, "sg_window"):
                    validate_backend_protocol(saved, capture_backend_protocol("inverse-search-v4"))
                config["sg_window"] = 7
                weights.write_bytes(b"changed-checkpoint")
                with self.assertRaisesRegex(ValueError, "files"):
                    validate_backend_protocol(saved, capture_backend_protocol("inverse-search-v4"))
                with self.assertRaisesRegex(ValueError, "no frozen backend"):
                    validate_backend_protocol(None, saved)

    def test_generator_configuration_relocates_and_supports_host_overrides(self):
        config = {"config_path": "/tmp/bundle/harmony_mcp/deployment.json", "base_dir": "..",
                  "vib2mol": {"repo": "legacy", "python": "venv/bin/python",
                              "checkpoints": {"best": "best.pth", "final": "final.pth"}}}
        with patch.dict("os.environ", {}, clear=True):
            values = load_vib2mol_config(config)
            self.assertEqual(values["checkpoints"]["best"], str(Path("/tmp/bundle/legacy/best.pth").resolve()))
            self.assertEqual(values["python"], str(Path("/tmp/bundle").resolve() / "venv/bin/python"))
        with patch.dict("os.environ", {"HARMONY_VIB2MOL_FINAL_CKPT": "/tmp/override.pth"}, clear=True):
            self.assertEqual(load_vib2mol_config(config)["checkpoints"]["final"], str(Path("/tmp/override.pth").resolve()))

    @patch.dict("os.environ", {"HARMONY_AGENT_MODEL": "fixture-model"})
    def test_prepare_only_and_resume_freeze_without_llm_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            question = root / "question.md"
            question.write_text("Infer structure from supplied spectra.")
            selection = root / "selection.json"
            selection.write_text(json.dumps({"tasks": [{"task_id": "Qtest",
                "question_path": str(question),
                "question_sha256": hashlib.sha256(question.read_bytes()).hexdigest()}]}))
            argv = ["batch", "--mcp-only", "--prepare-only", "--selection", str(selection),
                    "--output", str(root / "run")]
            protocol = {"schema": "test", "sg_window": 7}
            with patch("sys.argv", argv), patch("harmony_mcp.configuration.validate_assets"), \
                 patch("harmony_mcp.configuration.validate_vib2mol_assets"), \
                 patch.object(experiment, "capture_backend_protocol", return_value=protocol), \
                 patch.object(codex_batch.subprocess, "run") as run:
                codex_batch.main()
                run.assert_not_called()
            saved = json.loads((root / "run/selection.json").read_text())
            self.assertEqual(saved["backend_protocol"], protocol)
            argv = ["batch", "--mcp-only", "--resume", "--check-only", "--output", str(root / "run")]
            with patch("sys.argv", argv), patch("harmony_mcp.configuration.validate_assets"), \
                 patch("harmony_mcp.configuration.validate_vib2mol_assets"), \
                 patch.object(experiment, "capture_backend_protocol", return_value={**protocol, "sg_window": 19}), \
                 patch.object(codex_batch.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "backend changed"):
                    codex_batch.main()
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
