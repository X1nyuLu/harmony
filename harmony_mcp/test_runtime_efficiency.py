"""Regression checks for input paths, runtime identity and compact status."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import backend
from .analysis import load_channels
from .provenance import runtime_files


class RuntimeEfficiencyTests(unittest.TestCase):
    def test_relative_input_provenance_matches_reader(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ir.txt"
            path.write_text("400 0.1\n800 1\n1600 0.2\n")
            with patch.dict(os.environ, {"HARMONY_INPUT_DIR": temporary}):
                arrays, evidence = load_channels({"ir": {"path": "ir.txt"}})
                self.assertEqual(len(arrays["ir"]), 3)
                self.assertEqual(evidence["ir"]["path"], str(path.resolve()))

    def test_runtime_excludes_authoring_but_keeps_scientific_dependencies(self):
        files = {key: {"sha256": "old"} for key in (
            "checkpoint:Hi", "metadata:metadata_vocab.json", "request", "input:ir",
            "code:models/harmonet.py", "code:harmony_mcp/worker.py",
            "code:scripts/harmospec/predict_smiles.py",
            "code:scripts/harmospec/build_full_ml_dataset.py",
            "code:harmony_mcp/translate_inverse_benchmark.py")}
        before = runtime_files(files)
        files["code:harmony_mcp/translate_inverse_benchmark.py"] = {"sha256": "new"}
        self.assertEqual(before, runtime_files(files))
        for key in before:
            changed = {**files, key: {"sha256": "new"}}
            self.assertNotEqual(before, runtime_files(changed), key)

    def test_compact_completed_status_preserves_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / ("a" * 32)
            directory.mkdir()
            (directory / "prediction").mkdir()
            (directory / "prediction/report.json").write_text('{"ok": true}')
            backend.save_state(directory, {"status": "completed", "command": ["python"],
                                            "deployment": {"large": True}})
            with patch.object(backend, "JOBS", Path(temporary)):
                status = backend.get_job_status("a" * 32, wait_seconds=20, compact=True)
                self.assertTrue(status["report"]["ok"])
                self.assertNotIn("deployment", status)
                self.assertIn("artifacts", status)
                with self.assertRaises(ValueError):
                    backend.get_job_status("a" * 32, wait_seconds=31)

    def test_long_poll_returns_when_job_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / ("b" * 32)
            directory.mkdir()
            backend.save_state(directory, {"status": "running"})
            def finish(_):
                backend.save_state(directory, {"status": "failed", "error": "test failure"})
            with patch.object(backend, "JOBS", Path(temporary)), \
                 patch.object(backend.time, "sleep", side_effect=finish) as sleep:
                status = backend.get_job_status("b" * 32, wait_seconds=20, compact=True)
                self.assertEqual(status["error"], "test failure")
                self.assertEqual(sleep.call_count, 1)


if __name__ == "__main__":
    unittest.main()
