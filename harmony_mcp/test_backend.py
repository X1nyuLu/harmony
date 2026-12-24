import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import backend, worker


class BackendTests(unittest.TestCase):
    def test_prediction_uses_seam_and_matching_metadata_with_sg(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(backend, "JOBS", Path(directory)), \
                    patch.dict("os.environ", {}, clear=True), \
                    patch.object(backend, "validate_assets"), \
                    patch.object(backend, "validate_metadata", return_value={}), \
                    patch.object(backend.subprocess, "Popen"):
                result = backend.submit_prediction("CCO")
            state = json.loads((Path(directory) / result["job_id"] / "state.json").read_text())
            command = state["command"]
            self.assertEqual(command[command.index("--harmonet-ckpt") + 1], str(backend.DEFAULT_HARMONET_CKPT))
            self.assertEqual(backend.DEFAULT_HARMONET_CKPT.name, "harmonet.safetensors")
            self.assertEqual(command[command.index("--metadata-dataset-dir") + 1], str(backend.DEFAULT_METADATA_DIR))
            self.assertEqual(command[command.index("--sg-window") + 1], "14")
            self.assertEqual(command[command.index("--sg-order") + 1], "3")

    def test_descending_grid_and_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.txt", Path(directory) / "b.csv"
            np.savetxt(a, [[400, 1], [500, 2], [600, 3], [700, 4]])
            np.savetxt(b, [[700, 8], [600, 6], [500, 4]], delimiter=",",
                       header="wavenumber_cm1,predicted_ir_condition_1", comments="")
            result = backend.compare_spectra(str(a), str(b))
            self.assertAlmostEqual(result["cosine"], 1)
            self.assertEqual(result["reference_coverage"], .75)

    def test_reject_invalid_input(self):
        with self.assertRaises(ValueError):
            backend.job_directory("../other")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.txt"
            np.savetxt(path, [[400, 1], [400, 2], [500, 3]])
            with self.assertRaises(ValueError):
                backend.inspect_spectrum(str(path))

    def test_worker_failure_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            job_id = "a" * 32
            path = Path(directory) / job_id
            path.mkdir()
            backend.save_state(path, {"command": ["/missing/harmony/python"]})
            with patch.object(backend, "JOBS", Path(directory)), patch("sys.argv", ["worker", job_id]):
                worker.main()
            self.assertEqual(json.loads((path / "state.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
