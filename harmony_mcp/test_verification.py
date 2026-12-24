import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import backend, verification


class VerificationTests(unittest.TestCase):
    def test_serial_prediction_report_and_modality_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            observed = root / "target.txt"
            np.savetxt(observed, [[400, 1], [1000, 2], [4000, 3]])
            (root / "metadata_vocab.json").write_text("{}")
            config = dict(verification.load_config(), metadata_dir=str(root))
            with patch.object(backend, "JOBS", root), patch.object(verification.subprocess, "Popen"), \
                    patch.object(verification, "load_config", return_value=config), \
                    patch.object(verification, "validate_assets"):
                submitted = verification.submit_candidate_verification(
                    {"raman": {"path": str(observed)}}, ["CCO", "bad_smiles"], device="cpu")
            directory = root / submitted["job_id"]

            def fake_prediction(command, **kwargs):
                name = command[command.index("--molecule-id") + 1]
                if name.endswith("001"):
                    return type("Result", (), {"returncode": 1})()
                output = directory / name
                output.mkdir()
                np.savetxt(output / "spectra.csv", [[400, 0, 0, 3, 1], [1000, 0, 0, 1, 2], [4000, 0, 0, 1, 3]],
                           delimiter=",", header="wavenumber_cm1,theory_ir,theory_raman,predicted_ir_condition_1,predicted_raman_condition_1", comments="")
                return type("Result", (), {"returncode": 0})()

            with patch.object(verification.subprocess, "run", side_effect=fake_prediction):
                verification.run(directory)
            report = json.loads((directory / "verification/report.json").read_text())
            self.assertEqual(report["modalities"], ["raman"])
            self.assertAlmostEqual(report["ranking"][0]["score"], 1)
            self.assertEqual(report["candidate_coverage"], .5)
            self.assertEqual(len(report["prediction_failures"]), 1)
            self.assertFalse(report["complete"])


if __name__ == "__main__":
    unittest.main()
