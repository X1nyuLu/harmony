import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import backend, proposal


class ProposalTests(unittest.TestCase):
    def setUp(self):
        # Test request freezing with temporary local placeholders and no decoder.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repo = Path(directory.name)
        (repo / "scripts").mkdir()
        (repo / "scripts/infer_lm.py").touch()
        for name in ("epoch590_acc76.pth", "epoch999.pth"):
            (repo / name).touch()
        env = patch.dict("os.environ", {
            "HARMONY_VIB2MOL_REPO": str(repo),
            "HARMONY_VIB2MOL_PYTHON": sys.executable,
            "HARMONY_VIB2MOL_CKPT": str(repo / "epoch590_acc76.pth"),
            "HARMONY_VIB2MOL_FINAL_CKPT": str(repo / "epoch999.pth"),
        }, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_request_has_no_target_and_freezes_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectrum = root / "input.txt"
            np.savetxt(spectrum, [[400, 1], [1000, 2], [4000, 1]])
            with patch.object(backend, "JOBS", root), patch.object(proposal.subprocess, "Popen"):
                result = proposal.propose_structures({"ir": {"path": str(spectrum)}}, formula="C2H6O", device="cpu")
            request = json.loads((root / result["job_id"] / "request.json").read_text())
            self.assertEqual(set(request["observed"]), {"ir"})
            self.assertEqual(request["max_length"], 128)
            self.assertEqual(request["generator"], "best")
            self.assertTrue(request["checkpoint"].endswith("epoch590_acc76.pth"))
            self.assertNotIn("smiles", request)
            self.assertNotIn("target", request)
            self.assertNotEqual(request["observed"]["ir"]["path"], str(spectrum))

    def test_final_generator_is_a_separate_frozen_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectrum = root / "input.txt"
            np.savetxt(spectrum, [[400, 1], [1000, 2], [4000, 1]])
            with patch.object(backend, "JOBS", root), patch.object(proposal.subprocess, "Popen"):
                results = [proposal.propose_structures(
                    {"ir": {"path": str(spectrum)}}, formula="C2H6O",
                    device="cpu", generator=name) for name in ("best", "final")]
            requests = [json.loads((root / row["job_id"] / "request.json").read_text())
                        for row in results]
            self.assertEqual([row["generator"] for row in results], ["best", "final"])
            self.assertTrue(requests[1]["checkpoint"].endswith("epoch999.pth"))
            self.assertNotEqual(requests[0]["checkpoint"], requests[1]["checkpoint"])
            for key in ("formula", "beam_size", "temperature", "seed", "max_length"):
                self.assertEqual(requests[0][key], requests[1][key])
        with self.assertRaisesRegex(ValueError, "generator must"):
            proposal.propose_structures({}, generator="/tmp/arbitrary.pth")

    def test_no_silent_extrapolation_or_unbounded_beam(self):
        with tempfile.TemporaryDirectory() as tmp:
            spectrum = Path(tmp) / "short.txt"
            np.savetxt(spectrum, [[500, 1], [1000, 2], [2000, 1]])
            with self.assertRaisesRegex(ValueError, "coverage"):
                proposal.propose_structures({"ir": {"path": str(spectrum)}})
        with self.assertRaises(ValueError):
            proposal.propose_structures({}, beam_size=1000)


if __name__ == "__main__":
    unittest.main()
