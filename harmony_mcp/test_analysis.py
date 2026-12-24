from pathlib import Path
import tempfile
import unittest

import numpy as np

from .analysis import rank_candidate_spectra


class AnalysisTests(unittest.TestCase):
    def test_modality_control_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, values in {"target": [1, 2, 4, 1], "good": [2, 4, 8, 2],
                                 "bad": [4, 1, 1, 2], "zero": [0, 0, 0, 0]}.items():
                path = Path(tmp) / f"{name}.txt"
                np.savetxt(path, np.column_stack(([400, 1000, 2000, 4000], values)))
                paths[name] = {"path": str(path)}
            rows = [ {"id": "A", "spectra": {"ir": paths["good"], "raman": paths["bad"]}},
                     {"id": "B", "spectra": {"ir": paths["bad"], "raman": paths["good"]}} ]
            ir = rank_candidate_spectra({"ir": paths["target"]}, rows)
            raman = rank_candidate_spectra({"raman": paths["target"]}, rows)
            self.assertEqual(ir["ranking"][0]["id"], "A")
            self.assertEqual(raman["ranking"][0]["id"], "B")
            self.assertAlmostEqual(ir["ranking"][0]["score"], 1)
            self.assertEqual(set(ir["ranking"][0]["channels"]), {"ir"})
            rows.append({"id": "C", "spectra": {"ir": paths["zero"]}})
            result = rank_candidate_spectra({"ir": paths["target"]}, rows)
            self.assertFalse(result["complete"])
            self.assertEqual(result["failures"][0]["id"], "C")
            self.assertEqual(result["candidate_coverage"], 2/3)


if __name__ == "__main__":
    unittest.main()
