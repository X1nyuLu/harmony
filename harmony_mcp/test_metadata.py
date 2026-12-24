import unittest
import json
import tempfile
from pathlib import Path

from .configuration import load_config, validate_metadata


class MetadataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        vocab = {"matrix_high": {"unknown": 0, "ccl4": 1}, "sample_phase": {"gas": 1}}
        (Path(folder.name) / "metadata_vocab.json").write_text(json.dumps(vocab))
        self.config = {**load_config(), "metadata_dir": folder.name}

    def test_unknown_and_case_normalization(self):
        config = self.config
        self.assertEqual(validate_metadata({}, config), {})
        self.assertEqual(validate_metadata({"matrix_high": "CCl4"}, config)["matrix_high"], "ccl4")

    def test_typos_and_mixed_conditions_are_rejected(self):
        config = self.config
        for values in ({"phase": "gas"}, {"sample_phase": "gass"},
                       {"ir": {}, "sample_phase": "gas"}, {"matrix_boundary_cm1": float("nan")}):
            with self.assertRaises(ValueError):
                validate_metadata(values, config)
        with self.assertRaises(ValueError):
            validate_metadata({"ir": [{}]}, config, allow_lists=False)


if __name__ == "__main__":
    unittest.main()
