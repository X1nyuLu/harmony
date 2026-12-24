"""CPU tests for peptide augmentation split and pixel contracts."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.peptide.build_pseudo import (
    connectivity, heldout_identities, normalize, select_rows, unchanged_json,
)


def row(smiles, split="train", sequence="A", status="success"):
    return dict(smiles=smiles, identity=connectivity(smiles), split=split,
                sequence=sequence, status=status)


class PseudoDatasetTests(unittest.TestCase):
    def test_holdouts_and_source_membership(self):
        records = [row("CC", "train"), row("CO", "val"),
                   row("CN", "test"), row("CCC", "train", status="failed")]
        excluded = heldout_identities([records[2]])
        selected = select_rows(records, excluded)
        self.assertEqual({r["identity"] for r in selected},
                         {records[0]["identity"], records[1]["identity"]})
        self.assertEqual(select_rows(records, {records[1]["identity"]}), [records[0]])

    def test_overlap_and_identity_validation(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            select_rows([row("CC"), row("CC", "val")], set())
        bad = row("CC")
        bad["identity"] = "WRONG"
        with self.assertRaisesRegex(ValueError, "identity"):
            select_rows([bad], set())

    def test_stratified_selection_reproducible(self):
        records = [row("CC"), row("CO", sequence="AA"),
                   row("CN", "val"), row("CCC", "val", sequence="AA")]
        self.assertEqual(select_rows(records, set(), 3),
                         select_rows(list(reversed(records)), set(), 3))
        self.assertEqual({r["split"] for r in select_rows(records, set(), 3)},
                         {"train", "val"})

    def test_masked_nonnegative_peak_normalization(self):
        values = np.ones(1024)
        values[3] = 2
        values[4] = -5
        mask = np.ones(1024, bool)
        mask[0] = False
        result = normalize(values, mask)
        self.assertEqual(result[0], 0)
        self.assertEqual(result[3], 1)
        self.assertEqual(result[4], 0)
        self.assertEqual(result[5], .5)
        with self.assertRaises(ValueError):
            normalize(values, np.zeros(1024, bool))
        with self.assertRaises(ValueError):
            normalize(np.full(1024, np.nan), mask)

    def test_frozen_build_rejects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signature.json"
            unchanged_json(path, dict(version="a"))
            unchanged_json(path, dict(version="a"))
            with self.assertRaises(FileExistsError):
                unchanged_json(path, dict(version="b"))


if __name__ == "__main__":
    unittest.main()
