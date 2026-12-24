"""CPU-only checks of cohort freezing and public/private answer separation."""
import contextlib
import io
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest

import lmdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .build_inverse_benchmark import task_identifier as sdbs_task_identifier
from .build_nist_inverse_benchmark import audit_cohort, build, task_identifier


def write_lmdb(path, rows):
    environment = lmdb.open(str(path), subdir=False, map_size=1 << 20)
    try:
        with environment.begin(write=True) as transaction:
            transaction.put(b"length", pickle.dumps(len(rows)))
            for index, row in enumerate(rows):
                transaction.put(str(index).encode(), pickle.dumps(row))
    finally:
        environment.close()


def reference(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    return {"smiles": smiles, "formula": rdMolDescriptors.CalcMolFormula(molecule),
            "ir": np.linspace(0, 1, 1024)}


class NistInverseBenchmarkTests(unittest.TestCase):
    def fixtures(self, root):
        source, joint = root / "nist_test.lmdb", root / "joint_test.lmdb"
        rows = [reference("CCO"), reference("CCO"), reference("CCO.O")]
        write_lmdb(source, rows)
        write_lmdb(joint, [
            {"source": "nist", "source_record_id": f"legacy-nist:test:{i}",
             "canonical_smiles": "CCO"} for i in range(2)
        ])
        return source, joint, rows

    def test_ids_are_stable_and_dataset_specific(self):
        self.assertEqual(task_identifier(624, 3), task_identifier(624, 3))
        self.assertNotEqual(task_identifier(624, 3), sdbs_task_identifier(624, 3))
        self.assertEqual(len({task_identifier(624, i) for i in range(1215)}), 1215)

    def test_cohort_retains_duplicate_records_and_mixtures(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, joint, _ = self.fixtures(Path(temporary))
            _, answers, excluded = audit_cohort(source, joint)
            self.assertEqual([row["source_index"] for row in answers], [0, 1, 2])
            self.assertEqual(answers[0]["inchikey"], answers[1]["inchikey"])
            self.assertEqual(excluded, [])
            self.assertEqual(answers[2]["smiles"], "CCO.O")
            self.assertEqual(answers[2]["component_count"], 2)
            self.assertFalse(answers[2]["legacy_clean_cohort"])
            self.assertEqual(answers[0]["metadata"], {"ir": {}})

    def test_legacy_clean_cohort_is_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, joint, _ = self.fixtures(Path(temporary))
            _, answers, excluded = audit_cohort(source, joint, "legacy-clean")
            self.assertEqual(len(answers), 2)
            self.assertEqual(excluded[0]["reasons"], ["multiple_components"])

    def test_no_silent_exclusion_for_invalid_included_spectrum(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, joint, rows = self.fixtures(Path(temporary))
            rows[0]["ir"][20] = np.nan
            write_lmdb(source, rows)
            with self.assertRaisesRegex(ValueError, "Invalid IR"):
                audit_cohort(source, joint)

    def test_identity_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, joint, _ = self.fixtures(Path(temporary))
            write_lmdb(joint, [{"source": "nist", "source_record_id": "legacy-nist:test:0",
                               "canonical_smiles": "COC"}])
            with self.assertRaisesRegex(ValueError, "identity differs"):
                audit_cohort(source, joint)

    def test_build_preserves_inputs_and_keeps_references_private(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, joint, rows = self.fixtures(root)
            args = SimpleNamespace(source=source, joint_test=joint, output=root / "benchmark", seed=624)
            with contextlib.redirect_stdout(io.StringIO()):
                build(args)
            selection = json.loads((args.output / "selection.json").read_text())
            self.assertEqual(len(selection["tasks"]), 3)
            self.assertEqual(selection["unique_molecules"], 2)
            self.assertEqual(selection["identity_policy"], "reference-aware-ez-v1")
            private = args.output / "evaluator_only"
            self.assertEqual(private.stat().st_mode & 0o777, 0o700)
            answers = json.loads((private / "answers.json").read_text())
            for answer in answers:
                folder = args.output / "agent" / answer["tasks"][0]
                self.assertEqual({path.name for path in folder.iterdir()}, {"question.md", "ir.txt"})
                prompt = (folder / "question.md").read_text()
                self.assertNotIn(answer["smiles"], prompt)
                self.assertNotIn(answer["inchikey"], prompt)
                self.assertNotIn("HARMONY", prompt)
                self.assertNotIn("gas", prompt)
                self.assertIn("conditions are not provided", prompt)
                self.assertIn("dot-separated SMILES", prompt)
                np.testing.assert_allclose(np.loadtxt(folder / "ir.txt")[:, 1],
                                           rows[answer["source_index"]]["ir"], atol=1e-10)
            with self.assertRaises(FileExistsError):
                build(args)


if __name__ == "__main__":
    unittest.main()
