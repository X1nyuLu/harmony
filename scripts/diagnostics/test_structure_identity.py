"""Regression tests for shared agent / fixed-pipeline identity evaluation."""

import unittest

from rdkit import RDLogger

from scripts.evaluation.structure_identity import identity_scores


class StructureIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        RDLogger.DisableLog("rdApp.warning")

    def test_unlabelled_accepts_both_ez(self):
        for prediction in ("C/C=C/C", "C/C=C\\C"):
            self.assertEqual(identity_scores(prediction, "CC=CC"), (False, True, True))

    def test_labelled_requires_correct_ez(self):
        self.assertEqual(identity_scores("C/C=C\\C", "C/C=C/C"), (False, False, True))
        self.assertEqual(identity_scores("CC=CC", "C/C=C/C"), (False, False, True))
        self.assertEqual(identity_scores("C/C=C/C", "C/C=C/C"), (True, True, True))

    def test_atom_order_does_not_matter(self):
        self.assertTrue(identity_scores("Cl/C=C/F", "FC=CCl")[1])

    def test_partial_ez_labels_remain_enforced(self):
        reference = "C/C=C/CC=CCCl"
        self.assertTrue(identity_scores("C/C=C/C/C=C/CCl", reference)[1])
        self.assertFalse(identity_scores("C/C=C\\C/C=C/CCl", reference)[1])

    def test_partial_ez_wildcard_applies_only_to_reference(self):
        reference = "C/C=C/CC=CCCl"
        # Only the second double bond may vary. Leaving the first unknown
        # in the prediction cannot satisfy its specified E configuration.
        self.assertEqual(identity_scores("C/C=C/C/C=C\\CCl", reference),
                         (False, True, True))
        self.assertEqual(identity_scores("CC=CC/C=C/CCl", reference),
                         (False, False, True))
        self.assertEqual(identity_scores(reference, "C/C=C/C/C=C/CCl"),
                         (False, False, True))

    def test_tetrahedral_stereo_is_not_removed(self):
        reference = "C[C@H](O)CC=CC"
        self.assertTrue(identity_scores("C[C@H](O)C/C=C/C", reference)[1])
        self.assertFalse(identity_scores("C[C@@H](O)C/C=C/C", reference)[1])
        self.assertFalse(identity_scores("C[C@H](O)CC", "CC(O)CC")[1])

    def test_charge_and_isotopes_remain_enforced(self):
        self.assertFalse(identity_scores("C[NH3+]", "CN")[1])
        self.assertFalse(identity_scores("[13CH3]C=CC", "CC=CC")[1])

    def test_symmetric_tetrahedral_mismatch_needs_no_ez_graph_mapping(self):
        reference = "O=C(OCC(OC(=O)C(Cl)(Cl)Cl)C(OC(=O)C(Cl)(Cl)Cl)C(OC(=O)C(Cl)(Cl)Cl)C(COC(=O)C(Cl)(Cl)Cl)OC(=O)C(Cl)(Cl)Cl)C(Cl)(Cl)Cl"
        prediction = "C(OC(=O)C(Cl)(Cl)Cl)[C@H](OC(=O)C(Cl)(Cl)Cl)[C@@H](OC(=O)C(Cl)(Cl)Cl)[C@@H](OC(=O)C(Cl)(Cl)Cl)[C@H](OC(=O)C(Cl)(Cl)Cl)COC(=O)C(Cl)(Cl)Cl"
        self.assertEqual(identity_scores(prediction, reference), (False, False, True))

    def test_standard_inchi_tautomers_remain_equal(self):
        self.assertEqual(identity_scores("NC(=O)C(F)(F)F", "N=C(O)C(F)(F)F"),
                         (True, True, True))

    def test_invalid_and_wrong_structure(self):
        self.assertEqual(identity_scores(None, "CC=CC"), (False, False, False))
        self.assertEqual(identity_scores("C=C(C)C", "CC=CC"), (False, False, False))
        with self.assertRaises(ValueError):
            identity_scores("CC", "not-a-smiles")


if __name__ == "__main__":
    unittest.main()
