import tempfile
import unittest
from pathlib import Path

from .chemistry import extract_spectral_peaks, validate_structures


class ChemistryTests(unittest.TestCase):
    def test_formula_validity_duplicates_and_fragments(self):
        result = validate_structures(['CCO', 'OCC', 'COC', 'CC', 'bad!', 'C.C', '[Na+]'], 'C2H6O')
        rows = result['candidates']
        self.assertTrue(rows[0]['eligible'])
        self.assertEqual(rows[1]['duplicate_of'], 0)
        self.assertEqual(len(result['eligible_unique_smiles']), 2)
        self.assertFalse(rows[3]['formula_matches'])
        self.assertFalse(rows[4]['valid'])
        self.assertFalse(rows[5]['eligible'])
        self.assertFalse(rows[6]['eligible'])

    def test_peaks_are_observed_and_truncation_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ir.txt'
            path.write_text('400 0\n500 2\n600 0\n700 1\n800 0\n')
            result = extract_spectral_peaks(str(path), max_peaks=1)
            self.assertEqual(result['peaks'][0]['wavenumber_cm1'], 500)
            self.assertEqual(result['detected_peaks'], 2)
            self.assertTrue(result['truncated'])
            path.write_text('400 0\n500 -1\n600 0\n')
            with self.assertRaises(ValueError):
                extract_spectral_peaks(str(path))

    def test_unknown_formula_is_not_confirmed(self):
        self.assertIsNone(validate_structures(['CCO'])['candidates'][0]['formula_matches'])
        with self.assertRaises(ValueError):
            validate_structures(['CCO'], 'not a formula')

    def test_explicit_charge_is_preserved_in_formula_check(self):
        charged = validate_structures(['C[NH3+]', 'CN'], 'CH6N+')
        self.assertTrue(charged['candidates'][0]['eligible'])
        self.assertEqual(charged['candidates'][0]['formal_charge'], 1)
        self.assertFalse(charged['candidates'][1]['eligible'])
        self.assertFalse(validate_structures(['C[NH3+]'])['candidates'][0]['eligible'])


if __name__ == '__main__':
    unittest.main()
