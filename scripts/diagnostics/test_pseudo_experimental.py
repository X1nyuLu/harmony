import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.harmospec.build_pseudo_experimental import identity, partition, normalize, Writer, records
from scripts.harmospec.build_pseudo_experimental import openmolspec_records, restore_openmolspec_spectra
from scripts.harmospec.pseudo_conditions import inchi_identity, pattern_catalog, sample_conditions


class Tests(unittest.TestCase):
    def test_openmolspec_inverse_minmax(self):
        original = np.linspace(2, 7, 1024, dtype=np.float32)
        record = dict(ir=(original-2)/5, raman=(original-2)/5,
                      spectrum_normalization=dict(method='minmax', version=1,
                          bounds={m: dict(low=2, high=7, degenerate=False) for m in ('ir', 'raman')}))
        result = restore_openmolspec_spectra(record)
        np.testing.assert_allclose(result['ir'], original/7, atol=1e-7)
        np.testing.assert_allclose(result['raman'], original/7, atol=1e-7)
        record['spectrum_normalization']['bounds']['raman']['degenerate'] = True
        with self.assertRaises(ValueError):
            restore_openmolspec_spectra(record)

    def test_openmolspec_sample_id_keys(self):
        import lmdb
        import pickle
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'vib2mol').mkdir()
            env = lmdb.open(str(root / 'vib2mol/openspec_eval.lmdb'), subdir=False, map_size=1<<20)
            with env.begin(write=True) as txn:
                txn.put(b'ZINC-42', pickle.dumps(dict(kekule_smiles='CCO')))
            env.close()
            self.assertEqual(list(openmolspec_records(root, 'eval')), [('ZINC-42', dict(kekule_smiles='CCO'))])

    def test_inchi_stereoisomer_exclusion(self):
        self.assertEqual(inchi_identity('C[C@H](O)Cl'), inchi_identity('C[C@@H](O)Cl'))

    def test_pattern_sampling(self):
        rows = [dict(modality=m, sample_phase=p, preparation='neat', matrix_high='none',
                     matrix_low='none', matrix_boundary_cm1=float('nan'))
                for m in ('ir','raman') for p in ('liquid','liquid','solid')]
        catalog = pattern_catalog(lambda _: enumerate(rows), None, 2, 1)
        self.assertAlmostEqual(catalog['ir'][0]['probability'], 2/3)
        self.assertIsNone(catalog['ir'][0]['values']['matrix_boundary_cm1'])
        a = sample_conditions(catalog, 'ABC', 624)
        self.assertEqual(a, sample_conditions(catalog, 'ABC', 624))
        self.assertIn(a[0], [p['values'] for p in catalog['ir']])

    def test_identity_and_split(self):
        self.assertEqual(identity('C[C@H](O)Cl'), identity('C[C@@H](O)Cl'))
        self.assertEqual(partition(identity('CCO')), partition(identity('OCC')))

    def test_spectrum(self):
        self.assertEqual(normalize(np.ones(1024)*2).max(), 1)
        with self.assertRaises(ValueError): normalize(np.zeros(1024))
        with self.assertRaises(ValueError): normalize(np.ones(10))

    def test_vib2mol_contract(self):
        with tempfile.TemporaryDirectory() as d:
            w=Writer(Path(d),'testdata','train')
            w.add(dict(kekule_smiles='CCO', ir=np.ones(1024,dtype=np.float32)))
            w.close()
            rows=list(records(Path(d)/'testdata/testdata_train.lmdb'))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0][1]['kekule_smiles'],'CCO')


if __name__ == '__main__': unittest.main()
