#!/usr/bin/env python3
"""Small CPU tests for the xTB dataset contract (no real encoder required)."""
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lmdb
import numpy as np
from scripts.harmospec.build_xtb_spec2spec import assemble, key, parse_modes, render, records
from scripts.harmospec.unimol_atomic_export import EXPORT_VERSION, molecule_with_xtb_coordinates


class BuildTests(unittest.TestCase):
    def test_flagged_and_explicit_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, cache, flagged = root / 'source', root / 'cache', root / 'flagged'
            source.mkdir(); cache.mkdir()
            (cache / 'protocol.json').write_text('{}')
            (cache / 'encoder-v2.json').write_text('{}')
            d = flagged / key('O')
            d.mkdir(parents=True)
            (d / 'metadata.json').write_text(json.dumps(dict(smiles='O', status='imaginary_flagged', protocol={})))
            (d / 'embedding.json').write_text(json.dumps(dict(export_version=EXPORT_VERSION)))
            np.save(d / 'embedding.npy', np.ones((1, 1536), np.float32))
            np.savez(d / 'xtb_flagged.npz', harmonic_spectrum=np.ones(1024, np.float32))
            for split in ('train', 'val', 'test'):
                env = lmdb.open(str(source / f'{split}.lmdb'), subdir=False, map_size=1 << 22)
                with env.begin(write=True) as txn:
                    txn.put(b'length', pickle.dumps(2))
                    for i, smi in enumerate(('C', 'O')):
                        txn.put(str(i).encode(), pickle.dumps(dict(canonical_smiles=smi, modality='ir',
                            experimental_spectrum=np.arange(1024), harmonic_spectrum=np.zeros(1024))))
                env.close()
            args = SimpleNamespace(output_ds=str(root / 'output'), source_ds=str(source), cache_dir=cache,
                                   flagged_ir_dir=flagged, exclusions={'C': 'test failure'})
            assemble(source, ['O'], args)
            output = list(records(Path(args.output_ds) / 'test.lmdb'))
            self.assertEqual(len(output), 1)
            self.assertEqual(output[0][0], 0)
            self.assertEqual(output[0][1]['source_record_index'], 1)
            self.assertEqual(output[0][1]['spec2spec_xtb_quality'], 'imaginary_flagged')
            np.testing.assert_array_equal(output[0][1]['experimental_spectrum'], np.arange(1024))
            excluded = json.loads((Path(args.output_ds) / 'excluded_records.json').read_text())
            self.assertEqual(len(excluded), 3)
            self.assertFalse((cache / 'molecules' / key('O') / 'xtb.json').exists())

    def test_parser_and_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'vibspectrum'
            p.write_text('$vibrational spectrum\n# header\n1 -0.00 0.0 -\n2 a 1500.0 12.0 YES\n$end\n')
            freq, intensity = parse_modes(p)
            self.assertEqual(freq.tolist(), [-0., 1500.])
            spectrum = render(freq, intensity)
            self.assertEqual(spectrum.shape, (1024,))
            self.assertAlmostEqual(float(spectrum.max()), 1.)
            self.assertLess(abs(np.linspace(400, 4000, 1024)[spectrum.argmax()] - 1500), 4)

    def test_assembly_preserves_targets_and_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, cache = root / 'source', root / 'cache'
            source.mkdir(); cache.mkdir()
            original = []
            for modality in ('ir', 'raman'):
                original.append(dict(canonical_smiles='O', modality=modality,
                                     harmonic_spectrum=np.zeros(1024, np.float32),
                                     experimental_spectrum=np.arange(1024, dtype=np.float32),
                                     experimental_id=modality, valid_mask=np.ones(1024, bool)))
            for split in ('train', 'val', 'test'):
                env = lmdb.open(str(source / f'{split}.lmdb'), subdir=False, map_size=1 << 22)
                with env.begin(write=True) as txn:
                    txn.put(b'length', pickle.dumps(2))
                    for i, record in enumerate(original):
                        txn.put(str(i).encode(), pickle.dumps(record))
                env.close()
            (cache / 'protocol.json').write_text('{}')
            (cache / 'encoder-v2.json').write_text('{}')
            args = SimpleNamespace(output_ds=str(root / 'output'), source_ds=str(source), cache_dir=cache)
            with self.assertRaisesRegex(RuntimeError, 'incomplete'):
                assemble(source, ['O'], args)
            molecule = cache / 'molecules' / key('O')
            molecule.mkdir(parents=True)
            np.savez(molecule / 'xtb.npz', harmonic_spectrum=np.ones(1024, np.float32))
            np.save(molecule / 'embedding.npy', np.ones((3, 1536), np.float32))
            for name in ('xtb.json', 'embedding.json'):
                (molecule / name).write_text(json.dumps({'export_version': EXPORT_VERSION}))
            assemble(source, ['O'], args)
            output = list(records(Path(args.output_ds) / 'test.lmdb'))
            self.assertEqual([i for i, _ in output], [0, 1])
            for i, record in output:
                np.testing.assert_array_equal(record['experimental_spectrum'], original[i]['experimental_spectrum'])
                self.assertEqual(record['experimental_id'], original[i]['experimental_id'])
            np.testing.assert_array_equal(output[0][1]['harmonic_spectrum'], np.ones(1024))
            np.testing.assert_array_equal(output[1][1]['harmonic_spectrum'], np.zeros(1024))
            self.assertFalse(output[1][1]['spec2spec_active'])
            self.assertEqual(output[0][1]['spec2spec_embedding'].shape, (3, 1536))
            with self.assertRaises(ValueError):
                assemble(source, ['O'], args)


if __name__ == '__main__':
    unittest.main()
