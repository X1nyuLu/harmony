#!/usr/bin/env python3
"""CPU contract tests; no pretrained weights or Uni-Mol dependency required."""
import sys
import tempfile
import unittest
import pickle
import json
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import lmdb
import numpy as np
from torch_geometric.data import Data, Batch
from models.spec2spec import Spec2Spec, masked_sid
from regression_eval import load_model
from trainers.regression import RegressionEngine


class Spec2SpecTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(624)
        self.model = Spec2Spec(base_channels=32, context_dim=16).eval()
        self.samples = [Data(
            num_nodes=1, ir=torch.rand(1, 1024), exp_ir=torch.rand(1, 1024),
            exp_raman=torch.full((1, 1024), float('nan')),
            modality=torch.tensor([0]), mask=torch.ones(1, 1024, dtype=torch.bool),
            spec2spec_embedding=torch.randn(n, 16),
            spec2spec_num_atoms=torch.tensor([n]),
        ) for n in (2, 5)]

    def test_ragged_batch_invariance(self):
        with torch.no_grad():
            batched = self.model(Batch.from_data_list(self.samples), return_loss=False)['exp_ir']
            singles = torch.cat([self.model(Batch.from_data_list([s]), return_loss=False)['exp_ir'] for s in self.samples])
        torch.testing.assert_close(batched, singles, atol=2e-6, rtol=2e-5)

    def test_backward_and_validation(self):
        self.samples[1].modality[:] = 1
        self.samples[1].exp_ir[:] = float('nan')
        self.samples[1].exp_raman[:] = torch.rand(1, 1024)
        data = Batch.from_data_list(self.samples)
        output = self.model(data)
        output['loss'].backward()
        self.assertTrue(torch.isfinite(output['loss']))
        self.assertTrue(torch.isnan(output['hidden_states'][1]).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))
        metric = RegressionEngine._validation_cosine(output, data)
        if metric is not None:
            self.assertEqual(metric[1], 1)

    def test_sid_mask_and_native_formula(self):
        pred, target = torch.rand(2, 1024), torch.rand(2, 1024)
        mask = torch.ones_like(pred, dtype=torch.bool)
        p = pred / (torch.trapezoid(pred, dim=-1)[:, None] + 1e-7)
        q = target / (torch.trapezoid(target, dim=-1)[:, None] + 1e-7)
        torch.testing.assert_close(masked_sid(pred, target, mask), ((p-q)*(p.log()-q.log())).sum(-1).mean())
        mask[:, 100:200] = False
        before = masked_sid(pred, target, mask)
        pred[:, 100:200] = 999
        target[:, 100:200] = float('nan')
        torch.testing.assert_close(before, masked_sid(pred, target, mask))

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pth'
            torch.save({'model': self.model.state_dict()}, path)
            loaded = load_model(path, torch.device('cpu'))
            data = Batch.from_data_list(self.samples)
            with torch.no_grad():
                torch.testing.assert_close(loaded(data, return_loss=False)['exp_ir'], self.model(data, return_loss=False)['exp_ir'])

    def test_dataset_builder_and_loader(self):
        from scripts.harmospec.prepare_spec2spec import main
        from utils.dataloader import ExpSpecDataset
        with tempfile.TemporaryDirectory(prefix='harmospec-spec2spec-test-') as directory:
            root = Path(directory)
            source, output = root / 'source', root / 'harmospec-output'
            source.mkdir()
            record = dict(schema_version='harmospec-v3.0', canonical_smiles='CCO',
                          sample_phase='gas', experimental_id='synthetic:0',
                          modality='ir', harmonic_spectrum=np.linspace(0, 1, 1024, dtype=np.float32),
                          experimental_spectrum=np.linspace(1, 0, 1024, dtype=np.float32),
                          valid_mask=np.ones(1024, bool))
            for split in ('train', 'val', 'test'):
                env = lmdb.open(str(source / f'{split}.lmdb'), subdir=False, map_size=1 << 24)
                with env.begin(write=True) as txn:
                    txn.put(b'length', pickle.dumps(1))
                    txn.put(b'0', pickle.dumps(record))
                env.close()
            embedding = np.ones((9, 1536), dtype=np.float32)
            path = root / 'trusted_test_embedding.pkl'
            path.write_bytes(pickle.dumps({'CCO': embedding}))
            argv = ['prepare_spec2spec', '--source-ds', str(source), '--output-ds', str(output),
                    '--embedding-pkl', str(path), '--encoder-provenance', 'synthetic test fixture',
                    '--cache-dir', str(root / 'cache')]
            with patch.object(sys, 'argv', argv):
                main()
            self.assertEqual(json.loads((output / 'spec2spec_manifest.json').read_text())['records']['test'], 1)
            dataset = ExpSpecDataset(str(output / 'test.lmdb'))
            data = dataset[0]
            self.assertEqual(tuple(data.spec2spec_embedding.shape), (9, 1536))
            torch.testing.assert_close(data.ir[0], torch.from_numpy(record['harmonic_spectrum']))
            torch.testing.assert_close(data.exp_ir[0], torch.from_numpy(record['experimental_spectrum']))
            # Exercise the same panel identity checks, forward-only timing and
            # metric exporter used by the real 45-molecule benchmark.
            from scripts.harmospec.benchmark_spec2spec import main as benchmark
            model = Spec2Spec(base_channels=32)
            checkpoint = root / 'model.pth'
            torch.save({'model': model.state_dict()}, checkpoint)
            cohort = root / 'cohort.csv'
            cohort.write_text('panel_index,sample_id,record_index,experimental_id\n0,synthetic,0,synthetic:0\n')
            with patch.object(sys, 'argv', ['benchmark', '--ckpt', str(checkpoint),
                       '--ds', str(output), '--cohort-csv', str(cohort), '--device', 'cpu',
                       '--warmup', '1', '--repeats', '1', '--output-dir', str(root / 'benchmark')]):
                benchmark()
            summary = json.loads((root / 'benchmark/summary.json').read_text())
            self.assertEqual(summary['n'], 1)
            self.assertGreater(summary['mean_converter_seconds'], 0)


if __name__ == '__main__':
    unittest.main()
