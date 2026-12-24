"""CPU-only regression tests for independent E/F deployment."""
import unittest
import numpy as np
import torch
import tempfile
import pickle
from pathlib import Path
from unittest.mock import patch
import lmdb
from types import SimpleNamespace
from ase import Atoms
from physical_validation.test_compare_force_relaxation import AnalyticCalculator
from scripts.conformers.batched_fire import EqV3BatchEvaluator, BatchedFIREOptimizer, FIREInput
from scripts.harmospec.build_full_ml_dataset import ForceOnlyLBFGS, checkpoint_paths, validate_args
from scripts.harmospec.build_full_ml_dataset import write_split


class Forces(torch.nn.Module):
    def forward(self, data, return_loss=False):
        assert not torch.is_grad_enabled()
        return {"forces": -data.pos}


class Energy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, data, return_loss=False):
        assert not torch.is_grad_enabled()
        self.calls += 1
        energy = torch.zeros(len(data.natoms), device=data.pos.device)
        energy.index_add_(0, data.batch, data.pos.square().sum(-1) / 2)
        return {"energy": energy}


class Tests(unittest.TestCase):
    def test_inference_force_defaults(self):
        from scripts.harmospec.predict_smiles import resolve_force_checkpoints, DEFAULT_CHECKPOINTS
        args = SimpleNamespace(energy_ckpt=None, force_ckpt=None, energy_forces_ckpt=None)
        self.assertTrue(resolve_force_checkpoints(args))
        self.assertEqual(args.force_ckpt, str(DEFAULT_CHECKPOINTS['forces']))
        args = SimpleNamespace(energy_ckpt=None, force_ckpt=None, energy_forces_ckpt='old-joint')
        self.assertFalse(resolve_force_checkpoints(args))
        self.assertEqual(args.energy_forces_ckpt, 'old-joint')
        args.force_ckpt = 'partial'
        with self.assertRaises(ValueError):
            resolve_force_checkpoints(args)

    def test_assembly_fallback_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / 'source.lmdb', root / 'target.lmdb'
            env = lmdb.open(str(source), subdir=False, map_size=1 << 20)
            with env.begin(write=True) as txn:
                txn.put(b'length', pickle.dumps(2))
                txn.put(b'0', pickle.dumps({'canonical_smiles': 'C'}))
                txn.put(b'1', pickle.dumps({'canonical_smiles': 'O'}))
            env.close()
            fallback = dict(directory=root / 'gradient', signature_text='gradient-signature',
                            keys={'O'}, reasons={'O': 'unconverged direct force'})
            calls = []
            def load(path, signature, canonical):
                calls.append((path.parent.name, signature, canonical))
                if canonical == 'C' or signature == 'gradient-signature':
                    return {'valid': True}
                return None
            module = 'scripts.harmospec.build_full_ml_dataset.'
            with patch(module+'canonical_smiles', side_effect=lambda r: r['canonical_smiles']), \
                 patch(module+'molecule_key', side_effect=lambda s: s), \
                 patch(module+'load_cached', side_effect=load), \
                 patch(module+'transformed_record', side_effect=lambda r, c, k: dict(r)):
                self.assertEqual(write_split(source, target, root/'direct', 'direct-signature',
                                             False, False, fallback), 0)
            env = lmdb.open(str(target), subdir=False, readonly=True, lock=False)
            with env.begin() as txn:
                direct = pickle.loads(txn.get(b'0'))
                gradient = pickle.loads(txn.get(b'1'))
            env.close()
            self.assertEqual(direct['eqv3_force_source'], 'direct')
            self.assertEqual(gradient['eqv3_force_source'], 'gradient_fallback')
            self.assertEqual(gradient['eqv3_force_fallback_reason'], fallback['reasons']['O'])
            self.assertIn(('gradient', 'gradient-signature', 'O'), calls)
            self.assertFalse(Path(str(target)+'.incomplete-lock').exists())

    def test_checkpoint_contract(self):
        args = SimpleNamespace(energy_ckpt="energy", force_ckpt="forces",
                               energy_forces_ckpt=None, Hi_ckpt="hi", Hij_ckpt="hij",
                               dd_ckpt="dd", dp_ckpt="dp")
        self.assertEqual(set(checkpoint_paths(args)), {"energy", "forces", "Hi", "Hij", "dedipole", "depolar"})
        args.energy_forces_ckpt = "joint"
        with self.assertRaisesRegex(ValueError, "Use either"):
            validate_args(args)

    def test_gradient_evaluator_unchanged(self):
        class Joint(torch.nn.Module):
            def forward(self, data, return_loss=False):
                assert torch.is_grad_enabled()
                return {"energy": torch.ones(len(data.natoms)), "forces": -data.pos}
        evaluator = EqV3BatchEvaluator(Joint(), "cpu")
        energy, forces = evaluator([torch.tensor([1])], [torch.ones(1, 3)])
        self.assertEqual(energy.item(), 1)
        self.assertTrue(torch.equal(forces[0], -torch.ones(1, 3)))

    def test_terminal_energy_only(self):
        energy = Energy()
        evaluator = EqV3BatchEvaluator(Forces(), "cpu", energy_model=energy)
        optimizer = BatchedFIREOptimizer(evaluator, "cpu", fmax=.01, max_steps=300)
        results = optimizer.run([FIREInput(np.array([1]), np.array([[.4, .3, -.1]]))])
        self.assertTrue(results[0].converged)
        self.assertEqual(energy.calls, 1)
        self.assertAlmostEqual(results[0].energy, float((results[0].positions**2).sum()/2))

    def test_lbfgs_never_requests_energy(self):
        atoms = Atoms("H", positions=[[.4, .3, -.1]])
        atoms.calc = AnalyticCalculator(force_only=True)
        opt = ForceOnlyLBFGS(atoms, logfile=None, use_line_search=False)
        self.assertTrue(opt.run(fmax=.01, steps=100))


if __name__ == "__main__":
    unittest.main()
