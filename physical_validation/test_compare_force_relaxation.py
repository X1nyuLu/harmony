"""Small analytic checks; no trained checkpoints or GPU required."""
import unittest
from types import SimpleNamespace

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from physical_validation.compare_force_relaxation import relax, finite_difference_checks


class AnalyticCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, force_only=False, asymmetric=False):
        super().__init__()
        self.force_only, self.asymmetric = force_only, asymmetric

    def calculate(self, atoms=None, properties=("forces",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if self.force_only and "energy" in properties:
            raise AssertionError("FIRE requested energy")
        pos = atoms.positions
        forces = -pos.copy()
        if self.asymmetric:
            forces[:, 0] += .4 * pos[:, 1]
        self.results = {"forces": forces}
        if not self.force_only:
            self.results["energy"] = float((pos**2).sum()/2)


class PairedAuditTests(unittest.TestCase):
    def test_force_only_fire(self):
        args = SimpleNamespace(device="cpu", dt=.1, maxstep=.2, fmax=.01, max_steps=300)
        atoms = Atoms("H", positions=[[.4, .3, -.1]])
        _, row, history = relax(atoms, AnalyticCalculator(force_only=True), args)
        self.assertTrue(row["converged"], row)
        self.assertLess(row["fmax_eV_A"], .01)
        self.assertTrue(history)

    def test_consistency(self):
        atoms = Atoms("H", positions=[[.4, .3, -.1]])
        conservative = finite_difference_checks(atoms, AnalyticCalculator(), .001)
        self.assertLess(conservative["jacobian_antisymmetry_rel"], 1e-10)
        self.assertLess(conservative["force_minus_negative_energy_gradient_rmse_eV_A"], 1e-10)
        direct = finite_difference_checks(atoms, AnalyticCalculator(asymmetric=True), .001)
        self.assertGreater(direct["jacobian_antisymmetry_rel"], .1)
        self.assertGreater(direct["force_minus_negative_energy_gradient_rmse_eV_A"], .05)


if __name__ == "__main__":
    unittest.main()
