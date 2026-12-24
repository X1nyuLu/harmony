#!/usr/bin/env python3
"""Audit the current DetaNet-MD adapter on a fixed geometry, without MD.

This checks internal E/F consistency, NOT equivalence to upstream code.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atoms', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--energy-forces-ckpt', default='checkpoints/external/detanet_md/qme14s/ef7.pth')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--dtype', choices=['float32', 'float64'], default='float64')
    parser.add_argument('--fd-steps', nargs='+', type=float, default=[0.001, 0.0003])
    parser.add_argument('--relax', action='store_true', help='Run BFGS after the single-point checks')
    parser.add_argument('--opt-steps', type=int, default=500)
    parser.add_argument('--opt-fmax', type=float, default=0.02)
    args = parser.parse_args()
    if any(h <= 0 for h in args.fd_steps):
        parser.error('finite difference steps must be positive')
    if args.opt_steps < 1 or args.opt_fmax <= 0:
        parser.error('optimization steps and fmax must be positive')

    import numpy as np
    import torch
    from ase.io import read
    from md.upstream_detanet import load_upstream_qme14s_energy_force

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    dtype = getattr(torch, args.dtype)
    torch.set_default_dtype(dtype)
    atoms = read(args.atoms)
    if atoms.pbc.any():
        raise ValueError('This diagnostic supports isolated molecules only')
    model = load_upstream_qme14s_energy_force(args.energy_forces_ckpt, args.device).to(dtype=dtype)
    z = torch.tensor(atoms.numbers, dtype=torch.long, device=args.device)
    positions = np.asarray(atoms.positions)
    batch = torch.zeros(len(atoms), dtype=torch.long, device=args.device)

    def evaluate(x):
        # Hold RNG fixed during finite differences if a model uses random frames.
        torch.manual_seed(624)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(624)
        pos = torch.tensor(x, dtype=dtype, device=args.device)
        energy, forces = model(z=z, pos=pos, batch=batch)
        e = float(energy.detach().sum().cpu())
        f = forces.detach().cpu().numpy()
        if not np.isfinite(e) or not np.isfinite(f).all():
            raise ValueError('Non-finite energy or force')
        return e, f

    energy, forces = evaluate(positions)
    repeat_energy, repeat_forces = evaluate(positions)
    rows = []
    for i, symbol in enumerate(atoms.get_chemical_symbols()):
        rows.append(dict(atom_index=i, element=symbol, fx=forces[i, 0],
                         fy=forces[i, 1], fz=forces[i, 2],
                         force_norm_eV_A=float(np.linalg.norm(forces[i]))))
    with (output / 'initial_forces.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fd_results = []
    for h in args.fd_steps:
        finite_difference = np.zeros_like(positions)
        for i in range(len(atoms)):
            for axis in range(3):
                plus, minus = positions.copy(), positions.copy()
                plus[i, axis] += h
                minus[i, axis] -= h
                ep, _ = evaluate(plus)
                em, _ = evaluate(minus)
                finite_difference[i, axis] = -(ep - em) / (2 * h)
        error = finite_difference - forces
        fd_results.append(dict(step_A=h, force_mae_eV_A=float(np.abs(error).mean()),
                               force_max_error_eV_A=float(np.abs(error).max())))
        print(json.dumps(fd_results[-1]), flush=True)
    summary = dict(atoms=str(Path(args.atoms).resolve()), checkpoint=args.energy_forces_ckpt,
                   dtype=args.dtype, device=args.device, n_atoms=len(atoms),
                   energy_eV=energy, fmax_eV_A=float(np.linalg.norm(forces, axis=1).max()),
                   net_force_eV_A=np.sum(forces, axis=0).tolist(),
                   repeat_energy_error_eV=abs(repeat_energy-energy),
                   repeat_force_max_error_eV_A=float(np.abs(repeat_forces-forces).max()),
                   finite_difference=fd_results,
                   scope='Internal adapter consistency only; not upstream parity or DFT accuracy')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))

    if args.relax:
        from ase.calculators.calculator import Calculator, all_changes
        from ase.data import covalent_radii
        from ase.io import write
        from ase.optimize import BFGS

        class EnergyForceCalculator(Calculator):
            implemented_properties = ['energy', 'forces']

            def calculate(self, atoms=None, properties=('energy', 'forces'),
                          system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                e, f = evaluate(self.atoms.positions)
                self.results = {'energy': e, 'forces': f}

        # Geometric proximity is a diagnostic proxy, not a chemical bond assignment.
        distances = atoms.get_all_distances()
        radii = covalent_radii[atoms.numbers]
        pairs = np.argwhere(np.triu((distances > 0.1) &
                                   (distances < 1.2 * (radii[:, None] + radii[None, :])), 1))
        atoms.calc = EnergyForceCalculator()
        optimizer = BFGS(atoms, logfile=str(output / 'opt.log'),
                         trajectory=str(output / 'opt.traj'), maxstep=0.05)
        trace = []

        def record_step():
            current = atoms.get_all_distances()
            ratios = [current[i, j] / distances[i, j] for i, j in pairs]
            trace.append(dict(step=optimizer.nsteps, energy_eV=atoms.get_potential_energy(),
                              fmax_eV_A=float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
                              max_initial_neighbor_stretch_ratio=max(ratios, default=1.0)))

        optimizer.attach(record_step, interval=1)
        converged = optimizer.run(fmax=args.opt_fmax, steps=args.opt_steps)
        write(output / 'optimized.xyz', atoms, format='extxyz')
        with (output / 'opt_trace.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trace[0]))
            writer.writeheader()
            writer.writerows(trace)
        result = dict(converged=bool(converged), steps=optimizer.nsteps,
                      initial=trace[0], final=trace[-1],
                      maximum_neighbor_stretch_ratio=max(r['max_initial_neighbor_stretch_ratio'] for r in trace),
                      neighbor_definition='initial distance < 1.2 * sum of covalent radii; heuristic only',
                      energy_change_eV=trace[-1]['energy_eV']-trace[0]['energy_eV'])
        (output / 'relaxation.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
        if not converged:
            raise RuntimeError('Optimization not converged; inspect relaxation.json before any MD')


if __name__ == '__main__':
    main()
