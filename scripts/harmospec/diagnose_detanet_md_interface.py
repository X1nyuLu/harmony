#!/usr/bin/env python3
"""Single-point audit of the production SchNetPack interface; no MD run."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--atoms', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--energy-forces-ckpt', default='checkpoints/external/detanet_md/qme14s/ef7.pth')
    p.add_argument('--dipole-ckpt', default='checkpoints/external/detanet_md/qme14s/dipole7.pth')
    args = p.parse_args()
    import numpy as np
    import torch
    from ase.io import read
    from md import MolecularDynamics, default_md_params
    from schnetpack.md import Simulator
    import schnetpack.units as units

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'interface.json').exists():
        raise FileExistsError('Use a new output directory')
    torch.manual_seed(624)
    atoms = read(args.atoms)
    if atoms.pbc.any():
        raise ValueError('Only isolated molecules are supported')
    md = MolecularDynamics(atoms, [args.energy_forces_ckpt, args.dipole_ckpt],
                           default_md_params(n_steps=0, separate_energy_force=False),
                           str(output), md_device=args.device,
                           checkpoint_family='detanet-md-qme14s')
    # Same precision/device move as MolecularDynamics.run, without file logging or integration.
    simulator = Simulator(md.md_system, md.md_integrator, md.md_calculator,
                          simulator_hooks=md.simulation_hooks)
    simulator.to(torch.float32).to(args.device)
    system, calc = md.md_system, md.md_calculator
    inputs = calc._generate_input(system)
    xyz = torch.tensor(atoms.positions, dtype=torch.float32, device=args.device)
    z = torch.tensor(atoms.numbers, dtype=torch.long, device=args.device)
    batch = torch.zeros(len(atoms), dtype=torch.long, device=args.device)
    e, f = calc.models[0](z=z, pos=xyz, batch=batch)
    calc.calculate(system)

    def array(x):
        return x.detach().cpu().numpy()

    # Convert system internals independently using the installed SPK unit constants.
    force_back = array(system.forces).reshape(-1, 3) * units.energy / units.length
    energy_back = float(array(system.energy).sum()) * units.energy
    pos_back = array(system.positions).reshape(-1, 3) * units.length
    masses_back = array(system.masses).reshape(-1) * units.mass
    input_delta = array(inputs['_positions']).reshape(-1, 3)-atoms.positions
    shift = input_delta.mean(axis=0)
    report = dict(
        scope='Current adapter versus SchNetPack transfer; NOT independent upstream implementation parity',
        device=args.device, dtype='float32', atoms=args.atoms,
        atomic_numbers_match=bool(np.array_equal(array(inputs['_atomic_numbers']).reshape(-1), atoms.numbers)),
        model_input_position_max_error_A=float(np.abs(input_delta).max()),
        model_input_translation_A=shift.tolist(),
        model_input_geometry_error_after_translation_A=float(np.abs(input_delta-shift).max()),
        system_position_roundtrip_error_A=float(np.abs(pos_back-atoms.positions).max()),
        mass_max_error_amu=float(np.abs(masses_back-atoms.get_masses()).max()),
        direct_energy_eV=float(array(e).sum()),
        direct_fmax_eV_A=float(np.linalg.norm(array(f), axis=-1).max()),
        raw_calculator_force_max_error_eV_A=float(np.abs(array(calc.results['forces'])-array(f)).max()),
        system_force_roundtrip_max_error_eV_A=float(np.abs(force_back-array(f)).max()),
        system_energy_roundtrip_error_eV=abs(energy_back-float(array(e).sum())),
        position_conversion=float(calc.position_conversion),
        force_conversion=float(calc.force_conversion), energy_conversion=float(calc.energy_conversion))
    (output / 'interface.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
