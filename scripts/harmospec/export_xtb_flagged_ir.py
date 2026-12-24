#!/usr/bin/env python3
"""Export positive-mode IR from converged, imaginary-flagged xTB attempts.

Independent output only: never promotes these molecules into strict caches.
No experimental spectrum is read or used for candidate selection.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.harmospec.build_xtb_spec2spec import key, read_xyz, parse_modes, render, json_write


def inspect_attempt(run, smiles, threshold):
    opt_log = (run / 'xtb.log').read_text()
    if 'GEOMETRY OPTIMIZATION CONVERGED' not in opt_log.upper():
        raise ValueError('optimization not converged')
    hlog = (run / 'hessian.log').read_text() if (run / 'hessian.log').exists() else opt_log
    for log in (opt_log, hlog):
        if 'normal termination of xtb' not in log.lower() or 'abnormal termination' in log.lower() or '[error]' in log.lower():
            raise ValueError('calculation did not terminate normally')
    atoms, xyz = read_xyz(run / 'xtbopt.xyz')
    expected = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if atoms != [a.GetSymbol() for a in expected.GetAtoms()]:
        raise ValueError('atom identities/order differ')
    inferred = Chem.MolFromXYZFile(str(run / 'xtbopt.xyz'))
    rdDetermineBonds.DetermineConnectivity(inferred, useVdw=True, covFactor=1.3)
    edges = lambda m: {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in m.GetBonds()}
    if edges(inferred) != edges(expected):
        raise ValueError('distance-based connectivity screen failed')
    freq, intensity = parse_modes(run / 'vibspectrum')
    if len(freq) != 3 * len(atoms) or np.any(intensity < 0):
        raise ValueError('invalid mode count/intensities')
    if freq.min() >= -threshold:
        raise ValueError('not an imaginary-flagged candidate; use strict rescue instead')
    energies = re.findall(r'TOTAL ENERGY\s+([-+0-9.Ee]+)\s+Eh', opt_log)
    if not energies:
        raise ValueError('missing final energy')
    energy = float(energies[-1])
    if not np.isfinite(energy):
        raise ValueError('nonfinite energy')
    return atoms, xyz, freq, intensity, energy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', type=Path, default=Path('datasets/harmospec-v3-xtb-spec2spec-cache'))
    p.add_argument('--report', required=True, type=Path)
    p.add_argument('--output-dir', type=Path, default=Path('datasets/harmospec-v3-xtb-imaginary-flagged-ir'))
    args = p.parse_args()
    if args.output_dir.exists():
        p.error('Output exists; choose a new directory to preserve previous exports')
    protocol = json.loads((args.cache_dir / 'protocol.json').read_text())
    rows = json.loads(args.report.read_text())
    args.output_dir.mkdir(parents=True)
    exported, skipped = [], []
    for row in rows:
        if row.get('status') != 'failed':
            continue
        smi = row['smiles']
        parent = args.cache_dir / 'molecules' / key(smi)
        if (parent / 'xtb.json').exists():
            continue
        if not row.get('error', '').startswith('Significant imaginary frequency'):
            skipped.append(dict(smiles=smi, reason=row.get('error')))
            continue
        candidates, errors = [], []
        # Prefer rescue attempts with separately converged optimization/Hessian.
        runs = sorted(parent.glob('attempt-*/hessian.log'))
        for path in runs:
            try:
                result = inspect_attempt(path.parent, smi, protocol['imaginary_threshold_cm1'])
                candidates.append((result[-1], path.parent, result))
            except Exception as exc:
                errors.append(dict(attempt=str(path.parent), error=str(exc)))
        if not candidates:
            skipped.append(dict(smiles=smi, reason='no eligible attempt', errors=errors))
            continue
        _, run, (atoms, xyz, freq, intensity, energy) = min(candidates, key=lambda item: item[0])
        spectrum = render(freq, intensity, protocol['frequency_scale'], protocol['lorentzian_fwhm_cm1'])
        out = args.output_dir / key(smi)
        out.mkdir()
        np.savetxt(out / 'ir.txt', np.column_stack([np.linspace(400, 4000, 1024), spectrum]),
                   header='wavenumber_cm-1 normalized_IR_intensity', fmt='%.8f')
        np.savez_compressed(out / 'xtb_flagged.npz', atoms=np.asarray(atoms), coordinates=xyz,
                            frequency=freq, intensity=intensity, harmonic_spectrum=spectrum)
        metadata = dict(smiles=smi, status='imaginary_flagged', stable_minimum_verified=False,
                        source_attempt=str(run.resolve()), energy_Eh=energy,
                        minimum_frequency_cm1=float(freq.min()), n_negative=int((freq < 0).sum()),
                        n_below_minus50=int((freq < -50).sum()),
                        selection='lowest final energy among eligible rescue attempts',
                        rendering='only positive frequency and intensity; negative frequencies not reflected',
                        protocol=protocol, rejected_attempts=errors)
        json_write(out / 'metadata.json', metadata)
        exported.append(dict(smiles=smi, directory=str(out), minimum_frequency_cm1=float(freq.min())))
    json_write(args.output_dir / 'manifest.json', dict(exported=exported, skipped=skipped,
               strict_cache_modified=False, training_dataset_assembled=False))
    print(json.dumps(dict(exported=len(exported), skipped=len(skipped), output_dir=str(args.output_dir)), indent=2))


if __name__ == '__main__':
    main()
