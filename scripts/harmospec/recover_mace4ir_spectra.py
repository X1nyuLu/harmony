"""Recover IR spectra from completed trajectories, without rerunning MD."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
if Path(sys.prefix).resolve() != (ROOT / '.venv-mace').resolve():
    python = ROOT / '.venv-mace/bin/python'
    os.execve(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]], os.environ.copy())
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from ase import Atoms
from ase.io import read
from scipy.spatial.transform import Rotation
from schnetpack import units
from scripts.harmospec.recompute_mace_mdp_ir import (
    load_model, predict_observables, compute_ir, interpolate_spectrum,
    normalized_cosine, sha256,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ordinals', nargs='+', type=int, default=[25,27,31,34,36,40,41,44])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    model_path = ROOT / 'checkpoints/external/mace4ir/model_1_dipole.model'
    digest = sha256(model_path)
    if digest != '886b841c93d3b6d74e3a9fd20b82b39855a30ceda71939a8e63f62a754be371f':
        raise RuntimeError('Unexpected dipole checkpoint hash')
    model, table, dtype = load_model(model_path, args.device, 'float64')
    torch.set_default_dtype(torch.float64)
    from mace.calculators import MACECalculator
    calc = MACECalculator(model_paths=str(model_path), model_type='DipoleMACE', device=args.device, default_dtype='float64')
    with (ROOT / 'md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark/manifest.csv').open() as f:
        manifest = list(csv.DictReader(f))
    failures = []
    for ordinal in args.ordinals:
        row = manifest[ordinal]
        dest = ROOT / 'md_runs/gas_ir_mace4ir_single_full' / row['sample_id']
        if (dest / 'diagnostics.json').exists():
            print('SKIP completed', row['sample_id'], flush=True)
            continue
        try:
            recover(dest, row, args, model, table, dtype, calc, digest)
        except Exception as exc:
            failures.append({'ordinal': ordinal, 'error': str(exc)})
            print('FAILED', ordinal, repr(exc), flush=True)
    print(json.dumps({'failures': failures}, indent=2))
    if failures:
        sys.exit(1)


def recover(dest, row, args, model, table, dtype, calc, digest):
    with np.load(dest / 'ase_langevin_trajectory.npz') as z:
        positions = z['positions_A'].astype(float)
        numbers = z['atomic_numbers']
        dt = float(z['time_step_fs'])
        temperatures = z['temperature_K']
    if len(positions) != 100001 or dt != .5 or not np.isfinite(positions).all():
        raise ValueError('Expected a finite 50 ps trajectory at 0.5 fs')
    # Check several times and a deterministic rigid rotation before full inference.
    rotation = Rotation.from_euler('zy', [37, -23], degrees=True).as_matrix()
    probes = positions[[0, len(positions)//2, len(positions)-1]]
    batch, _, _ = predict_observables(model, table, dtype, probes, numbers, args.device, 3, 3, False)
    errors = dict(batch_vs_calculator=0., translation_invariance=0., rotation_equivariance=0.)
    for i, pos in enumerate(probes):
        outputs = []
        for coordinates in [pos, pos + [1.25,-.75,.5], pos @ rotation.T]:
            atom = Atoms(numbers=numbers, positions=coordinates, pbc=False)
            outputs.append(np.asarray(calc.get_property('dipole', atom)).reshape(3))
        differences = [batch[i]-outputs[0], outputs[1]-outputs[0], outputs[2]-outputs[0]@rotation.T]
        for name, difference in zip(errors, differences):
            errors[name] = max(errors[name], float(np.max(np.abs(difference))))
    report = dict(response_dtype='float64', probe_frames=[0,50000,100000], errors_eA=errors, tolerance_eA=.0005)
    (dest / 'response_recovery_checks.json').write_text(json.dumps(report, indent=2))
    print(row['sample_id'], report, flush=True)
    if not all(np.isfinite(v) and v <= .0005 for v in errors.values()):
        raise RuntimeError('Float64 response checks failed; original trajectory preserved')
    if args.check_only:
        return
    dipole_path = dest / 'dipoles_recovered_float64.npz'
    if dipole_path.exists():
        with np.load(dipole_path) as saved:
            if str(saved['checkpoint_sha256']) != digest or saved['dipole_eA'].shape != (len(positions),3):
                raise ValueError('Recovered dipole cache mismatch')
            dipoles = saved['dipole_eA']
            seconds = float(saved['seconds'])
    else:
        dipoles, _, seconds = predict_observables(model, table, dtype, positions, numbers, args.device, args.batch_size, 2048, False)
        if not np.isfinite(dipoles).all():
            raise ValueError('Nonfinite recovered dipoles')
        np.savez_compressed(dipole_path, dipole_eA=dipoles, seconds=seconds, checkpoint_sha256=digest)
    frequency, intensity, spectrum_seconds = compute_ir(dipoles, dt*units.fs, 0, 2000)
    reference = ROOT / 'md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark/references' / (row['sample_id']+'.npz')
    with np.load(reference) as z:
        grid, target, dft, mask = [z[k] for k in ['frequency_cm1','experimental_ir','harmonic_dft_ir','mask']]
    prediction = interpolate_spectrum(frequency, intensity, grid)
    scaled = interpolate_spectrum(frequency*.965, intensity, grid)
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite spectrum')
    np.savez_compressed(dest / 'official_mace_mlmd_ir.npz', frequency_raw_cm1=frequency,
                       intensity_raw=intensity, frequency_cm1=grid, mace_mlmd_ir=prediction,
                       experimental_ir=target, harmonic_dft_ir=dft, valid_mask=mask, dipole_eA=dipoles)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11,4), dpi=200)
    for values, label, color in [(target,'Experiment','0.3'),(dft,'DFT','#1976D2'),(prediction,'MACE4IR raw','#C77C18'),(scaled,'MACE4IR ×0.965','#D62728')]:
        values = np.where(mask, np.clip(values,0,None),np.nan)
        ax.plot(grid, values/np.nanmax(values), label=f'{label} ({normalized_cosine(values,target,mask):.3f})', color=color)
    ax.set(xlim=(400,4000), xlabel='Wavenumber (cm⁻¹)', ylabel='Normalized intensity', title=row['sample_id']+' | '+row['canonical_smiles'])
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(dest / 'spectrum_comparison.png')
    plt.close(fig)
    # Recovery timing is not the original full workflow timing.
    result = dict(sample_id=row['sample_id'], ordinal=int(row['panel_index']),
                  canonical_smiles=row['canonical_smiles'], model_family='mace4ir',
                  n_steps=100000, time_step_fs=dt, production_duration_ps=50.,
                  spectrum_resolution=2000, response_dtype='float64',
                  response_checks_passed=True, response_check_errors=errors,
                  dipole_finite=True, dipole_sha256=digest,
                  temperature_median_K=float(np.median(temperatures)),
                  mace_mlmd_exp_cosine=normalized_cosine(prediction,target,mask),
                  mace_mlmd_scaled_exp_cosine=normalized_cosine(scaled,target,mask),
                  dft_exp_cosine=normalized_cosine(dft,target,mask),
                  recovered_from_saved_trajectory=True,
                  saved_coordinate_dtype='float32',
                  timing_seconds={'recovery_dipoles':seconds,'recovery_spectrum':spectrum_seconds},
                  timing_note='Original MD wall time unavailable here; do not treat recovery time as total inference latency')
    (dest / 'diagnostics.json').write_text(json.dumps(result,indent=2))
    print('RECOVERED',row['sample_id'],result['mace_mlmd_exp_cosine'],flush=True)


if __name__ == '__main__':
    main()
