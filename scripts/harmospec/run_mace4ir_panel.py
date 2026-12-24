"""Run the fixed 45-molecule panel, serially within each optional GPU shard."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--ordinals', type=int, nargs='+')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--timing-only', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error('require 0 <= shard-index < num-shards')
    benchmark = ROOT / 'md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark'
    # Reuse the already completed 005 full run; never overwrite trajectories.
    output = ROOT / 'md_runs/gas_ir_mace4ir_single_full'
    if args.output_dir is not None:
        output = args.output_dir.resolve()
    if args.timing_only and output == ROOT / 'md_runs/gas_ir_mace4ir_single_full':
        parser.error('--timing-only requires a separate --output-dir')
    if args.ordinals is not None and any(i < 0 or i >= 45 for i in args.ordinals):
        parser.error('ordinals must be between 0 and 44')
    with (benchmark / 'manifest.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    with (ROOT / 'scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv').open() as handle:
        fixed = list(csv.DictReader(handle))
    keys = ('sample_id', 'canonical_smiles', 'experimental_id')
    if len(rows) != 45 or [tuple(r[k] for k in keys) for r in rows] != [tuple(r[k] for k in keys) for r in fixed]:
        raise RuntimeError('Manifest does not match the fixed 45-molecule cohort')
    expected = dict(model_family='mace4ir', n_steps=100000,
                    equilibration_steps=10000, spectrum_resolution=2000,
                    time_step_fs=0.5, temperature_target_K=300.0,
                    production_ensemble='langevin', md_dtype='float64',
                    response_dtype='float32', optimization_dtype='float64',
                    optimization_fmax_target_eV_A=0.001, skip_initial=0,
                    langevin_friction_ase_inverse_time=0.01,
                    energy_force_sha256='49eafe17ffac3ffe1ee1656909692699d8d684088a178725e1e07dcd8f322695',
                    dipole_sha256='886b841c93d3b6d74e3a9fd20b82b39855a30ceda71939a8e63f62a754be371f')
    failed = []
    for ordinal, row in enumerate(rows):
        if args.ordinals is not None and ordinal not in args.ordinals:
            continue
        if ordinal % args.num_shards != args.shard_index:
            continue
        dest = output / row['sample_id']
        if dest.exists():
            diagnostic = dest / 'diagnostics.json'
            info = json.loads(diagnostic.read_text()) if diagnostic.exists() else {}
            matches = all(info.get(k) == v for k, v in expected.items())
            matches &= info.get('canonical_smiles') == row['canonical_smiles']
            matches &= bool(info.get('response_checks_passed'))
            matches &= bool(info.get('optimization_converged'))
            matches &= bool(info.get('dipole_finite'))
            if matches and (dest / 'official_mace_mlmd_ir.npz').is_file():
                print(f"SKIP completed {ordinal}: {row['sample_id']}", flush=True)
                continue
            print(f'BLOCKED existing incomplete/incompatible output: {dest}', flush=True)
            failed.append(row['sample_id'])
            continue
        command = [sys.executable, '-u', str(ROOT / 'scripts/harmospec/debug_mace_official_mlmd.py'),
                   '--model-family', 'mace4ir', '--benchmark-dir', str(benchmark),
                   '--output-dir', str(output), '--ordinal', str(ordinal),
                   '--device', args.device, '--opt-fmax', '0.001', '--opt-steps', '5000',
                   '--equilibration-steps', '10000', '--n-steps', '100000',
                   '--resolution', '2000', '--response-batch-size', '256']
        if args.timing_only:
            command.append('--timing-only')
        print(f"RUN {ordinal}: {row['sample_id']} {row['canonical_smiles']}", flush=True)
        if args.dry_run:
            print(' '.join(command))
            continue
        output.mkdir(parents=True, exist_ok=True)
        # Exclusive log creation also prevents two panel launchers racing a sample.
        try:
            with (output / f"{row['sample_id']}.run.log").open('x') as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        except FileExistsError:
            print(f"BLOCKED existing launcher log: {row['sample_id']}", flush=True)
            failed.append(row['sample_id'])
            continue
        if result.returncode:
            failed.append(row['sample_id'])
        print(f"{'DONE' if result.returncode == 0 else 'FAILED'} {row['sample_id']}", flush=True)
    print(json.dumps({'shard': args.shard_index, 'failed_or_blocked': failed}))
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
