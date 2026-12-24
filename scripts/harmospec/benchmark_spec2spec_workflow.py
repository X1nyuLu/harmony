#!/usr/bin/env python3
"""Serial warm SMILES -> xTB -> Uni-Mol -> Spec2Spec latency.

Uni-Mol runs in a persistent feature-environment subprocess. Total includes IPC
and xTB scratch I/O; excludes model startup and final report writes. No reuse of
xTB results or embeddings across measured repetitions; no automatic QC rescue.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def feature_worker(device, threads):
    # Reserve stdout for JSON protocol, including during imports/inference.
    protocol = sys.stdout
    sys.stdout = sys.stderr
    import numpy as np
    import pandas as pd
    import torch
    from rdkit import Chem
    from unimol_tools import UniMolRepr
    from scripts.harmospec.unimol_atomic_export import install_atomic_export_fix, molecule_with_xtb_coordinates
    from scripts.harmospec.prepare_spec2spec import validate
    torch.set_num_threads(threads)
    if device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in feature environment')
    encoder = UniMolRepr(model_name='unimolv2', model_size='1.1B', remove_hs=True,
                        batch_size=1, use_cuda=device != 'cpu', use_gpu=device.split(':')[-1], use_ddp=False)
    install_atomic_export_fix(encoder)
    print(json.dumps({'ready': True, 'torch': torch.__version__, 'weights': str(encoder.model.pretrain_path)}), file=protocol, flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            mol = molecule_with_xtb_coordinates(req['smiles'], req['atoms'], np.asarray(req['coordinates']))
            heavy = Chem.RemoveAllHs(mol)
            if heavy.GetNumAtoms() > encoder.params['max_atoms']:
                raise ValueError('Refusing atom cropping')
            start = time.perf_counter()
            result = encoder.get_repr(pd.DataFrame({'ROMol': [mol]}), return_atomic_reprs=True)
            embedding = validate(result['atomic_reprs'][0], req['smiles'])
            if not np.array_equal(result['atomic_symbol'][0], [a.GetAtomicNum() for a in heavy.GetAtoms()]):
                raise ValueError('Atomic identity/order mismatch')
            if device != 'cpu':
                torch.cuda.synchronize()
            reply = dict(embedding=embedding.tolist(), inference_seconds=time.perf_counter()-start)
        except Exception as exc:
            reply = dict(error=str(exc))
        print(json.dumps(reply), file=protocol, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feature-worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--ckpt', type=Path)
    p.add_argument('--feature-python', type=Path, default=Path('.venv-spec2spec-features/bin/python'))
    p.add_argument('--xtb', type=Path, default=Path('.venv-spec2spec-features/bin/xtb'))
    p.add_argument('--cohort-csv', type=Path, default=Path('scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--torch-num-threads', type=int, default=1)
    p.add_argument('--xtb-threads', type=int, default=1)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--limit', type=int)
    p.add_argument('--timeout', type=float, default=1800)
    p.add_argument('--output-dir', type=Path, default=Path('results/gas_phase_benchmark/v3_common_45/spec2spec_workflow'))
    args = p.parse_args()
    if min(args.repeats, args.warmup, args.xtb_threads, args.torch_num_threads) < 1:
        p.error('Counts must be positive')
    if args.feature_worker:
        feature_worker(args.device, args.torch_num_threads)
        return
    if args.ckpt is None or (args.limit is not None and args.limit < 1):
        p.error('--ckpt required; --limit must be positive')
    import numpy as np
    import pandas as pd
    import torch
    from regression_eval import load_model
    from scripts.harmospec.build_xtb_spec2spec import xtb_one, key
    from scripts.harmospec.benchmark_spec2spec import tensorize
    torch.set_num_threads(args.torch_num_threads)
    device = torch.device(args.device)
    model = load_model(args.ckpt, device).eval()
    if not hasattr(model, 'spec2spec_version'):
        raise ValueError('Expected Spec2Spec checkpoint')
    cohort = pd.read_csv(args.cohort_csv).sort_values('panel_index')
    if args.limit:
        cohort = cohort.head(args.limit)
    if cohort.empty:
        raise ValueError('Empty cohort')
    if args.output_dir.exists():
        raise ValueError('Choose a new output directory; existing results are preserved')
    args.output_dir.mkdir(parents=True)
    rows, failures = [], []
    warmed = False
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    with (args.output_dir / 'unimol_worker.log').open('w') as log:
        # Keep the venv launcher path: resolve() follows its symlink to the
        # system Python and loses the virtual environment's site-packages.
        worker = subprocess.Popen([os.path.abspath(args.feature_python), str(Path(__file__).resolve()),
                    '--feature-worker', '--device', args.device, '--torch-num-threads', str(args.torch_num_threads)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        try:
            ready = worker.stdout.readline()
            if not ready or not json.loads(ready).get('ready'):
                raise RuntimeError(f'Feature worker failed using {os.path.abspath(args.feature_python)}; '
                                   f'inspect {args.output_dir / "unimol_worker.log"}')
            encoder_info = json.loads(ready)
            with tempfile.TemporaryDirectory(prefix='spec2spec-timing-') as scratch:
                for item in cohort.to_dict('records'):
                    for repeat in range(args.repeats):
                        start = time.perf_counter()
                        cache = Path(scratch) / f"{item['panel_index']}-{repeat}"
                        cfg = SimpleNamespace(cache_dir=cache, seed=624, xtb=args.xtb.resolve(),
                            xtb_threads=args.xtb_threads, timeout=args.timeout, imaginary_threshold=50.,
                            frequency_scale=1., fwhm=10.)
                        try:
                            sync()
                            start = time.perf_counter()
                            xtb_one(item['canonical_smiles'], cfg)
                            directory = cache / 'molecules' / key(item['canonical_smiles'])
                            meta = json.loads((directory / 'xtb.json').read_text())
                            with np.load(directory / 'xtb.npz') as data:
                                request = dict(smiles=item['canonical_smiles'], atoms=data['atoms'].tolist(), coordinates=data['coordinates'].tolist())
                                harmonic = data['harmonic_spectrum'].copy()
                            xtb_end = time.perf_counter()
                            def encode():
                                worker.stdin.write(json.dumps(request) + '\n'); worker.stdin.flush()
                                line = worker.stdout.readline()
                                if not line:
                                    raise RuntimeError('Feature worker exited')
                                answer = json.loads(line)
                                if 'error' in answer:
                                    raise RuntimeError(answer['error'])
                                return np.asarray(answer['embedding'], dtype=np.float32)
                            # Warm only the neural stages once; never count their startup.
                            if not warmed:
                                for _ in range(args.warmup):
                                    emb = encode()
                                    r = dict(harmonic_spectrum=harmonic, spec2spec_embedding=emb, spec2spec_num_atoms=[len(emb)])
                                    with torch.inference_mode():
                                        model({k: v.to(device) for k, v in tensorize(r).items()})
                                sync()
                                warmed = True
                            feature_start = time.perf_counter()
                            emb = encode()
                            feature_end = time.perf_counter()
                            r = dict(harmonic_spectrum=harmonic, spec2spec_embedding=emb, spec2spec_num_atoms=[len(emb)])
                            with torch.inference_mode():
                                pred = model({k: v.to(device) for k, v in tensorize(r).items()})['exp_ir'].cpu().numpy()
                            sync()
                            end = time.perf_counter()
                            if not np.isfinite(pred).all():
                                raise ValueError('Nonfinite prediction')
                            rows.append(dict(**item, repeat=repeat, prepare_seconds=meta['prepare_seconds'],
                                xtb_opt_hessian_seconds=meta['xtb_opt_hessian_seconds'], render_seconds=meta['render_seconds'],
                                upstream_wall_seconds=xtb_end-start, unimol_with_ipc_seconds=feature_end-feature_start,
                                converter_seconds=end-feature_end, end_to_end_seconds=(xtb_end-start)+(end-feature_start)))
                            print(f"{item['sample_id']} repeat={repeat}: {rows[-1]['end_to_end_seconds']:.3f} s", flush=True)
                        except Exception as exc:
                            failures.append(dict(**item, repeat=repeat, error=str(exc), elapsed_seconds=time.perf_counter()-start))
                            if cache.exists():
                                shutil.copytree(cache, args.output_dir / 'failed_attempts' / cache.name)
                            print(f"FAILED {item['sample_id']}: {exc}", flush=True)
                        pd.DataFrame(rows).to_csv(args.output_dir / 'latency_raw.csv', index=False)
                        (args.output_dir / 'failures.json').write_text(json.dumps(failures, indent=2))
        finally:
            worker.stdin.close()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.terminate(); worker.wait(timeout=10)
    frame = pd.DataFrame(rows)
    timing = [c for c in frame if c.endswith('_seconds')]
    if rows:
        per = frame.groupby('record_index')[timing].mean()
        per.to_csv(args.output_dir / 'latency_per_molecule.csv')
    summary = dict(requested_molecules=len(cohort), repeats=args.repeats, successful_calls=len(rows), failed_calls=len(failures),
        complete=len(rows)==len(cohort)*args.repeats, checkpoint=str(args.ckpt.resolve()),
        device=args.device, device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
        xtb_threads=args.xtb_threads, torch_num_threads=args.torch_num_threads, encoder=encoder_info,
        xtb_version=subprocess.check_output([str(args.xtb.resolve()), '--version'], text=True, stderr=subprocess.STDOUT).strip(),
        timing_scope='Serial warm full workflow including xTB scratch I/O and feature IPC; excludes model loading, neural warmup and report writes',
        protocol='ETKDG/MMFF-or-UFF seed624; GFN2 --ohess tight; QC -50 cm-1; scale1 FWHM10; no rescue or SG',
        mean_seconds=per.mean().to_dict() if rows else {},
        warning='Failed calls excluded from conditional timing means; report coverage. Not an accuracy evaluation.')
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if failures:
        raise RuntimeError('Some calls failed; partial timings and failures preserved')


if __name__ == '__main__':
    main()
