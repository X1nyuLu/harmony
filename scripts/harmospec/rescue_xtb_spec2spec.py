#!/usr/bin/env python3
"""Retry missing xTB caches without touching existing successes or targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.harmospec.build_xtb_spec2spec import xtb_one, key, json_write
from tqdm import tqdm


def rescue_one(row, args, protocol):
    smi = row['smiles']
    directory = args.cache_dir / 'molecules' / key(smi)
    if (directory / 'xtb.json').exists():
        return dict(smiles=smi, status='cached')
    saved = sorted(directory.glob('attempt-*/xtbopt.xyz'), key=lambda p: p.stat().st_mtime, reverse=True)
    candidates = [(saved[0], protocol['seed'], False)] if saved else []
    candidates += [(None, protocol['seed'] + 1009 * (i+1), True) for i in range(args.conformers)]
    attempts = []
    started = time.perf_counter()
    for initial, seed, random_coords in candidates:
        params = SimpleNamespace(cache_dir=args.cache_dir, xtb=args.xtb.resolve(),
                 seed=seed, initial_xyz=initial, random_coords=random_coords, rescue=True,
                 opt_level='verytight', opt_cycles=args.opt_cycles, xtb_threads=args.xtb_threads,
                 timeout=args.timeout, imaginary_threshold=protocol['imaginary_threshold_cm1'],
                 frequency_scale=protocol['frequency_scale'], fwhm=protocol['lorentzian_fwhm_cm1'])
        try:
            xtb_one(smi, params)
            attempts.append(dict(seed=seed, initial=str(initial), success=True))
            result = dict(smiles=smi, status='recovered', attempts=attempts,
                          seconds=time.perf_counter()-started, selection='first QC-passing candidate')
            json_write(directory / 'rescue.json', result)
            return result
        except Exception as exc:
            attempts.append(dict(seed=seed, initial=str(initial), error=str(exc)))
    result = dict(smiles=smi, status='failed', attempts=attempts, error=attempts[-1]['error'],
                  seconds=time.perf_counter()-started)
    json_write(directory / 'rescue.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', type=Path, default=Path('datasets/harmospec-v3-xtb-spec2spec-cache'))
    p.add_argument('--failures', type=Path)
    p.add_argument('--xtb', type=Path, default=Path('.venv-spec2spec-features/bin/xtb'))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--xtb-threads', type=int, default=1)
    p.add_argument('--opt-cycles', type=int, default=2000)
    p.add_argument('--conformers', type=int, default=5)
    p.add_argument('--timeout', type=float, default=3600)
    p.add_argument('--limit-molecules', type=int)
    args = p.parse_args()
    if min(args.workers, args.xtb_threads, args.opt_cycles, args.conformers, args.timeout) <= 0:
        p.error('All resource and retry limits must be positive')
    if args.limit_molecules is not None and args.limit_molecules < 1:
        p.error('--limit-molecules must be positive')
    protocol = json.loads((args.cache_dir / 'protocol.json').read_text())
    rows = json.loads((args.failures or args.cache_dir / 'xtb-shard-0-failures.json').read_text())
    rows = list({r['smiles']: r for r in rows}.values())
    rows = [r for r in rows if not (args.cache_dir / 'molecules' / key(r['smiles']) / 'xtb.json').exists()]
    if args.limit_molecules:
        rows = rows[:args.limit_molecules]
    print(json.dumps({'pending_rescue': len(rows), 'existing_successes': 'preserved',
                      'max_opt_cycles': args.opt_cycles, 'new_conformers': args.conformers}), flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(rescue_one, r, args, protocol) for r in rows]
        for future in tqdm(as_completed(futures), total=len(futures), desc='xTB rescue'):
            results.append(future.result())
    report = args.cache_dir / f'rescue-report-{time.time_ns()}.json'
    json_write(report, results)
    failed = [r for r in results if r['status'] == 'failed']
    print(json.dumps({'recovered': sum(r['status']=='recovered' for r in results),
                      'failed': len(failed), 'report': str(report)}), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
