#!/usr/bin/env python3
"""Non-destructive HarmoSpec -> xTB IR + coordinate-conditioned Uni-Mol2.

Stages: xtb (CPU workers), embed (one GPU per shard), assemble (single writer).
Raman records retain their indices but are inactive placeholders for IR-only
Spec2Spec. No experimental values are used to construct upstream features.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import time

import lmdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.harmospec.prepare_spec2spec import records, smiles_of, file_sha256, validate
from scripts.harmospec.unimol_atomic_export import install_atomic_export_fix, EXPORT_VERSION, molecule_with_xtb_coordinates


def key(smi):
    return hashlib.sha256(smi.encode()).hexdigest()


def json_write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, path)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def read_xyz(path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    rows = [line.split() for line in lines[2:2+n]]
    atoms = [row[0] for row in rows]
    xyz = np.array([[float(v) for v in row[1:4]] for row in rows])
    if len(atoms) != n or xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError('Invalid optimized XYZ')
    return atoms, xyz


def parse_modes(path):
    modes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts and parts[0].isdigit():
            # Optional symmetry column; the final column is YES or '-'.
            modes.append((float(parts[-3]), float(parts[-2])))
    result = np.asarray(modes, dtype=float)
    if result.ndim != 2 or result.shape[1] != 2 or not np.isfinite(result).all():
        raise ValueError('No finite modes in vibspectrum')
    return result[:, 0], result[:, 1]


def render(freq, intensity, scale=1., fwhm=10.):
    grid = np.linspace(400., 4000., 1024)
    active = (freq > 0) & (intensity > 0)
    delta = grid[:, None] - freq[active][None, :] * scale
    spectrum = ((fwhm / 2)**2 / (delta**2 + (fwhm / 2)**2) * intensity[active]).sum(1)
    if not np.isfinite(spectrum).all() or spectrum.max() <= 0:
        raise ValueError('Empty or invalid xTB IR spectrum')
    return (spectrum / spectrum.max()).astype(np.float32)


def xtb_one(smi, args):
    directory = args.cache_dir / 'molecules' / key(smi)
    directory.mkdir(parents=True, exist_ok=True)
    with lock(directory / '.lock'):
        if (directory / 'xtb.json').exists():
            return
        # Each retry has a fresh directory, never consumes stale xTB restarts.
        run = Path(tempfile.mkdtemp(prefix='attempt-', dir=directory))
        start = time.perf_counter()
        mol = Chem.MolFromSmiles(smi)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError('Invalid or multi-fragment molecule')
        mol = Chem.AddHs(mol)
        initial_xyz = getattr(args, 'initial_xyz', None)
        if initial_xyz:
            atoms, xyz = read_xyz(initial_xyz)
            mol = molecule_with_xtb_coordinates(smi, atoms, xyz)
            ff, ff_status = 'continued xTB geometry', None
        else:
            params = AllChem.ETKDGv3()
            params.randomSeed = args.seed
            params.useRandomCoords = getattr(args, 'random_coords', False)
            if AllChem.EmbedMolecule(mol, params) != 0:
                params.useRandomCoords = True
                if AllChem.EmbedMolecule(mol, params) != 0:
                    raise ValueError('ETKDG failed, including random-coordinate rescue')
            ff = 'MMFF94' if AllChem.MMFFHasAllMoleculeParams(mol) else 'UFF'
            ff_status = (AllChem.MMFFOptimizeMolecule(mol, maxIters=1000) if ff == 'MMFF94'
                         else AllChem.UFFOptimizeMolecule(mol, maxIters=1000))
        Chem.MolToXYZFile(mol, str(run / 'input.xyz'))
        prep_seconds = time.perf_counter() - start
        charge = Chem.GetFormalCharge(mol)
        uhf = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        rescue = getattr(args, 'rescue', False)
        command = [str(args.xtb), 'input.xyz', '--gfn', '2',
                   '--opt' if rescue else '--ohess', getattr(args, 'opt_level', 'tight'),
                   '--chrg', str(charge), '--uhf', str(uhf)]
        if rescue:
            command += ['--cycles', str(args.opt_cycles)]
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS=str(args.xtb_threads), MKL_NUM_THREADS=str(args.xtb_threads),
                   OPENBLAS_NUM_THREADS=str(args.xtb_threads))
        start = time.perf_counter()
        with (run / 'xtb.log').open('w') as log:
            subprocess.run(command, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=args.timeout)
        xtb_seconds = time.perf_counter() - start
        log = (run / 'xtb.log').read_text()
        if 'GEOMETRY OPTIMIZATION CONVERGED' not in log.upper():
            raise ValueError(f'xTB geometry convergence not confirmed: {run}/xtb.log')
        atoms, xyz = read_xyz(run / 'xtbopt.xyz')
        if atoms != [a.GetSymbol() for a in mol.GetAtoms()]:
            raise ValueError('xTB atom identities/order changed')
        if rescue:
            # Conservative distance-based connectivity screen, not bond-order proof.
            from rdkit.Chem import rdDetermineBonds
            inferred = Chem.MolFromXYZFile(str(run / 'xtbopt.xyz'))
            rdDetermineBonds.DetermineConnectivity(inferred, useVdw=True, covFactor=1.3)
            edges = lambda m: {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in m.GetBonds()}
            if edges(inferred) != edges(mol):
                raise ValueError('Rescue geometry failed distance-based connectivity screen')
            start_hess = time.perf_counter()
            with (run / 'hessian.log').open('w') as handle:
                subprocess.run([str(args.xtb), 'xtbopt.xyz', '--gfn', '2', '--hess', '--acc', '0.05',
                                '--chrg', str(charge), '--uhf', str(uhf)], cwd=run, env=env,
                               stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
            xtb_seconds += time.perf_counter() - start_hess
        freq, intensity = parse_modes(run / 'vibspectrum')
        if len(freq) != 3 * len(atoms):
            raise ValueError('Unexpected vibrational mode count')
        if freq.min() < -args.imaginary_threshold:
            raise ValueError(f'Significant imaginary frequency: {freq.min():.2f} cm-1')
        start = time.perf_counter()
        spectrum = render(freq, intensity, args.frequency_scale, args.fwhm)
        render_seconds = time.perf_counter() - start
        np.savez_compressed(directory / 'xtb.tmp.npz', atoms=np.asarray(atoms), coordinates=xyz,
                            frequency=freq, intensity=intensity, harmonic_spectrum=spectrum)
        os.replace(directory / 'xtb.tmp.npz', directory / 'xtb.npz')
        json_write(directory / 'xtb.json', dict(smiles=smi, attempt=str(run.resolve()),
                   rescue=rescue, seed=args.seed, initial_xyz=str(initial_xyz) if initial_xyz else None,
                   optimization=getattr(args, 'opt_level', 'tight'), opt_cycles=getattr(args, 'opt_cycles', None),
                   forcefield=ff, forcefield_status=ff_status, charge=charge, uhf=uhf,
                   prepare_seconds=prep_seconds, xtb_opt_hessian_seconds=xtb_seconds,
                   render_seconds=render_seconds, minimum_frequency=float(freq.min()),
                   timing_scope='offline construction; concurrent workers may contend for CPU'))


def input_cache(smi, args):
    directory = args.cache_dir / 'molecules' / key(smi)
    if (directory / 'xtb.json').exists():
        return directory, directory / 'xtb.npz', 'strict'
    flagged = getattr(args, 'flagged_ir_dir', None)
    if flagged is not None:
        directory = flagged / key(smi)
        if (directory / 'metadata.json').exists():
            meta = json.loads((directory / 'metadata.json').read_text())
            protocol = json.loads((args.cache_dir / 'protocol.json').read_text())
            if meta['smiles'] != smi or meta['status'] != 'imaginary_flagged' or meta['protocol'] != protocol:
                raise ValueError(f'Flagged provenance mismatch: {smi}')
            return directory, directory / 'xtb_flagged.npz', 'imaginary_flagged'
    raise ValueError(f'Missing successful xTB cache: {smi}')


def embed_all(smiles, args):
    def current_export(s):
        try:
            directory, _, _ = input_cache(s, args)
        except ValueError:
            return False
        path = directory / 'embedding.json'
        return path.exists() and json.loads(path.read_text()).get('export_version') == EXPORT_VERSION
    pending = [s for s in smiles if not current_export(s)]
    if not pending:
        return []
    import torch
    torch.from_numpy(np.zeros(1, dtype=np.float32)).numpy()
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing silent CPU encoding of a 1.1B model')
    from unimol_tools import UniMolRepr
    encoder = UniMolRepr(model_name='unimolv2', model_size='1.1B', remove_hs=True,
                         batch_size=args.batch_size, use_cuda=args.device != 'cpu',
                         use_gpu=args.device.split(':')[-1] if args.device != 'cpu' else '0', use_ddp=False)
    install_atomic_export_fix(encoder)
    provenance = dict(model='unimolv2-1.1B', weights_sha256=file_sha256(Path(encoder.model.pretrain_path)),
                      coordinates='xTB optimized; SMILES bonds; Uni-Mol2 removes H',
                      export_version=EXPORT_VERSION, original_spec2spec_encoder_verified=False)
    with lock(args.cache_dir / '.encoder.lock'):
        manifest = args.cache_dir / 'encoder-v2.json'
        if manifest.exists() and json.loads(manifest.read_text()) != provenance:
            raise ValueError('Different encoder weights in existing cache')
        json_write(manifest, provenance)
    failures = []
    for start in tqdm(range(0, len(pending), args.batch_size), desc='Uni-Mol xTB coordinates'):
        batch = pending[start:start + args.batch_size]
        # A failed batch is retried as single molecules, preserving other samples.
        def infer(group):
            arrays = []
            for s in group:
                directory, spectrum_path, _ = input_cache(s, args)
                with np.load(spectrum_path) as data:
                    arrays.append((data['atoms'].tolist(), data['coordinates'].copy()))
            import pandas as pd
            mols = [molecule_with_xtb_coordinates(s, a, c) for s, (a, c) in zip(group, arrays)]
            heavy_mols = [Chem.RemoveAllHs(m) for m in mols]
            if any(m.GetNumAtoms() > encoder.params['max_atoms'] for m in heavy_mols):
                raise ValueError('Molecule exceeds encoder max_atoms; refusing random atom cropping')
            begin = time.perf_counter()
            result = encoder.get_repr(pd.DataFrame({'ROMol': mols}), return_atomic_reprs=True)
            duration = time.perf_counter() - begin
            if len(result['atomic_reprs']) != len(group):
                raise ValueError('Encoder sample count mismatch')
            for i, (s, (atoms, _), values) in enumerate(zip(group, arrays, result['atomic_reprs'])):
                value = validate(values, s)
                expected = [a.GetAtomicNum() for a in heavy_mols[i].GetAtoms()]
                if len(value) != len(expected):
                    raise ValueError(f'Encoder heavy-atom count mismatch: expected {len(expected)}, got {len(value)}')
                if not np.array_equal(np.asarray(result['atomic_symbol'][i]), expected):
                    raise ValueError('Encoder atomic identity/order mismatch')
                directory, _, _ = input_cache(s, args)
                with lock(directory / '.lock'):
                    with (directory / 'embedding.tmp').open('wb') as handle:
                        np.save(handle, value, allow_pickle=False)
                    os.replace(directory / 'embedding.tmp', directory / 'embedding.npy')
                    json_write(directory / 'embedding.json', dict(batch_seconds=duration, batch_size=len(group), export_version=EXPORT_VERSION,
                               timing_scope='offline batched encoding, not serial deployment latency'))
        try:
            infer(batch)
        except Exception as batch_error:
            print(f'Embedding batch failed; retrying singly: {batch_error}', flush=True)
            for smi in batch:
                try:
                    infer([smi])
                except Exception as exc:
                    print(f'FAILED {smi}: {exc}', flush=True)
                    failures.append(dict(smiles=smi, error=str(exc)))
    return failures


def assemble(source, smiles, args):
    output = Path('datasets') / args.output_ds
    if output.exists() or output.resolve() == source.resolve():
        raise ValueError('Refusing to overwrite output/source dataset')
    try:
        resolved = {s: input_cache(s, args) for s in smiles}
    except ValueError as exc:
        raise RuntimeError(f'Cannot assemble: incomplete or invalid input cache: {exc}') from exc
    missing = [s for s, (d, spectrum, _) in resolved.items() if not spectrum.exists() or
               not all((d / f).exists() for f in ('embedding.json', 'embedding.npy'))]
    if missing:
        raise RuntimeError(f'Cannot assemble: {len(missing)} IR molecules incomplete; rerun cache stages')
    stale = [s for s, (d, _, _) in resolved.items() if json.loads((d / 'embedding.json').read_text()).get('export_version') != EXPORT_VERSION]
    if stale:
        raise RuntimeError(f'Cannot assemble: {len(stale)} outdated embeddings; rerun --stage embed')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + '.assembling-', dir=output.parent))
    counts = {}
    excluded_records = []
    exclusions = getattr(args, 'exclusions', {})
    for split in ('train', 'val', 'test'):
        env = lmdb.open(str(temporary / f'{split}.lmdb'), subdir=False, map_size=1 << 40)
        n, ir = 0, 0
        try:
            for index, record in tqdm(records(source / f'{split}.lmdb'), desc=f'Assemble {split}'):
                smi = smiles_of(record)
                if smi in exclusions:
                    excluded_records.append(dict(split=split, source_record_index=index,
                                                 smiles=smi, reason=exclusions[smi], modality=record['modality']))
                    continue
                record['source_record_index'] = index
                record['spec2spec_active'] = record['modality'] == 'ir'
                if record['modality'] == 'ir':
                    directory, spectrum_path, quality = resolved[smi]
                    with np.load(spectrum_path) as data:
                        record['harmonic_spectrum'] = data['harmonic_spectrum'].copy()
                    record['spec2spec_embedding'] = validate(np.load(directory / 'embedding.npy'), smiles_of(record))
                    record['spec2spec_harmonic_source'] = 'GFN2-xTB'
                    record['spec2spec_xtb_quality'] = quality
                    if quality == 'imaginary_flagged':
                        record['spec2spec_xtb_provenance'] = json.loads((directory / 'metadata.json').read_text())
                    ir += 1
                else:
                    # Keep original indices for paired panel/evaluation APIs.
                    record['spec2spec_embedding'] = np.zeros((1, 1536), dtype=np.float32)
                    record['spec2spec_harmonic_source'] = 'unchanged Raman; inactive for IR-only Spec2Spec'
                record['spec2spec_num_atoms'] = np.array([len(record['spec2spec_embedding'])], dtype=np.int64)
                with env.begin(write=True) as txn:
                    txn.put(str(n).encode(), pickle.dumps(record))
                n += 1
            with env.begin(write=True) as txn:
                txn.put(b'length', pickle.dumps(n))
            env.sync()
        finally:
            env.close()
        counts[split] = dict(records=n, active_ir=ir)
    for name in ('metadata_schema.json', 'metadata_vocab.json', 'metadata_train_stats.json', 'split_summary.json'):
        if (source / name).exists():
            shutil.copy2(source / name, temporary / name)
    json_write(temporary / 'excluded_records.json', excluded_records)
    json_write(temporary / 'spec2spec_manifest.json', dict(source_ds=args.source_ds, counts=counts,
               cache_dir=str(args.cache_dir.resolve()), protocol=json.loads((args.cache_dir / 'protocol.json').read_text()),
               encoder=json.loads((args.cache_dir / 'encoder-v2.json').read_text()), preserves_record_indices=not bool(excluded_records),
               source_index_field='source_record_index', excluded_records=excluded_records,
               flagged_ir_dir=str(getattr(args, 'flagged_ir_dir', None)),
               quality_counts={q: sum(v[2] == q for v in resolved.values()) for q in ('strict', 'imaginary_flagged')},
               task='IR only; Raman entries inactive'))
    os.rename(temporary, output)
    print(f'Dataset ready: {output}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-ds', default='harmospec-v3')
    p.add_argument('--output-ds', default='harmospec-v3-xtb-spec2spec')
    p.add_argument('--cache-dir', type=Path, default=Path('datasets/harmospec-v3-xtb-spec2spec-cache'))
    p.add_argument('--flagged-ir-dir', type=Path, help='Explicit opt-in to positive-mode spectra with imaginary-frequency flags')
    p.add_argument('--exclude-manifest', type=Path, help='JSON list of {smiles, reason}; excludes these molecules without changing split membership')
    p.add_argument('--stage', choices=['xtb', 'embed', 'assemble', 'all'], default='all')
    p.add_argument('--xtb', type=Path, default=Path('.venv-spec2spec-features/bin/xtb'))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--xtb-threads', type=int, default=1)
    p.add_argument('--timeout', type=float, default=1800)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--limit-molecules', type=int)
    p.add_argument('--seed', type=int, default=624)
    p.add_argument('--frequency-scale', type=float, default=1.)
    p.add_argument('--fwhm', type=float, default=10.)
    p.add_argument('--imaginary-threshold', type=float, default=50.)
    args = p.parse_args()
    if min(args.workers, args.xtb_threads, args.batch_size, args.num_shards) < 1 or not 0 <= args.shard_index < args.num_shards:
        p.error('Invalid workers/batch size/shard arguments')
    if args.frequency_scale <= 0 or args.fwhm <= 0 or args.imaginary_threshold < 0 or args.timeout <= 0:
        p.error('Invalid spectrum/QC parameters')
    if args.limit_molecules is not None and args.limit_molecules < 1:
        p.error('--limit-molecules must be positive')
    if args.stage in ('all', 'assemble') and (args.limit_molecules or args.num_shards != 1):
        p.error('Limited/sharded jobs must use --stage xtb or embed; assemble once separately')
    args.xtb = args.xtb.resolve()
    source = Path('datasets') / args.source_ds
    smiles = sorted({smiles_of(r) for split in ('train', 'val', 'test')
                     for _, r in records(source / f'{split}.lmdb') if r['modality'] == 'ir'})
    args.exclusions = {}
    if args.exclude_manifest:
        entries = json.loads(args.exclude_manifest.read_text())
        args.exclusions = {r['smiles']: r['reason'] for r in entries}
        if not set(args.exclusions) <= set(smiles) or not all(args.exclusions.values()):
            raise ValueError('Exclusion manifest has unknown molecules or empty reasons')
        smiles = [s for s in smiles if s not in args.exclusions]
    version = subprocess.check_output([str(args.xtb), '--version'], stderr=subprocess.STDOUT, text=True)
    protocol = dict(version=1, xtb_version=version.strip(), gfn=2, optimization='tight', seed=args.seed,
                    frequency_scale=args.frequency_scale, lorentzian_fwhm_cm1=args.fwhm,
                    grid=[400, 4000, 1024], imaginary_threshold_cm1=args.imaginary_threshold,
                    rdkit_version=Chem.rdBase.rdkitVersion)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with lock(args.cache_dir / '.protocol.lock'):
        path = args.cache_dir / 'protocol.json'
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError('Protocol changed: use a new cache directory')
        json_write(path, protocol)
    assigned = smiles[args.shard_index::args.num_shards]
    if args.limit_molecules:
        assigned = assigned[:args.limit_molecules]
    print(json.dumps(dict(unique_ir_molecules=len(smiles), assigned=len(assigned), stage=args.stage)), flush=True)
    failures = []
    if args.stage in ('xtb', 'all'):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(xtb_one, s, args): s for s in assigned}
            for future in tqdm(as_completed(futures), total=len(futures), desc='xTB'):
                try:
                    future.result()
                except Exception as exc:
                    failures.append(dict(smiles=futures[future], error=str(exc)))
    if args.stage in ('embed', 'all'):
        failures.extend(embed_all(assigned, args))
    json_write(args.cache_dir / f'{args.stage}-shard-{args.shard_index}-failures.json', failures)
    if failures:
        raise RuntimeError(f'{len(failures)} failures; inspect cache failure JSON and attempt logs; rerun to retry')
    if args.stage in ('assemble', 'all'):
        assemble(source, smiles, args)


if __name__ == '__main__':
    main()
