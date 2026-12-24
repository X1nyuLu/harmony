#!/usr/bin/env python3
"""DFT-tensor -> HarmoNet pseudo spectra -> paired Vib2Mol pretraining LMDBs.

No writes to the sibling repository, no training launch. Original QMe14S splits
are pooled then deduplicated and assigned molecule-disjoint splits by hash.
HarmoSpec val/test connectivity identities are excluded from augmentation.
Each modality is exported independently; unknown metadata is not a gas label.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import lmdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_CKPT = 'checkpoints/harmospec-v3/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes/2026-08-31-11-36-68189c/epoch112.pth'


def records(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False)
    try:
        with env.begin() as txn:
            length = txn.get(b'length')
            n = int(pickle.loads(length)) if length else txn.stat()['entries']
            for index in range(n):
                raw = txn.get(str(index).encode())
                if raw is None:
                    raise ValueError(f'Missing record {path}:{index}')
                yield index, pickle.loads(raw)
    finally:
        env.close()


def identity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f'Invalid or multicomponent SMILES: {smiles}')
    # Conservative exclusion of stereoisomers sharing connectivity.
    return Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True, isomericSmiles=False)


def smiles_of(record):
    for field in ('canonical_smiles', 'smiles', 'smile', 'kekule_smiles'):
        value = record.get(field)
        if value:
            return value
    raise ValueError('No molecular identity')


def partition(key):
    value = int(hashlib.sha256(('624:' + key).encode()).hexdigest()[:8], 16) / 2**32
    return 'train' if value < .8 else 'eval' if value < .9 else 'test'


def normalize(values):
    values = np.maximum(np.asarray(values, dtype=np.float32).reshape(-1), 0)
    if values.shape != (1024,) or not np.isfinite(values).all() or values.max() <= 0:
        raise ValueError('Invalid/empty spectrum')
    return values / values.max()


def file_hash(path):
    sha = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def openmolspec_records(source, split):
    """Read sample-ID keyed LMDBs without changing their original split."""
    path = source / 'vib2mol' / f'openspec_{split}.lmdb'
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False, readahead=False)
    try:
        with env.begin() as txn:
            for key, blob in txn.cursor():
                if key == b'length':
                    continue
                yield key.decode(), pickle.loads(blob)
    finally:
        env.close()


def restore_openmolspec_spectra(record):
    """Undo recorded minmax, then peak-normalize; never rescale frequencies twice."""
    settings = record.get('spectrum_normalization', {})
    if settings.get('method') != 'minmax' or settings.get('version') != 1:
        raise ValueError('Expected OpenMolSpec minmax-v1 bounds')
    spectra = {}
    for modality in ('ir', 'raman'):
        bounds = settings['bounds'][modality]
        low, high = float(bounds['low']), float(bounds['high'])
        if (bounds.get('degenerate') or not np.isfinite([low, high]).all()
                or high <= low or bounds.get('below_low', 0) or bounds.get('above_high', 0)):
            raise ValueError(f'Noninvertible minmax bounds: {modality}')
        values = np.asarray(record[modality], dtype=np.float32).reshape(-1)
        if values.shape != (1024,) or not np.isfinite(values).all():
            raise ValueError(f'Invalid OpenMolSpec spectrum: {modality}')
        if values.min() < -1e-5 or values.max() > 1 + 1e-5:
            raise ValueError(f'Expected minmax-normalized spectrum: {modality}')
        spectra[modality] = normalize(values * (high - low) + low)
    return spectra


class Writer:
    def __init__(self, root, name, split):
        directory = root / name
        directory.mkdir(exist_ok=True, parents=True)
        self.env = lmdb.open(str(directory / f'{name}_{split}.lmdb'), subdir=False, map_size=1 << 40)
        self.n = 0
        self.buffer = []

    def add(self, record):
        self.buffer.append((str(self.n).encode(), pickle.dumps(record)))
        self.n += 1
        if len(self.buffer) >= 256:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        with self.env.begin(write=True) as txn:
            for key, value in self.buffer:
                txn.put(key, value)
        self.buffer.clear()

    def close(self):
        self.flush()
        with self.env.begin(write=True) as txn:
            txn.put(b'length', pickle.dumps(self.n))
        self.env.sync()
        self.env.close()


def audit_experiment(source):
    identities = {}
    counts = Counter()
    for split in ('train', 'val', 'test'):
        keys = set()
        for _, record in records(source / f'{split}.lmdb'):
            keys.add(identity(smiles_of(record)))
            counts[split] += 1
        identities[split] = keys
    overlaps = {f'{a}/{b}': len(identities[a] & identities[b])
                for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
    # Generator trained on the same HarmoSpec train split. Any connectivity
    # overlap with its held-out sets invalidates the intended experiment.
    if any(overlaps.values()):
        raise ValueError(f'Experimental split connectivity leakage: {overlaps}')
    return identities, dict(records=dict(counts), molecules={k: len(v) for k, v in identities.items()}, overlaps=overlaps)


def render_dft(record):
    import torch
    from models.constant import atom_masses
    from utils.dataloader import l3convert
    from pred_spectrum import hessfreq, chain_rule_ir, chain_rule_raman, get_raman_act, get_raman_intensity, lorenz_broadening
    pos = torch.as_tensor(record['pos'], dtype=torch.float32)
    centered = pos - pos.mean(0)
    linear = bool(torch.linalg.svdvals(centered)[1] < 1e-5)
    freq, modes = hessfreq(torch.as_tensor(record['Hii']).float(), torch.as_tensor(record['Hij']).float(),
        torch.as_tensor(record['edge_index']).long(), atom_masses[torch.as_tensor(record['z']).long()],
        positions=pos, linear=linear, scale=.965)
    valid = torch.isfinite(freq) & (freq > 0)
    frequency, modes = freq[valid], modes[valid]
    grid = torch.linspace(400, 4000, 1024)
    ir = lorenz_broadening(frequency, chain_rule_ir(torch.as_tensor(record['dedipole']).float(), modes), grid, sigma=20.)
    dp = l3convert(torch.as_tensor(record['depolar']).float())
    activity = get_raman_act(chain_rule_raman(dp, modes))
    raman = lorenz_broadening(frequency, get_raman_intensity(frequency, activity, init_wl=532.), grid, sigma=12.)
    return {'ir': normalize(ir.numpy()), 'raman': normalize(raman.numpy())}, int((~valid).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('datasets/qme14s-opt'))
    p.add_argument('--source-kind', choices=('tensors', 'g16-extracted', 'fullml-vbmols', 'paired-cache', 'openmolspec'), default='tensors')
    p.add_argument('--cache-prefix', default='qme14s')
    p.add_argument('--metadata-mode', choices=('fixed', 'train-patterns'), default='fixed')
    p.add_argument('--pattern-top-k', type=int, default=8)
    p.add_argument('--pattern-min-count', type=int, default=20)
    p.add_argument('--metadata-seed', type=int, default=624)
    p.add_argument('--name-prefix', default='qme14s')
    p.add_argument('--experiment', type=Path, default=Path('datasets/harmospec-v3'))
    p.add_argument('--ckpt', type=Path, default=Path(DEFAULT_CKPT))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--limit-molecules', type=int)
    p.add_argument('--batch-size', type=int, default=32, help='Molecules per inference batch (two modalities each)')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--sg-window', type=int, default=14, help='0 disables; default SG(14,3)')
    p.add_argument('--sg-order', type=int, default=3)
    p.add_argument('--metadata-json', default='{}', help='Shared explicit condition, otherwise all unknown')
    args = p.parse_args()
    from scripts.harmospec.pseudo_conditions import inchi_identity, pattern_catalog, sample_conditions, cached_records
    if args.pattern_top_k < 1 or args.pattern_min_count < 1:
        p.error('Pattern limits must be positive')
    if args.metadata_mode == 'train-patterns' and args.metadata_json != '{}':
        p.error('Do not combine sampled and fixed metadata')
    if args.batch_size < 1 or (args.limit_molecules is not None and args.limit_molecules < 1):
        p.error('Batch size/limit must be positive')
    if args.output.exists():
        p.error('Output exists; choose a new output directory')
    if args.source_kind == 'openmolspec':
        source_manifest = json.loads((args.source / 'summary.json').read_text())
        if source_manifest.get('state') != 'completed' or source_manifest.get('version') != 'vib2mol-hc-v1':
            p.error('Expected complete OpenMolSpec vib2mol-hc-v1 release')
        for split in ('train', 'eval', 'test'):
            if not (args.source / 'vib2mol' / f'openspec_{split}.lmdb').is_file():
                p.error(f'Missing OpenMolSpec split: {split}')
    if args.source_kind == 'g16-extracted':
        source_manifest = json.loads((args.source / 'manifest.json').read_text())
        if source_manifest.get('schema') != 'vbmols-g16-harmonic-v1':
            p.error('Expected audited G16 extraction manifest')
        for key, expected in {'grid': [400,4000,1024], 'frequency_scale': .965,
                              'ir_sigma': 20, 'raman_sigma': 12, 'raman_wavelength_nm': 532}.items():
            if source_manifest.get(key) != expected:
                p.error(f'Incompatible extracted spectrum setting: {key}')
    fullml_profile = None
    if args.source_kind == 'fullml-vbmols':
        source_manifest = json.loads((args.source / 'full_ml_manifest.json').read_text())
        fullml_profiles = {
            'vbmols-eqv3-fullml-sdbs-clean-v1': {
                'source': 'vbmols-g16-sdbs-clean-v1',
                'experiment': 'harmospec-legacy-sdbs-fullml-clean-v1',
                'schema': 'sdbs-connectivity-clean-v1',
                'training': ['harmospec-v3-fullml-sdbs-clean-v1/train',
                             'harmospec-legacy-sdbs-fullml-clean-v1/train'],
            },
            'vbmols-eqv3-fullml-legacy-both-clean-v1': {
                'source': 'vbmols-g16-legacy-both-clean-v1',
                'experiment': 'harmospec-legacy-nist-sdbs-joint-v1',
                'schema': 'legacy-nist-sdbs-harmonet-joint-v1',
                'training': ['harmospec-v3-fullml-legacy-both-clean-v1/train',
                             'harmospec-legacy-nist-sdbs-joint-v1/train'],
            },
        }
        fullml_profile = fullml_profiles.get(source_manifest.get('dataset'))
        if (fullml_profile is None
                or source_manifest.get('source_dataset') != fullml_profile['source']):
            p.error('Expected an audited holdout-clean VB-Mols FullML source')
        pipeline = source_manifest.get('pipeline', {})
        if (pipeline.get('force_protocol') != 'independent-direct-force-terminal-energy-v1'
                or pipeline.get('grid') != [400.0, 4000.0, 1024]
                or pipeline.get('frequency_scale') != .965):
            p.error('Expected audited direct-force FullML harmonic inputs')
        if (source_manifest.get('missing_molecule_caches') != 0
                or any(source_manifest.get('failed_records', {}).values())
                or source_manifest.get('optimization_converged_molecules') != source_manifest.get('unique_molecules')):
            p.error('Incomplete VB-Mols FullML source')
    if args.source_kind == 'paired-cache':
        source_manifest = json.loads((args.source / 'manifest.json').read_text())
        if source_manifest.get('status') != 'complete':
            p.error('Cache export is not complete')
        for key, expected in {'grid': [400,4000,1024], 'frequency_scale': .965,
                              'ir_sigma': 20, 'raman_sigma': 12, 'raman_wavelength_nm': 532}.items():
            if source_manifest.get(key) != expected:
                p.error(f'Incompatible harmonic cache setting: {key}')
    if args.sg_window and not (3 <= args.sg_window <= 1024 and 0 <= args.sg_order < args.sg_window):
        p.error('Invalid SG window/order')
    if args.source_kind == 'fullml-vbmols':
        if args.experiment.resolve() != (ROOT / 'datasets' / fullml_profile['experiment']).resolve():
            p.error('FullML pseudo generation requires the matching clean experiment')
        clean_manifest = json.loads((args.experiment / 'manifest.json').read_text())
        if clean_manifest.get('schema') != fullml_profile['schema']:
            p.error('Clean experiment manifest is missing or incompatible')
        clean_checkpoint_root = ROOT / 'checkpoints' / fullml_profile['experiment']
        if not args.ckpt.is_file() or not args.ckpt.resolve().is_relative_to(clean_checkpoint_root.resolve()):
            p.error('FullML pseudo generation requires a matching clean-trained HarmoNet checkpoint')
        if fullml_profile['schema'] == 'legacy-nist-sdbs-harmonet-joint-v1':
            vb_manifest_path = ROOT / 'datasets' / fullml_profile['source'] / 'manifest.json'
            vb_manifest = json.loads(vb_manifest_path.read_text())
            if (vb_manifest.get('schema') != 'vbmols-legacy-nist-sdbs-clean-v1'
                    or vb_manifest.get('status') != 'complete'
                    or vb_manifest.get('source_holdout_sha256') != clean_manifest.get('source_holdout_sha256')):
                p.error('VB-Mols and joint HarmoNet holdout cohorts do not match')
    else:
        # Preserve the existing audited DFT-input route unchanged.
        if args.ckpt.resolve() != (ROOT / DEFAULT_CKPT).resolve():
            p.error('DFT-input generation requires its audited checkpoint')
        if args.experiment.resolve() != (ROOT / 'datasets/harmospec-v3').resolve():
            p.error('DFT-input generation requires the audited HarmoSpec-v3 splits')
    args.output.mkdir(parents=True)
    ids, audit = audit_experiment(args.experiment)
    (args.output / 'experimental_split_audit.json').write_text(json.dumps(audit, indent=2))
    if args.audit_only:
        print(json.dumps(audit, indent=2)); return
    import torch
    from scipy.signal import savgol_filter
    from regression_eval import load_model
    from utils.metadata import MetadataCollater
    from scripts.harmospec.predict_smiles import graph_sample, explicit_metadata
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    collater = MetadataCollater(args.experiment)
    conditions = explicit_metadata(args.metadata_json, collater)
    if any(len(v) != 1 for v in conditions.values()):
        raise ValueError('Use one condition per modality per export run')
    values = {m: conditions[m][0]['values'] for m in (0, 1)}
    catalog = (pattern_catalog(records, args.experiment / 'train.lmdb', args.pattern_top_k,
                               args.pattern_min_count) if args.metadata_mode == 'train-patterns' else None)
    if catalog:
        # Validate all sampled values against the checkpoint's vocabulary.
        for mod, items in catalog.items():
            for item in items:
                explicit_metadata(json.dumps({mod: item['values']}), collater)
        (args.output / 'metadata_patterns.json').write_text(json.dumps(catalog, indent=2))
    heldout_inchi = set()
    for split in ('val', 'test'):
        for _, record in records(args.experiment / f'{split}.lmdb'):
            heldout_inchi.add(inchi_identity(smiles_of(record)))
    source_test_inchi = set()
    if args.source_kind == 'openmolspec':
        # Preserve the upstream held-out test identities without generating test targets.
        for _, record in openmolspec_records(args.source, 'test'):
            source_test_inchi.add(inchi_identity(smiles_of(record)))
        audit['openmolspec_test_inchi_connectivity_count'] = len(source_test_inchi)
    audit['heldout_inchi_connectivity_count'] = len(heldout_inchi)
    (args.output / 'experimental_split_audit.json').write_text(json.dumps(audit, indent=2))
    model = load_model(args.ckpt, device).eval()
    writers = {}
    for route in ('dft', 'pseudo'):
        for modality in ('ir', 'raman'):
            name = f'{args.name_prefix}_{route}_{modality}'
            for split in ('train', 'eval', 'test'):
                writers[route, modality, split] = Writer(args.output, name, split)
    counts, seen, pending = Counter(), set(), []
    timings = Counter()
    generation_started = time.perf_counter()
    exclusions = (args.output / 'excluded.jsonl').open('w')
    failures = (args.output / 'failures.jsonl').open('w')
    def flush():
        if not pending:
            return
        graph_started = time.perf_counter()
        batch_conditions = [sample_conditions(catalog, ident, args.metadata_seed) if catalog else values
                            for _, ident, _, _ in pending]
        samples = []
        from scripts.harmospec.predict_smiles import metadata_record
        for (smi, _, theory, _), selected in zip(pending, batch_conditions):
            sample = graph_sample(smi, theory, 0, selected[0], collater)
            samples.append(sample)
            # Reuse graph construction for the second modality.
            other = sample.clone()
            other.modality = torch.tensor(1, dtype=torch.long)
            other.metadata_record = metadata_record(selected[1], collater)
            samples.append(other)
        timings['graph_and_conditions_seconds'] += time.perf_counter() - graph_started
        forward_started = time.perf_counter()
        with torch.inference_mode():
            out = model(collater(samples).to(device), return_loss=False)['hidden_states'].cpu().numpy()
        timings['collate_transfer_forward_seconds'] += time.perf_counter() - forward_started
        for i, (smi, ident, theory, provenance) in enumerate(pending):
            mol = Chem.MolFromSmiles(smi)
            base = dict(kekule_smiles=Chem.MolToSmiles(mol, kekuleSmiles=True), canonical_smiles=smi,
                        formula=rdMolDescriptors.CalcMolFormula(mol), molecule_key=ident, metadata=batch_conditions[i],
                        metadata_assignment='sampled_train_pattern' if catalog else 'fixed',
                        provenance=provenance, grid_cm1=[400, 4000, 1024])
            # Validate both modalities before writing either arm.
            predictions = []
            for m in (0, 1):
                raw = np.asarray(out[2*i+m]).reshape(-1)
                filtered = savgol_filter(raw, args.sg_window, args.sg_order) if args.sg_window else raw
                predictions.append((raw, normalize(filtered)))
            for m, modality in enumerate(('ir', 'raman')):
                raw, prediction = predictions[m]
                split = provenance['split'] if args.source_kind == 'openmolspec' else partition(ident)
                harmonic_source = ('EqV3 FullML' if args.source_kind == 'fullml-vbmols' else 'DFT')
                writers['dft', modality, split].add(dict(base, **{modality: theory[modality]}, spectrum_source=harmonic_source))
                writers['pseudo', modality, split].add(dict(base, **{modality: prediction},
                    harmonic_spectrum=theory[modality], raw_prediction=raw, spectrum_source='pseudo-experimental'))
            counts['generated_molecules'] += 1
        pending.clear()
        print(json.dumps(dict(counts)), flush=True)
    try:
        # Eval first: cross-split duplicates belong to eval, never the training pool.
        source_splits = ('eval', 'train') if args.source_kind == 'openmolspec' else ('train', 'val', 'test')
        for source_split in source_splits:
            iterator = (cached_records(records, args.source, args.cache_prefix,
                                       'eval' if source_split == 'val' else source_split)
                        if args.source_kind == 'paired-cache' else records(args.source / f'{source_split}.lmdb'))
            if args.source_kind == 'openmolspec':
                iterator = openmolspec_records(args.source, source_split)
            for index, record in iterator:
                counts['scanned'] += 1
                provenance = dict(source=str(args.source.resolve()), split=source_split, index=index)
                try:
                    smi = Chem.MolToSmiles(Chem.MolFromSmiles(smiles_of(record)))
                    ident = inchi_identity(smi)
                    if ident in seen:
                        counts['duplicates'] += 1; continue
                    seen.add(ident)
                    if ident in heldout_inchi:
                        counts['heldout_excluded'] += 1
                        exclusions.write(json.dumps(dict(provenance, smiles=smi, reason='real validation/test connectivity'))+'\n')
                        continue
                    if ident in source_test_inchi:
                        counts['source_test_excluded'] += 1
                        exclusions.write(json.dumps(dict(provenance, smiles=smi, reason='OpenMolSpec test connectivity'))+'\n')
                        continue
                    if args.source_kind == 'openmolspec':
                        theory = restore_openmolspec_spectra(record)
                        omitted = None
                        provenance['sample_id'] = record.get('sample_id', index)
                        provenance['spectrum_normalization'] = record['spectrum_normalization']
                    elif args.source_kind == 'paired-cache':
                        theory = {m: normalize(record[m]) for m in ('ir', 'raman')}
                        provenance['cached_provenance'] = record['cached_provenance']
                        omitted = record['cached_provenance'].get('omitted_nonpositive_or_nonfinite_internal_modes')
                    elif args.source_kind == 'g16-extracted':
                        theory = {m: normalize(record[m]) for m in ('ir', 'raman')}
                        omitted = record['omitted_modes']
                        provenance['g16_extraction'] = record['g16_provenance']
                    elif args.source_kind == 'fullml-vbmols':
                        if not record.get('full_ml_valid') or not record.get('eqv3_optimization_converged'):
                            raise ValueError('Invalid or unconverged FullML harmonic input')
                        theory = {m: normalize(record[m]) for m in ('ir', 'raman')}
                        omitted = record.get('eqv3_frequency_n_imaginary')
                        provenance['full_ml_molecule_key'] = record['full_ml_molecule_key']
                        provenance['eqv3_force_source'] = record.get('eqv3_force_source', 'direct')
                    else:
                        theory, omitted = render_dft(record)
                    provenance['omitted_nonpositive_or_nonfinite_internal_modes'] = omitted
                    pending.append((smi, ident, theory, provenance))
                except Exception as exc:
                    counts['failed'] += 1
                    failures.write(json.dumps(dict(provenance, error=str(exc)))+'\n')
                if len(pending) >= args.batch_size:
                    flush()
                if args.limit_molecules and counts['generated_molecules'] + len(pending) >= args.limit_molecules:
                    break
            if args.limit_molecules and counts['generated_molecules'] + len(pending) >= args.limit_molecules:
                break
        flush()
    finally:
        for w in writers.values():
            w.close()
        exclusions.close(); failures.close()
    manifest = dict(status='complete', counts=dict(counts), limit=args.limit_molecules,
        timings=dict(timings, generation_wall_seconds=time.perf_counter() - generation_started),
        source_kind=args.source_kind, name_prefix=args.name_prefix,
        script_sha256=file_hash(__file__),
        checkpoint=str(args.ckpt.resolve()), checkpoint_sha256=file_hash(args.ckpt),
        generator_training_dataset=(
            fullml_profile['experiment'] + '/train'
            if args.source_kind == 'fullml-vbmols' else 'harmospec-v3/train'),
        experiment=str(args.experiment.resolve()), metadata=None if catalog else values,
        metadata_mode=args.metadata_mode, metadata_patterns=catalog, metadata_seed=args.metadata_seed,
        sg_window=args.sg_window, sg_order=args.sg_order,
        grid=[400,4000,1024], frequency_scale=.965, ir_sigma=20, raman_sigma=12, raman_wavelength_nm=532,
        normalization='nonnegative peak normalization', split_policy='InChIKey first block SHA256 seed624 80/10/10',
        sources=dict(root=str(args.source.resolve())),
        export_counts={'/'.join(k): w.n for k,w in writers.items()},
        caveats=['Unknown metadata is not a physical phase.', 'Synthetic validation/test are NOT real experimental evaluation.',
                 'Generator training overlap must be revisited for any downstream dataset other than the audited HarmoSpec splits.'])
    if args.source_kind in ('g16-extracted', 'paired-cache'):
        manifest['extraction_manifest'] = source_manifest
        manifest['extraction_manifest_sha256'] = file_hash(args.source / 'manifest.json')
    if args.source_kind == 'fullml-vbmols':
        manifest['harmonic_input_source'] = 'EqV3 FullML, not Gaussian DFT'
        manifest['dft_route_name_is_compatibility_alias'] = True
        manifest['generator_training_datasets'] = fullml_profile['training']
        manifest['full_ml_manifest_sha256'] = file_hash(args.source / 'full_ml_manifest.json')
        manifest['clean_experiment_manifest_sha256'] = file_hash(args.experiment / 'manifest.json')
        if fullml_profile['schema'] == 'legacy-nist-sdbs-harmonet-joint-v1':
            manifest['clean_vbmols_manifest_sha256'] = file_hash(vb_manifest_path)
            manifest['source_holdout_sha256'] = clean_manifest['source_holdout_sha256']
            if counts['failed'] or counts['heldout_excluded']:
                manifest['status'] = 'incomplete'
                manifest['caveats'].append(
                    'Dual-heldout export encountered failures or unexpected heldout molecules; do not train from it.'
                )
        else:
            manifest['clean_sdbs_manifest_sha256'] = manifest['clean_experiment_manifest_sha256']
        manifest['caveats'].append(
            'The dft_* LMDB names are Vib2Mol-compatible harmonic-input aliases; their spectra are EqV3 FullML.'
        )
    if args.source_kind == 'openmolspec':
        manifest.update(
            split_policy='Preserve source eval/train; InChIKey block1 dedup with eval priority; no generated test',
            source_summary=source_manifest, source_summary_sha256=file_hash(args.source / 'summary.json'),
            additional_frequency_scale=1.0,
            spectrum_protocol='Native OpenMolSpec spectra: inverse minmax then peak normalization; no rerendering',
            frequency_scale=None, ir_sigma=None, raman_sigma=None, raman_wavelength_nm=None,
        )
        manifest['caveats'].append('Native Raman uses activity broadening before intensity conversion; not the QMe14S renderer. Domain shift is not validated.')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
