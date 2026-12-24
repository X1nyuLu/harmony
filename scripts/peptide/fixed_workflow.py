"""Frozen peptide workflow: native generation -> BLEU projection -> Raman rerank."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import subprocess

import lmdb
import numpy as np
from tqdm import tqdm

from scripts.peptide import vib2mol_python
from scripts.peptide.bleu_projection import canonical, evaluate


def filter_formula(candidates, formula):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    return [s for s in candidates if rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) == formula]

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT.parent / 'vib2mol-v1'
RESULTS = NATIVE / 'results/peptide_validation/2026-10-14-06-12-25-479764'
GENERATOR_ROOT = NATIVE / 'checkpoints/peptide_real_achiral'
GENERATORS = {
    'no_formula': GENERATOR_ROOT / 'raman-kekule_smiles/vib2mol_matching_shared_mask/2026-10-14-05-32-27333e/epoch85_acc49.pth',
    'formula': GENERATOR_ROOT / 'raman-kekule_smiles-formula/vib2mol_matching_shared_mask/2026-10-14-05-33-02f677/epoch155_acc45.pth',
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def read_test():
    path = NATIVE / 'datasets/vibench/peptide_real_achiral/peptide_real_achiral_test.lmdb'
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as env:
        with env.begin() as txn:
            return [pickle.loads(txn.get(str(i).encode()))
                    for i in range(pickle.loads(txn.get(b'length')))]


def cosine(observed, prediction, mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() < 2:
        raise ValueError('Insufficient measured Raman points')
    a, b = np.asarray(observed)[mask], np.asarray(prediction)[mask]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite spectrum')
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    if norm <= 0:
        raise ValueError('Zero-norm spectrum')
    return float(np.dot(a, b)/norm)


def prepare(args):
    source = args.candidates_dir
    if args.generate:
        source = args.output/'generation'
        command = [str(vib2mol_python()), 'scripts/eval_peptide_generation.py',
                   '--ds', 'peptide_real_achiral', '--split', 'test', '--beam-size', '10',
                   '--batch-size', '8', '--seed', '624', '--device', args.device,
                   '--no-formula-checkpoint', str(GENERATORS['no_formula']),
                   '--formula-checkpoint', str(GENERATORS['formula']), '--output-dir', str(source.resolve())]
        subprocess.run(command, cwd=NATIVE, check=True)
    # The native summary freezes checkpoint identity and input generation settings.
    native_summary = json.loads((source/'summary.json').read_text())
    if (native_summary['dataset'], native_summary['split'], native_summary['status']) != (
            'peptide_real_achiral', 'test', 'complete'):
        raise ValueError('Expected completed real-peptide test generation')
    projection = args.output/'projection'
    if not projection.exists():
        evaluate(source/f'{args.variant}_candidates.jsonl', args.library, projection)
    else:
        saved = json.loads((projection/'summary.json').read_text())
        if saved['input_sha256'] != hashlib.sha256((source/f'{args.variant}_candidates.jsonl').read_bytes()).hexdigest():
            raise ValueError('Existing projection belongs to different inputs')
    projected = [json.loads(s) for s in (projection/'records.jsonl').read_text().splitlines()]
    records = read_test()
    if len(projected) != len(records):
        raise ValueError('Candidate and dataset counts differ')
    # Native LMDB cursor order is lexical (0,1,10,...), not integer order.
    # Identity matching is safe here only because each test molecule is unique.
    by_identity = {canonical(r['kekule_smiles']): r for r in records}
    if len(by_identity) != len(records) or len({r['target'] for r in projected}) != len(records):
        raise ValueError('Duplicate identities require explicit source record IDs')
    records = [by_identity[row['target']] for row in projected]
    tasks = []
    for i, (row, record) in enumerate(zip(projected, records)):
        if row['target'] != canonical(record['kekule_smiles']):
            raise ValueError(f'Candidate record order differs at {i}')
        metadata = {k: record['metadata_record'][k] for k in
                    ('sample_phase', 'preparation', 'matrix_high', 'matrix_low')}
        if float(record['metadata_record']['laser_wavelength_nm']) != 785.:
            raise ValueError('Expected 785 nm Raman')
        candidates = row['projected_candidates']
        if args.variant == 'formula':
            candidates = filter_formula(candidates, record['formula'])
        tasks.append(dict(index=i, target=row['target'], sequence=record['sequence'],
                          formula=record['formula'] if args.variant == 'formula' else None,
                          candidates=candidates, metadata=metadata))
    np.savez_compressed(args.output/'observed.npz',
                        raman=np.stack([r['raman'] for r in records]),
                        mask=np.stack([r['raman_mask'] for r in records]))
    dump(args.output/'tasks.json', tasks)
    dump(args.output/'generation_provenance.json', native_summary)
    print(json.dumps({'prepared_records': len(tasks), 'candidate_slots': sum(len(t['candidates']) for t in tasks)}))


def rerank(args):
    from harmony_mcp.provenance import fingerprint
    from harmony_mcp.configuration import CHECKPOINT_FLAGS
    tasks = json.loads((args.output/'tasks.json').read_text())
    observed = np.load(args.output/'observed.npz')
    signature = json.loads((ROOT/'datasets/peptide-augmentation-v1/build_signature.json').read_text())
    checkpoints = {**signature['stage_a_checkpoints'], 'harmonet': signature['harmonet']}
    if args.force_ckpt:
        checkpoints['forces'] = str(args.force_ckpt.resolve())
    metadata_dir = ROOT/'datasets/peptide-raman-fullml-v1'
    protocol = dict(checkpoints={k:fingerprint(v) for k,v in checkpoints.items()},
                    metadata=[fingerprint(metadata_dir/f) for f in
                              ('metadata_schema.json', 'metadata_vocab.json', 'metadata_train_stats.json')],
                    wavelength=785, scale=.965, sg=[14,3], fwhm=[12,12], seed=624,
                    fmax=.02, source=fingerprint(Path(__file__)),
                    predictor=fingerprint(ROOT/'scripts/harmospec/predict_smiles.py'))
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    cache = args.output/'forward_cache'/digest
    reusable = None
    if args.reuse_forward_dir:
        previous = json.loads((args.reuse_forward_dir/'forward_protocol.json').read_text())
        keys = ('checkpoints','metadata','wavelength','scale','sg','fwhm','seed','fmax','predictor')
        if any(previous[k] != protocol[k] for k in keys):
            raise ValueError('Requested forward cache uses a different scientific protocol')
        old_digest = hashlib.sha256(json.dumps(previous,sort_keys=True).encode()).hexdigest()
        reusable = args.reuse_forward_dir/'forward_cache'/old_digest
    dump(args.output/'forward_protocol.json', protocol)
    if args.preflight:
        print(json.dumps({'preflight': 'passed', 'records':len(tasks), 'cache':str(cache)}))
        return
    import torch
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run rerank on a GPU host, or explicitly choose --device cpu')
    from scripts.harmospec.predict_smiles import main as predict
    runtime, results = {}, []
    for task in tqdm(tasks[:args.limit] if args.limit else tasks, desc='Peptide fixed workflow'):
        scored = []
        for rank, smiles in enumerate(task['candidates']):
            key = hashlib.sha256(json.dumps([smiles, task['metadata']], sort_keys=True).encode()).hexdigest()[:24]
            destination = cache/key
            if reusable and (reusable/key/'complete.json').is_file():
                destination = reusable/key
            try:
                if not (destination/'complete.json').exists():
                    command = ['--smiles', smiles, '--metadata-json', json.dumps(task['metadata']),
                               '--metadata-dataset-dir', str(metadata_dir), '--device', args.device,
                               '--output-dir', str(cache), '--molecule-id', key, '--no-plot',
                               '--raman-wavelength', '785', '--scale', '.965', '--ir-fwhm', '12',
                               '--raman-fwhm', '12', '--sg-window', '14', '--sg-order', '3', '--seed', '624']
                    for name, flag in CHECKPOINT_FLAGS.items():
                        command += [flag, checkpoints[name]]
                    predict(command, runtime=runtime)
                    dump(destination/'complete.json', {'smiles':smiles, 'protocol':digest})
                with np.load(destination/'spectra.npz') as data:
                    prediction = data['predicted_raman'].reshape(-1)
                    if prediction.shape != (1024,):
                        raise ValueError(f'Unexpected Raman shape {prediction.shape}')
                    score = cosine(observed['raman'][task['index']], prediction, observed['mask'][task['index']])
                scored.append(dict(smiles=smiles, score=score, original_rank=rank))
            except Exception as exc:
                scored.append(dict(smiles=smiles, score=None, original_rank=rank, error=str(exc)))
        ranked = sorted(scored, key=lambda x: (x['score'] is None, -(x['score'] or 0), x['original_rank']))
        results.append(dict(**task, ranked=ranked))
        dump(args.output/'reranked_records.json', results)
    def summarize(rows):
        n = len(rows)
        return dict(records=n,
                    zero_candidate_records=sum(not r['candidates'] for r in rows),
                    before_top1=sum(bool(r['candidates']) and r['candidates'][0]==r['target'] for r in rows)/n if n else None,
                    harmony_top1=sum(bool(r['ranked']) and r['ranked'][0]['smiles']==r['target'] for r in rows)/n if n else None,
                    oracle=sum(r['target'] in r['candidates'] for r in rows)/n if n else None,
                    failed_candidates=sum(c['score'] is None for r in rows for c in r['ranked']),
                    complete_records=sum(all(c['score'] is not None for c in r['ranked']) for r in rows))
    report = dict(full=summarize(results), strict_excluding_GG=summarize([r for r in results if r['sequence']!='GG']),
                  full_cohort=len(results)==len(tasks),
                  protocol='Raman-only masked cosine; SG(14,3); formula filtering after BLEU when supplied; no stereochemical discrimination',
                  fallback='Failed candidates rank last, original order breaks ties',
                  caveat='Achiral SMILES do not specify experimental L/D conformations')
    dump(args.output/'summary.json', report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['prepare','rerank','all'], default='all')
    p.add_argument('--generate', action='store_true', help='Run native generation; otherwise reuse frozen candidates')
    p.add_argument('--variant', choices=['no_formula','formula'], default='no_formula')
    p.add_argument('--candidates-dir', type=Path, default=RESULTS)
    p.add_argument('--library', type=Path, default=ROOT/'datasets/peptide-bleu/standard_2to4.jsonl')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--force-ckpt', type=Path, help='Explicit replacement for a missing historical force checkpoint')
    p.add_argument('--reuse-forward-dir', type=Path, help='Reuse candidate spectra with matching checkpoints and rendering')
    p.add_argument('--limit', type=int)
    p.add_argument('--preflight', action='store_true')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    args.output = args.output.resolve()
    if args.stage in ('prepare','all'):
        prepare(args)
    if args.stage in ('rerank','all'):
        rerank(args)


if __name__ == '__main__':
    main()
