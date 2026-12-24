"""Paired spectral-region ablation on the fixed Fig.3 HarmoSpec-v3 cohort.

Raw nonnegative outputs, no SG/seam, no regional rescaling. Positive MSE gain
means ablated-model error minus full-model error. Bootstrap unit is molecule.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = 'checkpoints/harmospec-v3/exp_ir-exp_raman/'
CHECKPOINTS = {
    'full': BASE+'harmonet_graph_crossattn_all_heavy_nodes/2026-08-31-11-36-68189c/epoch112.pth',
    'without_graph': BASE+'harmonet_phase_preparation_matrix/2026-09-01-07-26-c560f4/epoch112.pth',
    'without_harmonic': BASE+'harmonet_graph_crossattn_all_heavy_nodes_no_theory/2026-09-02-02-54-1d7725/epoch109.pth',
    'without_metadata': BASE+'harmonet_graph_crossattn_all_heavy_nodes_no_metadata/2026-09-01-07-19-07b8e5/epoch84.pth',
}
REGIONS = [(400, 1000), (1000, 1500), (1500, 1800), (1800, 2500), (2500, 4000)]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize_full(y, mask):
    y = np.maximum(np.asarray(y, float), 0)
    low, high = y[mask].min(), y[mask].max()
    return (y-low)/max(high-low, 1e-12)


def regional_scores(target, predictions, mask, wave, min_coverage=.9):
    mask = np.asarray(mask, bool).copy()
    if not np.isfinite(target[mask]).all():
        raise ValueError('Nonfinite valid target')
    if any(not np.isfinite(p[mask]).all() for p in predictions.values()):
        raise ValueError('Nonfinite valid prediction; do not silently change paired mask')
    if not mask.any():
        raise ValueError('Empty full-spectrum mask')
    t = np.maximum(target, 0)
    p = {k: np.maximum(v, 0) for k, v in predictions.items()}
    nt = normalize_full(t, mask)
    npred = {k: normalize_full(v, mask) for k, v in p.items()}
    for lo, hi in REGIONS:
        window = (wave >= lo) & ((wave < hi) if hi < 4000 else (wave <= hi))
        valid = mask & window
        coverage = float(valid.sum()/window.sum())
        row = dict(region=f'{lo}-{hi}', valid_points=int(valid.sum()), coverage=coverage)
        if coverage < min_coverage or valid.sum() < 2:
            yield dict(row, status='low_coverage')
            continue
        active = bool(nt[valid].max() >= .05)
        row.update(status='active' if active else 'low_signal', target_peak=float(nt[valid].max()))
        for key in p:
            row[key+'_mse'] = float(np.mean((p[key][valid]-t[valid])**2))
            row[key+'_shape_mse'] = float(np.mean((npred[key][valid]-nt[valid])**2))
            denom = np.linalg.norm(npred[key][valid])*np.linalg.norm(nt[valid])
            row[key+'_cosine'] = float(npred[key][valid]@nt[valid]/denom) if active and denom > 1e-12 else np.nan
        for key in p:
            if key == 'full':
                continue
            for metric in ('mse', 'shape_mse'):
                row[key+'_'+metric+'_gain'] = row[key+'_'+metric]-row['full_'+metric]
            row[key+'_cosine_gain'] = row['full_cosine']-row[key+'_cosine']
        yield row


def bootstrap(values, n_bootstrap, seed):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    samples = np.empty(n_bootstrap)
    for start in range(0, n_bootstrap, 100):
        stop = min(start+100, n_bootstrap)
        samples[start:stop] = values[rng.integers(len(values), size=(stop-start, len(values)))].mean(axis=1)
    return tuple(np.quantile(samples, [.025, .975]))


def collect(args, output):
    import lmdb
    import torch
    from tqdm import tqdm
    from torch.utils.data import DataLoader, Subset
    from regression_eval import load_model
    from utils.dataloader import ExpSpecDataset
    from utils.metadata import metadata_collater_for_lmdb
    from rdkit import Chem
    torch.set_num_threads(args.threads)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu explicitly')
    path = ROOT/'datasets/harmospec-v3/test.lmdb'
    fingerprint = sha256(path)
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    records = []
    with env.begin() as txn:
        i = 0
        while (value := txn.get(str(i).encode())) is not None:
            r = pickle.loads(value)
            mol = Chem.MolFromSmiles(r['canonical_smiles'])
            key = Chem.MolToInchiKey(mol) if mol is not None else ''
            if not key:
                raise ValueError(f'Cannot resolve molecular identity at {i}')
            records.append(dict(sample_index=i, record_id=str(r['record_id']),
                                molecule_id=key.split('-')[0], modality=r['modality'],
                                target=np.asarray(r['experimental_spectrum']).reshape(-1),
                                mask=np.asarray(r['valid_mask'], bool).reshape(-1)))
            i += 1
            if args.limit and i >= args.limit:
                break
    env.close()
    assert len({r['record_id'] for r in records}) == len(records)
    assert all(r['modality'] in ('ir', 'raman') for r in records)
    dataset = ExpSpecDataset(str(path))
    dataset = Subset(dataset, range(len(records)))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        collate_fn=metadata_collater_for_lmdb(str(path)))
    predictions, provenance = {}, {}
    for name, ckpt in CHECKPOINTS.items():
        checkpoint = ROOT/ckpt
        signature = dict(checkpoint=ckpt, checkpoint_sha256=sha256(checkpoint),
                         dataset_sha256=fingerprint, records=len(records),
                         protocol='raw-clamp-no-sg-v1', sample_indices=list(range(len(records))))
        cache = output/f'{name}_predictions.npz'
        if cache.exists():
            with np.load(cache) as data:
                if json.loads(str(data['signature'])) != signature:
                    raise ValueError(f'Stale cache: {cache}; choose a new output directory')
                pred = data['pred'].copy()
        else:
            model = load_model(str(checkpoint), torch.device(args.device))
            assert not model.seam_loss_weight and not model.slope_loss_weight
            chunks = []
            with torch.no_grad():
                for batch in tqdm(loader, desc=name):
                    batch = batch.to(args.device)
                    outputs = model(batch, return_loss=False)
                    ir = outputs['exp_ir'].reshape(batch.num_graphs, -1)
                    raman = outputs['exp_raman'].reshape(batch.num_graphs, -1)
                    chunks.append(torch.where(batch.modality.reshape(-1, 1)==0, ir, raman).cpu().numpy())
            pred = np.concatenate(chunks)
            np.savez_compressed(cache, pred=pred, signature=json.dumps(signature))
            del model
        assert pred.shape == (len(records), 1024) and np.isfinite(pred).all()
        predictions[name] = pred
        provenance[name] = signature
    return records, predictions, provenance


def summarize(frame, args):
    results = []
    for (modality, region), group in frame.groupby(['modality', 'region'], sort=False):
        for branch in ('graph', 'harmonic', 'metadata'):
            for metric in ('mse', 'shape_mse', 'cosine'):
                full = 'full_'+metric
                ablated = 'without_'+branch+'_'+metric
                gain = ablated+'_gain'
                valid = group.dropna(subset=[full, ablated, gain])
                molecule = valid.groupby('molecule_id')[[full, ablated, gain]].mean()
                lo, hi = bootstrap(molecule[gain], args.bootstrap, args.seed)
                results.append(dict(modality=modality, region=region, information=branch, metric=metric,
                    records=len(valid), molecules=len(molecule), full_mean=molecule[full].mean(),
                    ablated_mean=molecule[ablated].mean(), mean_gain=molecule[gain].mean(),
                    ci95_low=lo, ci95_high=hi,
                    improved_molecule_fraction=(molecule[gain]>0).mean() if len(molecule) else np.nan))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--bootstrap', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=624)
    parser.add_argument('--min-coverage', type=float, default=.9)
    parser.add_argument('--limit', type=int, default=0, help='Smoke only; 0 means entire test split')
    parser.add_argument('--output', type=Path, default=ROOT/'results/regional_ablation_sg14_3_v1')
    parser.add_argument('--sg-window', type=int, default=14, help='0 reproduces historical raw evaluation')
    parser.add_argument('--sg-order', type=int, default=3)
    args = parser.parse_args()
    from utils.spectral_postprocessing import smooth_prediction, validate_sg
    validate_sg(args.sg_window, args.sg_order)
    previous_manifest = args.output/'manifest.json'
    if previous_manifest.exists():
        previous = json.loads(previous_manifest.read_text())
        if (previous.get('sg_window', 0), previous.get('sg_order', 3)) != (args.sg_window, args.sg_order):
            raise ValueError('Postprocessing changed; choose a new output directory')
    if args.bootstrap < 1 or args.limit < 0 or not 0 <= args.min_coverage <= 1:
        parser.error('Invalid bootstrap, limit, or coverage')
    args.output.mkdir(parents=True, exist_ok=True)
    records, predictions, provenance = collect(args, args.output)
    predictions = {key: smooth_prediction(value, args.sg_window, args.sg_order)
                   for key, value in predictions.items()}
    rows = []
    wave = np.linspace(400, 4000, 1024)
    for i, record in enumerate(records):
        meta = {k: v for k, v in record.items() if k not in ('target', 'mask')}
        for scores in regional_scores(record['target'], {k: v[i] for k, v in predictions.items()},
                                      record['mask'], wave, args.min_coverage):
            rows.append(dict(meta, **scores))
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output/'per_record_regions.csv', index=False)
    summary = summarize(frame, args)
    summary.to_csv(args.output/'summary.csv', index=False)
    manifest = dict(checkpoints=provenance, regions=REGIONS, records=len(records),
        sg_window=args.sg_window, sg_order=args.sg_order,
        modalities=frame[['sample_index', 'modality']].drop_duplicates().modality.value_counts().to_dict(),
        status_counts=frame.groupby(['modality', 'region', 'status']).size().reset_index(name='records').to_dict('records'),
        smoke_only=bool(args.limit), bootstrap=args.bootstrap, seed=args.seed,
        script_sha256=sha256(__file__), device=args.device, min_coverage=args.min_coverage,
        primary_metric='raw masked MSE; ablated minus full; equal molecule weight',
        secondary_metrics='full-mask minmax shape MSE; cosine on same scaled arrays without local rescaling',
        cosine_policy='target regional full-normalized peak >=0.05; nonzero norms; paired eligibility',
        identity='InChIKey first block', intervals='pointwise paired molecule bootstrap, not simultaneous',
        caveats=['One training seed/checkpoint per variant; CIs exclude training variability.',
                 'Graph ablation also removes graph fusion architecture; not independent causal attribution.',
                 'Low-signal regions retained for MSE; target-defined activity filter for cosine.',
                 'Historical Fig.3 non-seam models on DFT harmonic inputs; not production seam+SG.'])
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(summary[summary.metric.eq('mse')].to_string(index=False))


if __name__ == '__main__':
    main()
