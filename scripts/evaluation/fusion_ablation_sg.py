"""Re-evaluate frozen Fig.3/SI fusion controls with SG(14,3), reusing raw caches.

Historical CSVs identify checkpoints; no best-checkpoint search or retraining.
Writes a separate resumable result set, leaving historical raw results intact.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluation.regional_ablation import sha256
from utils.spectral_postprocessing import smooth_prediction

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / 'publication/generated/figure3_ablation_inputs.csv'
REGIONAL = {'all_heavy': 'full', 'matrix': 'without_graph',
            'graph_no_theory': 'without_harmonic', 'graph_no_metadata': 'without_metadata'}


def load_checked_cache(path, checkpoint_hash, dataset_hash):
    with np.load(path, allow_pickle=False) as cache:
        signature = json.loads(str(cache['signature']))
        if (signature['checkpoint_sha256'] != checkpoint_hash
                or signature['dataset_sha256'] != dataset_hash):
            raise ValueError(f'Cache provenance mismatch: {path}')
        return {key: cache[key].copy() for key in cache.files if key != 'signature'}, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--output', type=Path, default=ROOT/'results/fusion_ablation_sg14_3_v1')
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader, Subset
    from regression_eval import collect_dft_and_exp, compute_metrics, load_model, load_result_metadata
    from utils.dataloader import ExpSpecDataset
    from utils.metadata import metadata_collater_for_lmdb
    from tqdm import tqdm
    if args.threads < 1 or args.batch_size < 1:
        parser.error('Positive threads and batch size required')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; select --device cpu explicitly')
    torch.set_num_threads(args.threads)
    dataset_path = ROOT/'datasets/harmospec-v3/test.lmdb'
    dataset_hash = sha256(dataset_path)
    targets = {}
    for task in ('exp_ir', 'exp_raman'):
        _, target, mask, ids = collect_dft_and_exp(str(dataset_path), task)
        targets[task] = (target, mask, ids)
    dataset = ExpSpecDataset(str(dataset_path))
    collate = metadata_collater_for_lmdb(str(dataset_path))
    args.output.mkdir(parents=True, exist_ok=True)
    sources = pd.read_csv(INPUTS)
    if not sources.model_key.is_unique:
        raise ValueError('Duplicate model keys')
    summary, provenance = [], {}
    manifest = dict(status='running', sg_window=14, sg_order=3,
                    input_manifest_sha256=sha256(INPUTS), dataset_sha256=dataset_hash,
                    script_sha256=sha256(__file__), checkpoints=provenance,
                    weighting='record-weighted; unchanged experimental targets and masks')
    for row in sources.to_dict('records'):
        key = row['model_key']
        old_csv = Path(row['path'])
        epoch = old_csv.name.split('_exp_')[0]
        checkpoint = ROOT/'checkpoints/harmospec-v3/exp_ir-exp_raman'/row['model_factory']/old_csv.parent.name/(epoch+'.pth')
        checkpoint_hash = sha256(checkpoint)
        model = None
        provenance[key] = dict(checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=checkpoint_hash,
                               historical_metrics=str(old_csv), historical_metrics_sha256=sha256(old_csv), tasks={})
        for task, (target, mask, ids) in targets.items():
            cache_path = args.output/f'{key}_{task}_raw.npz'
            source = None
            if cache_path.exists():
                data, signature = load_checked_cache(cache_path, checkpoint_hash, dataset_hash)
                if signature.get('task') != task or signature.get('cache_protocol') != 'raw-model-output-v1':
                    raise ValueError(f'Invalid output cache: {cache_path}')
                np.testing.assert_array_equal(data['sample_index'], ids)
                raw = data['pred']
                source = signature['source']
            elif key in REGIONAL:
                source = ROOT/f'results/regional_ablation_sg14_3_v1/{REGIONAL[key]}_predictions.npz'
                data, signature = load_checked_cache(source, checkpoint_hash, dataset_hash)
                if signature['protocol'] != 'raw-clamp-no-sg-v1' or signature['sample_indices'] != list(range(len(dataset))):
                    raise ValueError(f'Invalid regional cache: {source}')
                raw = data['pred'][ids]
            elif task == 'exp_ir' and (ROOT/f'results/figure3a_sg14_3_v1/{key}_raw.npz').exists():
                source = ROOT/f'results/figure3a_sg14_3_v1/{key}_raw.npz'
                data, signature = load_checked_cache(source, checkpoint_hash, dataset_hash)
                if signature['cache_protocol'] != 'raw-model-output-v1' or signature['limit'] != 0:
                    raise ValueError(f'Invalid trajectory cache: {source}')
                for actual, expected in ((data['sample_index'], ids), (data['target'], target), (data['mask'], mask)):
                    np.testing.assert_array_equal(actual, expected)
                raw = data['pred']
            else:
                if model is None:
                    model = load_model(str(checkpoint), device).eval()
                loader = DataLoader(Subset(dataset, ids.tolist()), batch_size=args.batch_size,
                                    shuffle=False, num_workers=0, collate_fn=collate)
                chunks = []
                with torch.no_grad():
                    for batch in tqdm(loader, desc=f'{key}/{task}'):
                        chunks.append(model(batch.to(device), return_loss=False)[task].detach().cpu().numpy())
                raw = np.concatenate(chunks).reshape(len(ids), -1)
                source = 'fresh inference'
            if raw.shape != target.shape or not np.isfinite(raw).all():
                raise ValueError(f'Invalid prediction array: {key}/{task}')
            # Audit raw outputs against the historical per-record export as well.
            historical = old_csv if task == 'exp_ir' else old_csv.with_name(old_csv.name.replace('exp_ir', 'exp_raman'))
            original = pd.read_csv(historical).sort_values('sample_index')
            np.testing.assert_array_equal(original.sample_index.to_numpy(), ids)
            raw_cosine = compute_metrics(raw, target, mask)['cosine']
            # Audit device/batch numerical drift separately from the SG effect.
            raw_audit_delta = float(np.max(np.abs(raw_cosine-original.cosine.to_numpy())))
            np.testing.assert_allclose(raw_cosine, original.cosine.to_numpy(), atol=1e-3, rtol=0)
            if abs(raw_cosine.mean()-original.cosine.mean()) > 2e-5:
                raise ValueError(f"Raw mean changed beyond numerical tolerance: {key}/{task}")
            signature = dict(checkpoint_sha256=checkpoint_hash, dataset_sha256=dataset_hash,
                             task=task, cache_protocol='raw-model-output-v1', source=str(source))
            if not cache_path.exists():
                np.savez_compressed(cache_path, pred=raw, sample_index=ids, signature=json.dumps(signature))
            cosine = compute_metrics(smooth_prediction(raw, 14, 3), target, mask)['cosine']
            frame = pd.DataFrame(load_result_metadata(str(dataset_path), ids))
            frame['cosine'] = cosine
            frame['raw_cosine'] = raw_cosine
            frame.to_csv(args.output/f'{key}_{task}_per_sample.csv', index=False)
            entry = dict(model_key=key, model_factory=row['model_factory'], task=task, n=len(ids),
                         cosine_mean=float(cosine.mean()), raw_cosine_mean=float(raw_cosine.mean()))
            summary.append(entry)
            provenance[key]['tasks'][task] = dict(records=len(ids), raw_cache_sha256=sha256(cache_path),
                                                 source=str(source), raw_audit_max_abs_delta=raw_audit_delta)
            pd.DataFrame(summary).to_csv(args.output/'summary.csv', index=False)
            (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            print(json.dumps(entry), flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    manifest['status'] = 'complete'
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
