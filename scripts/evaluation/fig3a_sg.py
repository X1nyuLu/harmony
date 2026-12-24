"""Re-evaluate the six frozen Fig.3A IR checkpoints with common SG(14,3).

Includes SpecGNN so the comparison applies the same postprocessing to all
six models. Does not alter training, checkpoints or historical result files.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluation.regional_ablation import sha256, bootstrap
from utils.spectral_postprocessing import smooth_prediction

BASE = ROOT/'checkpoints/harmospec-v3/exp_ir-exp_raman'
CHECKPOINTS = {
    'specgnn': 'specgnn_original/2026-08-31-11-53-e0298c/epoch115.pth',
    'graph_only_matched': 'harmonet_graph_crossattn_all_heavy_nodes_no_theory_no_metadata/2026-09-02-07-34-065328/epoch80.pth',
    'theory': 'harmonet_theory/2026-09-01-07-17-49cc3b/epoch77.pth',
    'matrix': 'harmonet_phase_preparation_matrix/2026-09-01-07-26-c560f4/epoch112.pth',
    'graph_no_theory': 'harmonet_graph_crossattn_all_heavy_nodes_no_theory/2026-09-02-02-54-1d7725/epoch109.pth',
    'graph_global': 'harmonet_graph/2026-09-01-07-19-392057/epoch112.pth',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0, help='Smoke only: first N dataset records')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'results/figure3a_sg14_3_v1')
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size < 1:
        parser.error('Invalid limit/batch size')
    dataset_path = ROOT/'datasets/harmospec-v3/test.lmdb'
    for path in [dataset_path, *(BASE/p for p in CHECKPOINTS.values())]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.check_only:
        print('PASS: dataset and all six frozen checkpoints exist')
        return
    import torch
    from torch.utils.data import DataLoader, Subset
    from regression_eval import collect_predictions, compute_metrics, load_model, load_result_metadata
    from utils.dataloader import ExpSpecDataset
    from utils.metadata import metadata_collater_for_lmdb
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu explicitly')
    torch.set_num_threads(args.threads)
    dataset = ExpSpecDataset(str(dataset_path))
    if args.limit:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=metadata_collater_for_lmdb(str(dataset_path)))
    args.output.mkdir(parents=True, exist_ok=True)
    data_hash = sha256(dataset_path)
    summary, signatures = [], {}
    reference = None
    for index, (key, relative) in enumerate(CHECKPOINTS.items()):
        checkpoint = BASE/relative
        signature = dict(checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha256(checkpoint),
                         dataset_sha256=data_hash, task='exp_ir', limit=args.limit,
                         cache_protocol='raw-model-output-v1')
        cache = args.output/f'{key}_raw.npz'
        if cache.exists():
            with np.load(cache) as saved:
                if json.loads(str(saved['signature'])) != signature:
                    raise ValueError(f'Stale cache: {cache}; choose a new output directory')
                raw, target, mask, ids = [saved[k].copy() for k in ('pred', 'target', 'mask', 'sample_index')]
        else:
            model = load_model(str(checkpoint), torch.device(args.device)).eval()
            raw, target, mask, ids = collect_predictions(model, loader, 'exp_ir', torch.device(args.device))
            np.savez_compressed(cache, pred=raw, target=target, mask=mask, sample_index=ids,
                                signature=json.dumps(signature))
            del model
            if args.device.startswith('cuda'):
                torch.cuda.empty_cache()
        if len(np.unique(ids)) != len(ids) or not np.isfinite(raw).all():
            raise ValueError('Invalid predictions/sample IDs')
        if reference is None:
            reference = ids, target, mask
        else:
            for value, expected in zip((ids, target, mask), reference):
                np.testing.assert_array_equal(value, expected)
        cosine = compute_metrics(smooth_prediction(raw, 14, 3), target, mask)['cosine']
        if not np.isfinite(cosine).all():
            raise ValueError(f'Nonfinite cosine for {key}')
        records = pd.DataFrame(load_result_metadata(str(dataset_path), ids))
        records['cosine'] = cosine
        records.to_csv(args.output/f'{key}_per_sample.csv', index=False)
        low, high = bootstrap(cosine, 5000, 624+index)
        summary.append(dict(model_key=key, n=len(ids), cosine_mean=float(cosine.mean()),
                            bootstrap_ci_low=low, bootstrap_ci_high=high))
        signatures[key] = signature
        print(json.dumps(summary[-1]), flush=True)
    pd.DataFrame(summary).to_csv(args.output/'summary.csv', index=False)
    manifest = dict(status='complete', smoke_only=bool(args.limit), sg_window=14, sg_order=3,
                    checkpoints=signatures, records=len(reference[0]),
                    weighting='record-weighted to match historical Fig.3A',
                    intervals='5000 record-bootstrap replicates, seed624+model_index; no training-seed uncertainty',
                    applies_to='all six models including SpecGNN; targets unchanged',
                    script_sha256=sha256(__file__))
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(args.output/'summary.csv')


if __name__ == '__main__':
    main()
