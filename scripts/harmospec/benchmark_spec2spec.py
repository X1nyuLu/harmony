#!/usr/bin/env python3
"""Paired-panel accuracy and warm batch=1 Spec2Spec converter latency.

NOT SMILES-to-spectrum latency: excludes harmonic construction and atomic
embedding generation, as well as checkpoint loading and disk I/O.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from regression_eval import load_model, compute_metrics
from scripts.harmospec.benchmark_specgnn_metadata_latency import load_inputs


def tensorize(record):
    return {
        'ir': torch.as_tensor(np.asarray(record['harmonic_spectrum']), dtype=torch.float32).reshape(1, -1),
        'modality': torch.tensor([0]),
        'spec2spec_embedding': torch.as_tensor(record['spec2spec_embedding'], dtype=torch.float32),
        'spec2spec_num_atoms': torch.as_tensor(record['spec2spec_num_atoms'], dtype=torch.long),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', required=True, type=Path)
    parser.add_argument('--ds', default='harmospec-v3-spec2spec')
    parser.add_argument('--cohort-csv', type=Path, default=Path('scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--torch-num-threads', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, default=Path('results/gas_phase_benchmark/v3_common_45/spec2spec'))
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1:
        parser.error('Use positive --warmup and --repeats')
    torch.set_num_threads(args.torch_num_threads)
    device = torch.device(args.device)
    cohort, records = load_inputs(args.cohort_csv, Path('datasets') / args.ds / 'test.lmdb', None)
    model = load_model(args.ckpt, device)
    if not hasattr(model, 'spec2spec_version'):
        raise ValueError('Expected a trained Spec2Spec checkpoint')
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    raw_rows, predictions = [], []
    with torch.inference_mode():
        for i in range(args.warmup):
            data = {k: v.to(device) for k, v in tensorize(records[i % len(records)]).items()}
            model(data)
        sync()
        for row, record in zip(cohort.to_dict('records'), records):
            for repeat in range(args.repeats):
                sync()
                t0 = time.perf_counter()
                data = tensorize(record)
                t1 = time.perf_counter()
                data = {k: v.to(device) for k, v in data.items()}
                sync()
                t2 = time.perf_counter()
                pred = model(data)['exp_ir']
                sync()
                t3 = time.perf_counter()
                pred = pred.cpu().numpy().copy()
                sync()
                t4 = time.perf_counter()
                raw_rows.append({'record_index': row['record_index'], 'repeat': repeat,
                                 'preprocess_seconds': t1-t0, 'host_to_device_seconds': t2-t1,
                                 'forward_seconds': t3-t2, 'device_to_host_seconds': t4-t3,
                                 'converter_seconds': t4-t0})
                if repeat == 0:
                    predictions.append(pred[0])
    predictions = np.stack(predictions)
    target = np.stack([np.asarray(r['experimental_spectrum']).reshape(-1) for r in records])
    harmonic = np.stack([np.asarray(r['harmonic_spectrum']).reshape(-1) for r in records])
    mask = np.stack([np.asarray(r.get('valid_mask', np.ones(1024, bool))).reshape(-1) for r in records])
    metrics = compute_metrics(predictions, target, mask.copy())
    harmonic_metrics = compute_metrics(harmonic, target, mask.copy())
    frame = cohort.copy()
    for name, values in metrics.items():
        frame[name] = values
    frame['harmonic_cosine'] = harmonic_metrics['cosine']
    timings = pd.DataFrame(raw_rows)
    per_molecule = timings.groupby('record_index').mean(numeric_only=True).drop(columns='repeat')
    frame = frame.merge(per_molecule, on='record_index', validate='one_to_one')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / 'per_sample.csv', index=False)
    timings.to_csv(args.output_dir / 'latency_raw.csv', index=False)
    np.savez_compressed(args.output_dir / 'spectra.npz', prediction=predictions, target=target,
                        harmonic=harmonic, mask=mask, record_index=cohort.record_index.to_numpy())
    summary = {
        'method': 'Spec2Spec (HarmoSpec adaptation)', 'checkpoint': str(args.ckpt),
        'dataset': args.ds, 'n': len(records), 'device': str(device), 'batch_size': 1,
        'warmup': args.warmup, 'repeats': args.repeats, 'torch_num_threads': args.torch_num_threads,
        'torch': torch.__version__, 'platform': platform.platform(),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
        'timing_scope': 'warm spectral converter; excludes harmonic and atomic-embedding generation, model loading and disk IO',
        'mean_cosine': float(frame.cosine.mean()), 'valid_cosine_count': int(frame.cosine.notna().sum()),
        'mean_pearson': float(frame.pearson.mean()),
        'mean_converter_seconds': float(frame.converter_seconds.mean()),
        'timing_components_mean': per_molecule.mean().to_dict(),
        'no_sg_filter': True,
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
