"""Frozen-seam benzonitrile metadata sweep and experimental-input diagnostic.

No model changes/training. Experimental-as-harmonic inputs contain the label
and are distribution-shift diagnostics, never prediction accuracy evidence.
"""
import argparse
import copy
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path
import sys

import lmdb
import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from regression_eval import load_model
from utils.dataloader import ExpSpecDataset
from utils.metadata import metadata_collater_for_lmdb

DATASET = ROOT / 'datasets/harmospec-v3-eqv3-fullml-direct-force/train.lmdb'
CHECKPOINT = ROOT / 'checkpoints/harmospec-v3-eqv3-fullml-direct-force/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-18-06-17-36396b/epoch99.pth'
FIELDS = ('sample_phase', 'preparation', 'matrix_high', 'matrix_low', 'matrix_boundary_cm1')
SMILES = 'N#Cc1ccccc1'
WAVE = np.linspace(400, 4000, 1024)
BAND = (WAVE >= 2170) & (WAVE <= 2280)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_payload(record):
    payload = {field: record.get(field) for field in FIELDS}
    # Preserve the actual value/status contract, not source/instrument fields.
    available = record.get('metadata_available') or record.get('metadata_availability') or {}
    inferred = record.get('metadata_inferred') or {}
    payload['metadata_available'] = {
        field: bool(available.get(field, payload[field] not in (None, '', 'unknown')))
        for field in FIELDS}
    payload['metadata_inferred'] = {field: bool(inferred.get(field, False)) for field in FIELDS}
    for field in FIELDS:
        value = payload[field]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            payload[field] = None
    return payload


def payload_key(payload):
    return json.dumps(payload, sort_keys=True)


def scan_training(path):
    patterns, counts, donors, targets = {}, Counter(), {}, {}
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for key, value in tqdm(txn.cursor(), desc='Audit training metadata'):
            if not key.isdigit():
                continue
            record = pickle.loads(value)
            if record.get('modality') != 'ir':
                continue
            payload = semantic_payload(record)
            identity = payload_key(payload)
            patterns[identity] = payload
            counts[identity] += 1
            donors.setdefault(identity, int(key))
            if record.get('canonical_smiles') == SMILES:
                targets[int(key)] = record
    env.close()
    if not targets:
        raise ValueError('No benzonitrile IR references found')
    return patterns, counts, donors, dict(sorted(targets.items()))


def cosine(a, b, mask):
    a, b = a[mask].astype(float), b[mask].astype(float)
    a, b = a-a.min(), b-b.min()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-12 else np.nan


def band_features(y, mask):
    selected = BAND & mask & np.isfinite(y)
    x, values = WAVE[selected], y[selected].astype(float)
    if len(values) < 3:
        return dict(peak_grid_cm1=np.nan, peak_quadratic_cm1=np.nan,
                    band_height=np.nan, edge_peak=True)
    j = int(values.argmax())
    edge = j in (0, len(values)-1)
    fitted = np.nan
    if not edge:
        curvature = values[j-1] - 2*values[j] + values[j+1]
        if curvature < -1e-12 and np.allclose(np.diff(x[j-1:j+2]), WAVE[1]-WAVE[0]):
            offset = .5*(values[j-1]-values[j+1])/curvature
            if abs(offset) <= .5:
                fitted = x[j]+offset*(x[j+1]-x[j])
    return dict(peak_grid_cm1=float(x[j]), peak_quadratic_cm1=float(fitted),
                band_height=float(values[j]-min(values[0], values[-1])), edge_peak=edge)


def make_inputs(dataset, patterns, counts, donors, records):
    anchor_id = min(records)
    samples = {idx: dataset[idx] for idx in records}
    anchor = samples[anchor_id]
    for idx, sample in samples.items():
        if not torch.equal(sample.ir, anchor.ir):
            raise ValueError(f'Benzonitrile harmonic inputs differ: {idx}')
        if not records[idx].get('full_ml_valid'):
            raise ValueError(f'Invalid Stage-A input: {idx}')
    specs, inputs = [], []

    def add(kind, payload, idx=anchor_id, input_type='harmonic', count=0, donor=None):
        sample = samples[idx].clone()
        sample.metadata_record = copy.deepcopy(payload)
        if input_type == 'experimental_label':
            target = sample.exp_ir.clone()
            valid = sample.mask.bool() & torch.isfinite(target)
            sample.ir = torch.where(valid, target.clamp_min(0), torch.zeros_like(target))
        specs.append(dict(run_id=len(specs), kind=kind, reference_record=idx,
                          input_type=input_type, training_count=count, donor_record=donor,
                          **{field: payload[field] for field in FIELDS}, payload=payload))
        inputs.append(sample)

    for key in sorted(patterns, key=lambda key: (-counts[key], key)):
        add('observed_training_pattern', patterns[key], count=counts[key], donor=donors[key])
    for phase in ('unknown', 'liquid'):
        for matrix in ('unknown', 'ccl4', 'cs2', 'water', 'organic_solvent', 'other'):
            payload = semantic_payload(dict(sample_phase=phase, preparation='solution_cell',
                                            matrix_high=matrix, matrix_low=matrix,
                                            matrix_boundary_cm1=None))
            add('controlled_solution', payload, count=counts[payload_key(payload)])
    payload = semantic_payload({field: 'unknown' for field in FIELDS[:-1]})
    add('all_unknown_control', payload, count=counts[payload_key(payload)])
    for idx, record in records.items():
        for input_type in ('harmonic', 'experimental_label'):
            add('native_reference_pair', semantic_payload(record), idx, input_type,
                count=counts[payload_key(semantic_payload(record))], donor=idx)
    return specs, inputs, samples


def evaluate(specs, inputs, samples, predictions):
    rows = []
    for mode, outputs in predictions.items():
        for i, spec in enumerate(specs):
            sample = samples[spec['reference_record']]
            mask = sample.mask.numpy().ravel().astype(bool)
            target = sample.exp_ir.numpy().ravel()
            mask &= np.isfinite(target)
            row = {key: value for key, value in spec.items() if key != 'payload'}
            row.update(postprocessing=mode, **band_features(outputs[i], np.ones(1024, bool)))
            # Accuracy-like metrics ONLY for explicitly matched reference pairs.
            if spec['kind'] == 'native_reference_pair':
                row.update(cosine_to_matched_exp=cosine(outputs[i], target, mask),
                           local_cosine_to_matched_exp=cosine(outputs[i], target, mask & BAND),
                           valid_points=int(mask.sum()), label_leakage=spec['input_type']=='experimental_label')
                target_features = band_features(target, mask)
                row.update({f'exp_{key}': value for key, value in target_features.items()})
                row['peak_error_quadratic_cm1'] = row['peak_quadratic_cm1']-target_features['peak_quadratic_cm1']
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=Path, default=ROOT/'results/benzonitrile_metadata_sweep')
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error('threads/batch-size must be positive')
    torch.set_num_threads(args.threads)
    torch.manual_seed(624)
    patterns, counts, donors, records = scan_training(DATASET)
    dataset = ExpSpecDataset(str(DATASET))
    collate = metadata_collater_for_lmdb(DATASET)
    specs, inputs, samples = make_inputs(dataset, patterns, counts, donors, records)
    print(json.dumps(dict(patterns=len(patterns), references=len(records), inputs=len(inputs))), flush=True)
    model = load_model(str(CHECKPOINT), args.device)
    assert set(model.metadata_fields) == set(FIELDS)
    batches = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(inputs), args.batch_size), desc='Frozen HarmoNet'):
            batch = collate(inputs[start:start+args.batch_size]).to(args.device)
            batches.append(model(batch, return_loss=False)['hidden_states'].cpu().numpy())
    raw = np.concatenate(batches)
    assert raw.shape == (len(inputs), 1024) and np.isfinite(raw).all()
    # Identical semantic inputs must produce identical outputs (batching tolerance).
    identical = {}
    max_duplicate_error = 0.
    for i, spec in enumerate(specs):
        if spec['input_type'] != 'harmonic':
            continue
        key = payload_key(spec['payload'])
        if key in identical:
            max_duplicate_error = max(max_duplicate_error, float(abs(raw[i]-raw[identical[key]]).max()))
        identical[key] = i
    assert max_duplicate_error < 2e-5, max_duplicate_error
    # Verify compact scientific payloads reproduce unmodified dataset inference.
    with torch.inference_mode():
        native = model(collate(list(samples.values())).to(args.device), return_loss=False)['hidden_states'].cpu().numpy()
    native_rows = [i for i, s in enumerate(specs)
                   if s['kind'] == 'native_reference_pair' and s['input_type'] == 'harmonic']
    native_error = float(abs(native-raw[native_rows]).max())
    assert native_error < 2e-5, native_error
    predictions = dict(raw=raw, sg7_3=np.maximum(savgol_filter(raw.astype(float), 7, 3), 0),
                       sg19_4=np.maximum(savgol_filter(raw.astype(float), 19, 4), 0))
    metrics = evaluate(specs, inputs, samples, predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output/'metrics.csv', index=False)
    (args.output/'conditions.json').write_text(json.dumps(specs, indent=2)+'\n')
    ids = list(samples)
    np.savez_compressed(args.output/'spectra.npz', wavenumber=WAVE,
                        **{f'pred_{key}': value for key, value in predictions.items()},
                        inputs=np.stack([s.ir.numpy().ravel() for s in inputs]),
                        reference_ids=ids, targets=np.stack([samples[i].exp_ir.numpy().ravel() for i in ids]),
                        masks=np.stack([samples[i].mask.numpy().ravel() for i in ids]))
    summary = dict(checkpoint=str(CHECKPOINT.relative_to(ROOT)), checkpoint_sha256=sha256(CHECKPOINT),
                   dataset=str(DATASET.relative_to(ROOT)), dataset_sha256=sha256(DATASET),
                   script_sha256=sha256(__file__), device=args.device, torch_version=torch.__version__,
                   n_observed_patterns=len(patterns), n_inputs=len(specs), training_ir_records=sum(counts.values()),
                   reference_ids=ids, max_duplicate_error=max_duplicate_error, native_payload_error=native_error,
                   metadata_contract_sha256={name: sha256(DATASET.parent/name) for name in (
                       'metadata_schema.json', 'metadata_vocab.json', 'metadata_train_stats.json')},
                   grid_spacing_cm1=float(WAVE[1]-WAVE[0]), peak_window_cm1=[2170, 2280],
                   reference_records=[dict(record_index=i, **{k: records[i].get(k) for k in
                       ('record_id', 'experimental_id', 'source', 'canonical_smiles')},
                       **{k: semantic_payload(records[i])[k] for k in FIELDS}) for i in ids],
                   caveats=['Benzonitrile references are training records, not held-out validation.',
                            'Only graph/harmonic are fixed; metadata values and observed/inferred status are varied.',
                            'Observed training patterns need not be physically applicable to benzonitrile.',
                            'Controlled solution combinations with zero count are unobserved combinations.',
                            'unknown/organic_solvent/other are not specific solvents; hexane and DMSO are not encoded.',
                            'Experimental-as-harmonic diagnostic contains the target; never report as predictive accuracy.',
                            'Experimental-input missing points are zero-filled; comparison uses the valid mask.',
                            'Quadratic peak is a local three-point estimate, not demonstrated sub-grid accuracy.',
                            'Raw peaks are primary; SG outputs are sensitivity/visualization companions.',
                            'No new experimental target exists for most metadata interventions.'])
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    dataset.env.close()
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
