"""Paired IR frequency-scaling audit using FullML cached sticks, not warped spectra."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cosine(a, b, mask):
    a, b = np.clip(a[mask], 0, None), np.clip(b[mask], 0, None)
    a, b = a - a.min(), b - b.min()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow-dir', type=Path, default=Path(
        'results/gas_phase_benchmark/v3_common_45/eqv3_all_direct_workflow'))
    parser.add_argument('--cache-dir', type=Path, default=Path(
        'datasets/harmospec-v3-eqv3-fullml-direct-force-test-cache'))
    parser.add_argument('--output-dir', type=Path, default=Path(
        'results/gas_phase_benchmark/v3_common_45/eqv3_frequency_scale_audit'))
    args = parser.parse_args()
    cohort = pd.read_csv(args.workflow_dir / 'per_sample.csv')
    with np.load(args.workflow_dir / 'spectra.npz') as bundle:
        x = bundle['wavenumber_cm1'].astype(float)
        targets, masks = bundle['target_ir'], bundle['mask'].astype(bool)
        assert np.array_equal(bundle['panel_index'], cohort.panel_index)
    assert len(cohort) == cohort.record_index.nunique() == 45
    rows, spectra = [], []
    for i, row in cohort.iterrows():
        key = hashlib.sha256(row.canonical_smiles.encode()).hexdigest()[:24]
        with np.load(args.cache_dir / f'{key}.npz') as cache:
            signature = json.loads(str(cache['signature']))
            assert bool(cache['valid']) and bool(cache['optimization_converged'])
            assert str(cache['canonical_smiles']) == row.canonical_smiles
            assert signature['frequency_scale'] == .965
            assert signature['ir_fwhm_cm1'] == 20.
            assert signature['force_protocol'].startswith('independent-direct')
            f = cache['mode_frequency'].astype(float) / .965
            intensity = cache['mode_ir_intensity'].astype(float)
            stored = cache['ir'].astype(float)
        weight = np.clip((f - 1800.) / 400., 0, 1)
        weight = weight**2 * (3 - 2 * weight)
        variants = {'unscaled': f, 'uniform': f * .965,
                    'high_only': f * (1 - .035 * weight)}
        item = {'sample_id': row.sample_id, 'record_index': row.record_index,
                'canonical_smiles': row.canonical_smiles}
        mask = masks[i] & np.isfinite(targets[i])
        arrays = []
        for name, freq in variants.items():
            y = (intensity[:, None] * (20 / (2 * np.pi)) /
                 ((freq[:, None] - x[None, :])**2 + 100)).sum(axis=0)
            item[f'cosine_{name}'] = cosine(y, targets[i], mask)
            arrays.append((y-y.min())/(y.max()-y.min()))
        item['cosine_cached_full_spectrum'] = cosine(stored, targets[i], mask)
        item['cosine_latest_workflow'] = row.eqv3_harmonic_cosine
        item['high_only_minus_uniform'] = item['cosine_high_only'] - item['cosine_uniform']
        rows.append(item)
        spectra.append(arrays)
    df = pd.DataFrame(rows)
    gain = df.high_only_minus_uniform.to_numpy()
    rng = np.random.default_rng(624)
    ci = np.quantile(gain[rng.integers(0,45,(10000,45))].mean(axis=1), [.025,.975])
    summary = {
        'n': 45, 'means': df.filter(like='cosine_').mean().to_dict(),
        'high_only_minus_uniform': float(gain.mean()),
        'gain_bootstrap_ci95': ci.tolist(),
        'improved': int((gain>0).sum()), 'worse': int((gain<0).sum()),
        'max_cached_vs_rerendered_cosine_difference': float(
            (df.cosine_uniform-df.cosine_cached_full_spectrum).abs().max()),
        'scope': 'Exploratory test-panel audit. FullML batch-optimized cache geometries, NOT the latest serial-timing geometries. Cached sticks retain modes in scaled [200,4200] cm^-1; omitted Lorentzian tails may change the reconstructed baseline.',
        'protocol': 'Recover unscaled modes by dividing 0.965; retain intensities and FWHM=20. High-only: <=1800 unchanged, >=2200 times 0.965, cubic smoothstep between. All variants share masks and sticks.',
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir/'per_sample.csv', index=False)
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    np.savez_compressed(args.output_dir/'spectra.npz', wavenumber_cm1=x,
        predictions=np.asarray(spectra), variant_names=np.array(list(variants)),
        target_ir=targets, mask=masks, record_index=cohort.record_index.to_numpy())
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
