"""Read-only spectrum audit; write separate raw/fixed-scale metric reports."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cosine(a, b, mask):
    a = np.clip(a[mask], 0, None)
    b = np.clip(b[mask], 0, None)
    a = a - a.min()
    b = b - b.min()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 0 else float('nan')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('md_runs'))
    parser.add_argument('--scale', type=float, default=0.965)
    parser.add_argument('--output', type=Path, default=Path('results/mlmd_frequency_scale_audit'))
    args = parser.parse_args()
    if args.scale <= 0:
        parser.error('scale must be positive')
    rows = []
    paths = sorted(set(args.root.rglob('*1024.npz')) | set(args.root.rglob('official_mace_mlmd_ir.npz')))
    for p in paths:
        with np.load(p) as z:
            if 'experimental_ir' not in z:
                continue
            grid, target, dft = [z[k].astype(float) for k in ('frequency_cm1', 'experimental_ir', 'harmonic_dft_ir')]
            mask = z['valid_mask' if 'valid_mask' in z else 'mask'].astype(bool)
            if 'frequency_raw_cm1' in z:
                f, y = z['frequency_raw_cm1'].astype(float), z['intensity_raw'].astype(float)
                variant = 'official'
                prediction_key = 'mace_mlmd_ir'
            else:
                variant = 'mdp' if 'mace_mdp_ir' in z else 'original'
                prediction_key = 'mace_mdp_ir' if variant == 'mdp' else 'ai2md_ir'
                raw_path = p.with_name('ir_mace_mdp.npz' if variant == 'mdp' else 'ir.npz')
                with np.load(raw_path) as raw:
                    f, y = raw['frequencies_cm'].astype(float), raw['intensities'].astype(float)
            stored = z[prediction_key].astype(float)
        f, y = f.reshape(-1), y.squeeze()
        if y.ndim != 1:
            y = y.reshape(y.shape[0], -1).sum(axis=-1)
        finite = np.isfinite(f) & np.isfinite(y)
        f, y = f[finite], np.clip(y[finite], 0, None)
        order = np.argsort(f)
        f, unique = np.unique(f[order], return_index=True)
        y = y[order][unique]
        raw_pred = np.interp(grid, f, y, left=0, right=0)
        scaled = np.interp(grid, f * args.scale, y, left=0, right=0)
        weight = np.clip((f - 1800) / 400, 0, 1)
        weight = weight**2 * (3 - 2 * weight)
        high_frequency = f * (1 - (1 - args.scale) * weight)
        if np.any(np.diff(high_frequency) <= 0):
            raise ValueError('High-only correction is not monotonic at this scale')
        high_only = np.interp(grid, high_frequency, y, left=0, right=0)
        mask &= np.isfinite(target) & np.isfinite(dft)
        mask &= (grid >= max(f[0], f[0] * args.scale)) & (grid <= min(f[-1], f[-1] * args.scale))
        meta_path = p.with_name('diagnostics.json' if variant == 'official' else 'metrics.json')
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        relative = p.relative_to(args.root)
        panel = args.root.name if relative.parts[0].startswith(('v3_gas_ir_', 'gas_ir_')) else relative.parts[0]
        row = dict(group=panel + '/' + variant,
                   sample=p.parent.name, path=str(p), scale=args.scale,
                   smiles=meta.get('canonical_smiles'), steps=meta.get('n_steps'),
                   qc_pass=meta.get('trajectory_qc_pass'),
                   response_checks_passed=meta.get('response_checks_passed'),
                   cosine_raw=cosine(raw_pred, target, mask),
                   cosine_scaled=cosine(scaled, target, mask),
                   cosine_high_only=cosine(high_only, target, mask),
                   cosine_dft=cosine(dft, target, mask),
                   cosine_stored=cosine(stored, target, mask),
                   scaled_vs_dft=cosine(scaled, dft, mask))
        row['gain'] = row['cosine_scaled'] - row['cosine_raw']
        rows.append(row)
    df = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output / 'per_sample.csv', index=False)
    summary = df.groupby('group').agg(n=('gain', 'size'), raw=('cosine_raw', 'mean'),
        scaled=('cosine_scaled', 'mean'), high_only=('cosine_high_only', 'mean'), gain=('gain', 'mean'),
        improved=('gain', lambda x: int((x > 0).sum())),
        worse=('gain', lambda x: int((x < 0).sum())), dft=('cosine_dft', 'mean'))
    summary.to_csv(args.output / 'summary.csv')
    print(summary.to_string(float_format=lambda v: f'{v:.6f}'))
    print('Maximum raw-vs-stored cosine difference:', (df.cosine_raw-df.cosine_stored).abs().max())
    print('Largest declines:')
    print(df.nsmallest(5, 'gain')[['group','sample','cosine_raw','cosine_scaled','gain']].to_string(index=False))


if __name__ == '__main__':
    main()
