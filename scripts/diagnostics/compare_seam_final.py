"""Paired raw-output seam audit; no smoothing or baseline subtraction."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from regression_eval import compute_metrics

root = Path(__file__).resolve().parents[2]
out = root / 'results/harmonet_seam_final'
rows, gains = [], []
for modality in ['ir', 'raman']:
    paths = [root / f'results/cross_route_harmonet/train_direct_test_direct/predictions_exp_{modality}_epoch77.npz',
             out / f'predictions_exp_{modality}_epoch99.npz']
    arrays = []
    for name, path in zip(['original77', 'seam99'], paths):
        with np.load(path) as data:
            order = np.argsort(data['sample_index'])
            pred, target, mask = [data[k][order].copy() for k in ['pred', 'target', 'mask']]
            ids = data['sample_index'][order]
        mask = mask.astype(bool)
        arrays.append((pred.copy(), target.copy(), mask.copy(), ids))
        metrics = compute_metrics(pred, target, mask)
        for a in [pred, target]:
            a /= np.maximum(np.where(mask, a, 0).max(axis=1, keepdims=True), 1e-12)
        dp, dt = np.diff(pred), np.diff(target)
        valid = mask[:, :-1] & mask[:, 1:]
        seams = np.arange(15, 1023, 16)
        boundary = (np.arange(1023)+1) % 16 == 0
        for region, selected in [('all', valid), ('quiet', valid & (target[:, :-1]<.05) & (target[:, 1:]<.05))]:
            b, interior = selected & boundary, selected & ~boundary
            shared = selected[:, seams] & selected[:, seams-1] & selected[:, seams+1]
            for measure, values in [('jump', abs(dp)), ('slope_error', abs(dp-dt)), ('target_jump', abs(dt))]:
                neighbors = (values[:, seams-1]+values[:, seams+1])/2
                rows.append(dict(modality=modality, model=name, region=region, measure=measure,
                    boundary_mean=values[b].mean(), interior_mean=values[interior].mean(),
                    local_boundary=values[:, seams][shared].mean(), local_neighbor=neighbors[shared].mean(),
                    cosine=np.mean(metrics['cosine'])))
    a, b = arrays
    assert np.array_equal(a[3], b[3]) and np.array_equal(a[2], b[2])
    assert np.allclose(a[1], b[1], equal_nan=True)
    m0, m1 = [compute_metrics(x[0], x[1], x[2])['cosine'] for x in arrays]
    gain = m1-m0
    rng = np.random.default_rng(624)
    boot = np.array([rng.choice(gain, len(gain), replace=True).mean() for _ in range(5000)])
    gains.append(dict(modality=modality, n=len(gain), original=np.mean(m0), seam=np.mean(m1),
        gain=gain.mean(), ci_low=np.quantile(boot,.025), ci_high=np.quantile(boot,.975), win_rate=np.mean(gain>0)))
table = pd.DataFrame(rows)
table['local_ratio'] = table.local_boundary/table.local_neighbor
table.to_csv(out / 'seam_audit.csv', index=False)
pd.DataFrame(gains).to_csv(out / 'seam_paired_cosine.csv', index=False)
print(table.to_string(index=False))
print(pd.DataFrame(gains).to_string(index=False))
