"""Preview pixel-wise MAE and paired ablation gains on pooled IR/Raman.

Uses signed raw-prediction caches from the regional ablation. Each model gets
SG(14,3) once; targets and harmonic inputs are unchanged. Repeated observations
are averaged within molecular connectivity groups at each valid pixel, then
molecules are weighted equally. This is not a 50:50 modality average.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys

import lmdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE
from utils.spectral_postprocessing import smooth_prediction

MODELS = {
    'full': ('Full features', 'red'),
    'without_graph': ('w/o graph', 'blue'),
    'without_harmonic': ('w/o harmonic', 'green'),
    'without_metadata': ('w/o metadata', 'gray'),
}


def load_inputs(source):
    manifest = json.loads((source/'manifest.json').read_text())
    if manifest['smoke_only']:
        raise ValueError('Full test cohort required')
    identities = pd.read_csv(source/'per_record_regions.csv')[
        ['sample_index', 'record_id', 'molecule_id', 'modality']].drop_duplicates()
    identities = identities.sort_values('sample_index')
    assert identities.sample_index.is_unique
    indices = identities.sample_index.to_numpy()
    targets, masks = [], []
    with lmdb.open(str(ROOT/'datasets/harmospec-v3/test.lmdb'),
                   readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        for item in identities.itertuples():
            record = pickle.loads(txn.get(str(item.sample_index).encode()))
            assert str(record['record_id']) == item.record_id
            targets.append(np.asarray(record['experimental_spectrum']).reshape(-1))
            masks.append(np.asarray(record['valid_mask'], bool).reshape(-1))
    target, mask = np.stack(targets), np.stack(masks)
    assert np.isfinite(target[mask]).all()
    predictions = {}
    for name in MODELS:
        with np.load(source/f'{name}_predictions.npz') as cached:
            signature = json.loads(str(cached['signature']))
            assert signature == manifest['checkpoints'][name]
            assert signature['protocol'] == 'raw-clamp-no-sg-v1'
            assert signature['sample_indices'] == indices.tolist()
            raw = cached['pred']
            assert raw.shape == target.shape and np.isfinite(raw).all()
            predictions[name] = smooth_prediction(raw, 14, 3)
    return identities, target, mask, predictions, manifest


def summarize(identities, target, mask, predictions):
    codes, molecules = pd.factorize(identities.molecule_id, sort=True)
    count = np.zeros((len(molecules), target.shape[1]))
    np.add.at(count, codes, mask)
    eligible = count > 0
    n_molecules = eligible.sum(axis=0)
    if not (n_molecules > 0).all():
        raise ValueError('Uncovered spectral pixels')
    output = {'wavenumber': np.linspace(400, 4000, target.shape[1]),
              'records': mask.sum(axis=0), 'molecules': n_molecules}
    for name, pred in predictions.items():
        summed = np.zeros_like(count)
        np.add.at(summed, codes, np.where(mask, np.abs(pred-target), 0))
        within_molecule = np.divide(summed, count, out=np.zeros_like(summed), where=eligible)
        output[name+'_mae'] = within_molecule.sum(axis=0)/n_molecules
    for name in list(MODELS)[1:]:
        output[name+'_mae_gain'] = output[name+'_mae']-output['full_mae']
    return pd.DataFrame(output)


def plot_preview(data, output):
    apply_manuscript_style(ROOT)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.15, top=.90, hspace=.16)
    for name, (label, color) in MODELS.items():
        axes[0].plot(data.wavenumber, data[name+'_mae'], label=label,
                     color=MAIN_PALETTE[color], lw=1.25)
        if name != 'full':
            axes[1].plot(data.wavenumber, data[name+'_mae_gain'],
                         color=MAIN_PALETTE[color], lw=1.25)
    axes[0].set_ylabel('Pixel-wise MAE')
    axes[1].set_ylabel('MAE difference\n(ablated − full)')
    axes[1].set_xlabel(r'Wavenumber (cm$^{-1}$)')
    axes[1].axhline(0, color='.45', ls='--', lw=.8)
    axes[1].set_xlim(400, 4000)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               ncol=4, frameon=False)
    fig.text(.5, .025,
             'Pooled IR/Raman; equal molecule weights at each valid pixel; prediction SG(14,3).\n'
             'No per-region normalization or extra curve smoothing. Positive difference = benefit from the removed input.',
             ha='center', fontsize=9)
    fig.savefig(output/'pixelwise_ablation_mae.png', dpi=200, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'results/regional_ablation_sg14_3_v1')
    parser.add_argument('--output', type=Path, default=ROOT/'publication/generated/pixelwise_ablation')
    args = parser.parse_args()
    identities, target, mask, predictions, manifest = load_inputs(args.input)
    data = summarize(identities, target, mask, predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output/'pixelwise_ablation_mae.csv', index=False)
    manifest['pixelwise_protocol'] = dict(sg_window=14, sg_order=3,
        normalization='none; stored targets and prediction amplitudes',
        weighting='within-molecule record mean per valid pixel, then equal molecule mean',
        difference='ablated MAE minus full MAE',
        uncertainty='descriptive means only; no CIs',
        caveat='IR-dominated pool; graph removal also removes fusion; non-seam matched models')
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    plot_preview(data, args.output)
    print(args.output/'pixelwise_ablation_mae.png')


if __name__ == '__main__':
    main()
