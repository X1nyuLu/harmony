"""Compare cached DFT-opt/freq and direct-force/direct-tensor harmonic spectra.

Illustrative test case selected for dual-modality coverage, an interpretable
ester structure and a small cached imaginary frequency, not spectral accuracy.
No experimental target, HarmoNet inference, or SG smoothing is used.
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import lmdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE

RECORDS = {'ir': 1360, 'raman': 3231}
SMILES = 'CCOC(=O)C(=O)OCC'
DFT_DIR = ROOT / 'datasets/harmospec-v3'
DIRECT_DIR = ROOT / 'datasets/harmospec-v3-eqv3-fullml-direct-force'
CACHE = ROOT / ('datasets/harmospec-v3-eqv3-fullml-direct-force-test-cache/'
                'e491cb9cd78f70ef17f220ff.npz')
OUTPUT = ROOT / 'publication/generated/harmonic_route_case_diethyl_oxalate'


def read_records(path):
    with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as env:
        with env.begin() as txn:
            return {m: pickle.loads(txn.get(str(i).encode())) for m, i in RECORDS.items()}


def normalized(values):
    values = np.asarray(values, dtype=float)
    assert values.shape == (1024,) and np.isfinite(values).all()
    assert values.min() >= 0 and values.max() > 0
    return values / values.max()


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_inputs():
    reference = read_records(DFT_DIR / 'test.lmdb')
    direct = read_records(DIRECT_DIR / 'test.lmdb')
    with np.load(CACHE, allow_pickle=False) as payload:
        cached = {k: payload[k].copy() for k in payload.files}
    spectra, metrics = {}, {}
    for modality in RECORDS:
        a, b = reference[modality], direct[modality]
        assert a['canonical_smiles'] == b['canonical_smiles'] == SMILES
        assert a['record_id'] == b['record_id'] and a['modality'] == modality
        assert b['eqv3_force_source'] == 'direct' and b['eqv3_optimization_converged']
        assert np.allclose(b['harmonic_spectrum'], cached[modality])
        spectra[modality] = tuple(normalized(r['harmonic_spectrum']) for r in (a, b))
        metrics[modality] = {'cosine': cosine(*spectra[modality])}
    theory_id = reference['ir']['theory_id']
    assert theory_id == reference['raman']['theory_id']
    with lmdb.open(str(DFT_DIR / 'theory_records.lmdb'), readonly=True,
                   lock=False, subdir=False) as env:
        with env.begin() as txn:
            for key, value in txn.cursor():
                if not key.isdigit():
                    continue
                theory = pickle.loads(value)
                if theory['theory_id'] == theory_id:
                    break
            else:
                raise ValueError('Missing DFT theory record')
    for modality in RECORDS:
        assert np.allclose(normalized(theory[modality]), spectra[modality][0])
    signature = json.loads(cached['signature'].item())
    audit = {
        'smiles': SMILES, 'name': 'Diethyl oxalate', 'split': 'test',
        'record_indices': RECORDS, 'theory_id': theory_id,
        'dft_theory_record_index': int(key),
        'dft_source': {k: theory[k] for k in ('source', 'source_record_id')},
        'selection': 'Illustrative small-imaginary-mode case; not accuracy-selected or representative statistics',
        'metrics': metrics, 'direct_pipeline': signature,
        'cache': str(CACHE.relative_to(ROOT)),
        'cache_sha256': hashlib.sha256(CACHE.read_bytes()).hexdigest(),
        'dft_record_sha256': hashlib.sha256(value).hexdigest(),
        'dft_dataset': str(DFT_DIR.relative_to(ROOT)),
        'direct_dataset': str(DIRECT_DIR.relative_to(ROOT)),
        'normalization': 'Independent peak normalization on the full 400-4000 cm^-1 grid',
        'smoothing': 'None; cached harmonic spectra, no HarmoNet or SG',
        'cached_imaginary_diagnostic': {
            'n_imaginary': int(cached['n_imaginary']),
            'minimum_cm1': float(cached['min_signed_frequency_cm1']),
            'protocol': 'Legacy removal of 5/6 eigenvalues nearest zero, scale=0.965; NOT geometric rigid-body projection',
        },
        'caveat': 'Both geometry and tensors change between routes; differences cannot be attributed only to imaginary modes.',
    }
    return spectra, audit


def plot_spectra(spectra, audit):
    apply_manuscript_style(ROOT, figure_width=11.8, display_width=11.8)
    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11,
                         'xtick.labelsize': 10, 'ytick.labelsize': 10,
                         'legend.fontsize': 10})
    fig = plt.figure(figsize=(11.8, 7.8))
    gs = fig.add_gridspec(2, 1, left=.075, right=.97, bottom=.13,
                          top=.77, hspace=.28)
    fig.text(.075, .94, 'Diethyl oxalate', fontsize=17)
    fig.text(.075, .90, 'HarmoSpec test  |  CCOC(=O)C(=O)OCC', fontsize=11)
    fig.text(.075, .855, 'DFT optimization + DFT frequency calculation',
             color=MAIN_PALETTE['blue'], fontsize=11)
    fig.text(.075, .82, 'EqV3 direct-force optimization + direct spectroscopic tensors',
             color=MAIN_PALETTE['orange'], fontsize=11)
    structure = fig.add_axes([.73, .805, .24, .175])
    structure.imshow(Draw.MolToImage(Chem.MolFromSmiles(SMILES), size=(650, 280)))
    structure.axis('off')
    x = np.linspace(400, 4000, 1024)
    for i, (modality, label) in enumerate([('ir', 'IR'), ('raman', 'Raman')]):
        ax = fig.add_subplot(gs[i, 0])
        a, b = spectra[modality]
        ax.fill_between(x, a, color=MAIN_PALETTE['blue'], alpha=.13)
        ax.plot(x, a, color=MAIN_PALETTE['blue'], lw=1.35, label='DFT-opt / DFT-freq')
        ax.plot(x, b, color=MAIN_PALETTE['orange'], lw=1.35,
                ls='--', label='EqV3-direct opt / freq')
        ax.text(.014, .93, f'{"AB"[i]}  {label}', transform=ax.transAxes,
                va='top', fontsize=13)
        ax.text(.985, .73, f'Cosine = {audit["metrics"][modality]["cosine"]:.3f}',
                transform=ax.transAxes, ha='right', fontsize=11)
        ax.legend(loc='upper right', frameon=False, ncol=2)
        ax.set(xlim=(400, 4000), ylim=(0, 1.2), yticks=[0, .5, 1],
               ylabel='Normalized intensity')
        if i == 1:
            ax.set_xlabel(r'Wavenumber (cm$^{-1}$)')
    fig.text(.075, .043, 'Cached harmonic spectra; frequency scale 0.965; no HarmoNet / SG.', fontsize=10)
    fig.text(.075, .015, r'EqV3 cache diagnostic: one imaginary mode at $-35.46$ cm$^{-1}$ (legacy zero-mode removal).', fontsize=10)
    return fig


def main():
    spectra, audit = load_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig = plot_spectra(spectra, audit)
    fig.savefig(OUTPUT / 'harmonic_comparison.png', dpi=220, bbox_inches=None)
    plt.close(fig)
    matrix = np.column_stack([np.linspace(400, 4000, 1024), *spectra['ir'], *spectra['raman']])
    np.savetxt(OUTPUT / 'spectra.csv', matrix, delimiter=',', comments='',
               header='wavenumber_cm1,dft_ir,eqv3_direct_ir,dft_raman,eqv3_direct_raman')
    (OUTPUT / 'provenance.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({'output': str(OUTPUT), 'metrics': audit['metrics']}, indent=2))


if __name__ == '__main__':
    main()
