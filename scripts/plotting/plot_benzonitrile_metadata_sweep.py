"""Benzonitrile metadata response and label-as-input diagnostic (saved inference).

SG(7,3) visualizations, with raw companion figures. All spectra are scaled by
their full-range maximum; no local renormalization. Reference data are training
records, not a held-out solvent benchmark.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE, EXPERIMENT_COLOR

SOLVENTS = ('unknown', 'ccl4', 'cs2', 'water', 'organic_solvent', 'other')
COLORS = [MAIN_PALETTE[k] for k in ('gray', 'blue', 'green', 'orange', 'red', 'gray')]
NATIVE_NAMES = {342: 'Gas / gas cell', 343: 'Liquid / neat',
                344: 'CCl4 / CS2 (NIST IR 2)', 345: 'CCl4 / CS2 (NIST IR 3)',
                27216: 'Film (SDBS)', 27217: 'CCl4 solution (SDBS)'}


def full_scale(y, mask=None):
    mask = np.isfinite(y) if mask is None else mask & np.isfinite(y)
    denominator = np.max(y[mask])
    return y / max(float(denominator), 1e-12)


def label(spec):
    matrix = spec['matrix_high']
    if matrix != spec['matrix_low']:
        boundary = spec['matrix_boundary_cm1']
        boundary_text = f'{boundary:g}' if boundary is not None else '?'
        matrix = f"{matrix}/{spec['matrix_low']}@{boundary_text}"
    flags = ''.join('I' if spec['payload']['metadata_inferred'][f] else
                    ('O' if spec['payload']['metadata_available'][f] else '-')
                    for f in ('sample_phase', 'preparation', 'matrix_high', 'matrix_low', 'matrix_boundary_cm1'))
    return f"{spec['sample_phase']} / {spec['preparation']} / {matrix} [{flags}]"


def plot_solutions(specs, arrays, out, mode):
    wave, pred = arrays['wavenumber'], arrays[f'pred_{mode}']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.subplots_adjust(left=.07, right=.98, bottom=.2, top=.77, wspace=.25)
    for ax, phase in zip(axes, ('unknown', 'liquid')):
        for solvent, color in zip(SOLVENTS, COLORS):
            row = next(s for s in specs if s['kind']=='controlled_solution'
                       and s['sample_phase']==phase and s['matrix_high']==solvent)
            ax.plot(wave, full_scale(pred[row['run_id']]), color=color,
                    ls='--' if solvent=='other' else '-', label=solvent, lw=1.6)
        ax.set(xlim=(2150, 2300), xlabel=r'Wavenumber (cm$^{-1}$)',
               ylabel='Full-range peak-normalized intensity', title=f'Phase: {phase}; preparation: solution cell')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=6, frameon=False)
    fig.text(.5, .055, f'Fixed graph + harmonic; {mode}. Categories are not solvent identities. No experimental targets for these interventions.',
             ha='center', fontsize=10)
    fig.savefig(out/f'solution_metadata_{mode}.png', dpi=180)
    plt.close(fig)


def plot_all_patterns(specs, metrics, out):
    rows = [s for s in specs if s['kind']=='observed_training_pattern']
    raw = metrics[metrics.postprocessing.eq('raw')].set_index('run_id')
    sg = metrics[metrics.postprocessing.eq('sg7_3')].set_index('run_id')
    rows.sort(key=lambda s: raw.loc[s['run_id'], 'peak_quadratic_cm1'])
    fig, ax = plt.subplots(figsize=(12, max(7, len(rows)*.26)))
    fig.subplots_adjust(left=.47, right=.94, bottom=.10, top=.94)
    for i, s in enumerate(rows):
        a = raw.loc[s['run_id'], 'peak_quadratic_cm1']
        b = sg.loc[s['run_id'], 'peak_quadratic_cm1']
        ax.plot([a,b], [i,i], color='0.7', lw=1)
        ax.scatter(a,i,color=MAIN_PALETTE['blue'],s=20)
        ax.scatter(b,i,color=MAIN_PALETTE['orange'],s=20,marker='x')
    ax.set_yticks(range(len(rows)), [f"{label(s)} (n={s['training_count']})" for s in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r'C≡N local quadratic peak estimate (cm$^{-1}$)')
    ax.grid(axis='x', alpha=.2)
    ax.legend([Line2D([],[],color=MAIN_PALETTE['blue'],marker='o',ls=''),
               Line2D([],[],color=MAIN_PALETTE['orange'],marker='x',ls='')],
              ['Raw', 'SG(7,3)'], frameon=False)
    fig.text(.5, .975, 'All observed IR training metadata patterns applied to fixed benzonitrile input', ha='center', fontsize=12)
    fig.text(.5, .015, 'Status order: phase / preparation / matrix high / matrix low / boundary; O observed, I inferred, - missing.\n'
             'n counts training records, not benzonitrile replicates. Not a validated solvent-shift series.', ha='center', fontsize=9)
    fig.savefig(out/'all_metadata_peak_response.png', dpi=180)
    plt.close(fig)


def plot_label_input(specs, arrays, out, mode, local=True):
    wave = arrays['wavenumber']
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.3))
    fig.subplots_adjust(left=.065, right=.98, bottom=.16, top=.84, wspace=.25, hspace=.45)
    for ax, idx in zip(axes.ravel(), arrays['reference_ids']):
        pos = int(np.flatnonzero(arrays['reference_ids']==idx)[0])
        mask = arrays['masks'][pos].astype(bool)
        target = arrays['targets'][pos]
        pair = [s for s in specs if s['kind']=='native_reference_pair' and s['reference_record']==idx]
        ordinary = next(s for s in pair if s['input_type']=='harmonic')['run_id']
        leaked = next(s for s in pair if s['input_type']=='experimental_label')['run_id']
        ax.fill_between(wave, 0, np.where(mask, full_scale(target, mask), np.nan), color=EXPERIMENT_COLOR)
        ax.plot(wave, full_scale(arrays['inputs'][ordinary]), color=MAIN_PALETTE['blue'], ls='--', lw=1)
        ax.plot(wave, full_scale(arrays[f'pred_{mode}'][ordinary]), color=MAIN_PALETTE['red'], lw=1.7)
        ax.plot(wave, full_scale(arrays[f'pred_{mode}'][leaked]), color=MAIN_PALETTE['orange'], lw=1.7)
        ax.set(xlim=(2150, 2300) if local else (400,4000),
               title=f'{NATIVE_NAMES[int(idx)]} · {idx}', xlabel=r'Wavenumber (cm$^{-1}$)', ylabel='Normalized intensity')
    fig.legend([Line2D([],[],color=EXPERIMENT_COLOR,lw=7),
                Line2D([],[],color=MAIN_PALETTE['blue'],ls='--'),
                Line2D([],[],color=MAIN_PALETTE['red']),
                Line2D([],[],color=MAIN_PALETTE['orange'])],
               ['exp. (also diagnostic input)', 'Original harmonic input',
                'HarmoNet(harmonic)', 'HarmoNet(exp. label)'], ncol=4,loc='upper center',frameon=False)
    fig.text(.5,.93,f'Graph + metadata held fixed per record; model outputs: {mode}', ha='center',fontsize=12)
    fig.text(.5,.035,'Label-as-input is a deliberately shifted input, not a prediction benchmark. All references are training records.\n'
             'Curves normalized over the full range, not the zoom window; only model outputs are smoothed.',ha='center',fontsize=10)
    suffix = 'nitrile' if local else 'full'
    fig.savefig(out/f'label_input_{suffix}_{mode}.png',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'results/benzonitrile_metadata_sweep')
    parser.add_argument('--output',type=Path,default=ROOT/'publication/generated/metadata_cases/benzonitrile_sweep')
    args=parser.parse_args()
    specs=json.loads((args.input/'conditions.json').read_text())
    metrics=pd.read_csv(args.input/'metrics.csv')
    with np.load(args.input/'spectra.npz') as data:
        arrays={k:data[k] for k in data.files}
    assert len({s['run_id'] for s in specs})==len(specs)==len(arrays['pred_raw'])
    assert np.isfinite(arrays['pred_raw']).all()
    apply_manuscript_style(ROOT)
    args.output.mkdir(parents=True,exist_ok=True)
    for mode in ('raw','sg7_3'):
        plot_solutions(specs,arrays,args.output,mode)
        for local in (True,False):
            plot_label_input(specs,arrays,args.output,mode,local)
    plot_all_patterns(specs,metrics,args.output)
    metrics[metrics.kind.eq('native_reference_pair')].to_csv(args.output/'label_input_metrics.csv',index=False)
    print(args.output)


if __name__=='__main__':
    main()
