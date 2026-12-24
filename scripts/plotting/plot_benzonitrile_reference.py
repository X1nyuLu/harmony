"""Fixed benzonitrile inputs: gas/water/CCl4 and SG peak sensitivity.

References are author-specified approximate literature positions, not new targets.
Even-window SciPy SG values are positioned at half-grid centers in the interior.
Primary panel uses local peak normalization for shape comparison; companions
retain full-spectrum normalization. Original inference artifacts stay read-only.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scipy
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE

SOURCE = ROOT / 'results/benzonitrile_metadata_sweep'
OUTPUT = ROOT / 'publication/generated/metadata_cases/benzonitrile_sweep'
CONDITIONS = {
    'water': dict(label='Water', color=MAIN_PALETTE['blue'], reference=2235.5),
    'ccl4': dict(label=r'CCl$_4$', color=MAIN_PALETTE['green'], reference=2232.3),
    'gas': dict(label='Gas', color=MAIN_PALETTE['gray'], reference=None),
}
MODES = {'raw': None, 'SG(7,3)': 7, 'SG(14,3)': 14}
PRIMARY_MODE = 'SG(14,3)'
LOCAL_WINDOW = (2170, 2280)


def peak_position(x, y):
    indices = np.flatnonzero((x >= 2170) & (x <= 2280))
    j = indices[np.argmax(y[indices])]
    assert indices[0] < j < indices[-1], 'Peak reached search boundary'
    a, b, _ = np.polyfit(x[j-1:j+2] - x[j], y[j-1:j+2], 2)
    assert a < 0
    return float(x[j] - b / (2*a))


def load_inputs():
    specs = json.loads((SOURCE / 'conditions.json').read_text())
    source_metrics = pd.read_csv(SOURCE / 'metrics.csv')
    gas_reference = source_metrics[
        source_metrics.kind.eq('native_reference_pair')
        & source_metrics.reference_record.eq(342)
        & source_metrics.input_type.eq('harmonic')
        & source_metrics.postprocessing.eq('raw')]
    assert len(gas_reference) == 1
    CONDITIONS['gas']['reference'] = float(gas_reference.iloc[0].exp_peak_quadratic_cm1)
    with np.load(SOURCE / 'spectra.npz') as data:
        wave, raw = data['wavenumber'].copy(), data['pred_raw'].copy()
        saved_sg = data['pred_sg7_3'].copy()
    selected = {}
    for name in CONDITIONS:
        if name == 'gas':
            rows = [s for s in specs if s['kind'] == 'observed_training_pattern'
                    and s['sample_phase'] == 'gas' and s['preparation'] == 'gas_cell'
                    and s['matrix_high'] == s['matrix_low'] == 'none']
        else:
            rows = [s for s in specs if s['kind'] == 'controlled_solution'
                    and s['sample_phase'] == 'liquid'
                    and s['matrix_high'] == s['matrix_low'] == name]
        assert len(rows) == 1
        selected[name] = rows[0]
    curves, metrics = {}, []
    spacing = float(wave[1] - wave[0])
    # Check the even-window evaluation location against a linear signal.
    np.testing.assert_allclose(savgol_filter(wave, 14, 3)[7:-7],
                               wave[7:-7] + spacing / 2, atol=1e-7)
    for mode, window in MODES.items():
        x = wave.copy()
        if window is not None and window % 2 == 0:
            x[window//2:-window//2] += spacing / 2
        curves[mode] = {}
        for name, spec in selected.items():
            y = raw[spec['run_id']].astype(float)
            assert np.isfinite(y).all()
            if window is not None:
                y = np.maximum(savgol_filter(y, window, 3, mode='interp'), 0)
            if window == 7:
                np.testing.assert_allclose(y, saved_sg[spec['run_id']], atol=1e-7)
            peak = peak_position(x, y)
            ref = CONDITIONS[name]['reference']
            metrics.append(dict(condition=name, postprocessing=mode,
                                run_id=spec['run_id'], peak_cm1=peak,
                                reference_cm1=ref,
                                prediction_minus_reference_cm1=None if ref is None else peak-ref,
                                interior_coordinate_offset_cm1=spacing/2 if window == 14 else 0))
            curves[mode][name] = (x, y / max(float(y.max()), 1e-12))
    return curves, pd.DataFrame(metrics), selected


def plot_panel(ax, curves, title):
    for name, config in CONDITIONS.items():
        x, y = curves[name]
        ax.plot(x, y, color=config['color'], lw=2, label=config['label'])
        if config['reference'] is not None:
            ax.axvline(config['reference'], color=config['color'], ls='--', lw=1.3, alpha=.85)
    ax.set(xlim=(2190, 2270), ylim=(0, 1.14), title=title,
           xlabel=r'Wavenumber (cm$^{-1}$)', ylabel='Full-spectrum normalized intensity')
    ax.text(2232.3-1.5, 1.02, r'CCl$_4$ ref. 2232.3', color=CONDITIONS['ccl4']['color'],
            ha='right', fontsize=10)
    ax.text(2235.5+1.5, 1.02, 'Water ref. 2235.5', color=CONDITIONS['water']['color'],
            ha='left', fontsize=10)
    ax.spines[['right', 'top']].set_visible(False)


def plot_reference_comparison(metrics):
    """Peak positions only; gas reference is local record 342, not literature."""
    fig, positions = plt.subplots(figsize=(6.6, 5.0))
    fig.subplots_adjust(left=.15, right=.97, bottom=.28, top=.87)
    rows = metrics[metrics.postprocessing.eq(PRIMARY_MODE)].set_index('condition')
    for i, (name, config) in enumerate(CONDITIONS.items()):
        color, reference = config['color'], config['reference']
        peak = rows.loc[name, 'peak_cm1']
        positions.scatter(peak, i, color=color, s=65, zorder=4)
        positions.annotate(f'{peak:.1f}', (peak, i), xytext=(0, -19),
                           textcoords='offset points', ha='center', fontsize=11, color=color)
        if reference is not None:
            positions.plot([peak, reference], [i, i], color=color, lw=1.5)
            positions.scatter(reference, i, facecolors='white', edgecolors=color,
                              marker='D', s=65, lw=1.6, zorder=5)
            positions.annotate(f'{reference:.1f}', (reference, i), xytext=(0, 12),
                               textcoords='offset points', ha='center', fontsize=11, color=color)
    positions.set(xlim=(2228, 2237), ylim=(2.65, -.65),
                  xlabel=r'C≡N peak position (cm$^{-1}$)')
    positions.set_yticks(range(3), [c['label'] for c in CONDITIONS.values()])
    positions.set_xticks([2229, 2232, 2235])
    positions.grid(axis='x', alpha=.18)
    positions.spines[['right', 'top']].set_visible(False)
    positions.legend([Line2D([], [], marker='o', color='0.4', ls=''),
                      Line2D([], [], marker='D', color='0.4', mfc='white', ls='')],
                     [f'HARMONY {PRIMARY_MODE}', 'Reference'],
                     loc='upper center', bbox_to_anchor=(.5, 1.18),
                     ncol=2, frameon=False, fontsize=10, handletextpad=.4, columnspacing=1)
    shift = rows.loc['water', 'peak_cm1'] - rows.loc['ccl4', 'peak_cm1']
    positions.text(.5, -.27, r'Water − CCl$_4$: prediction '
                   f'+{shift:.1f}; reference +3.2 '+r'cm$^{-1}$',
                   transform=positions.transAxes, ha='center', fontsize=10)
    fig.text(.5, .025, 'References: water/CCl4, approximate literature values;\n'
             'gas, local experimental record 342 (training set).\n'
             r'SG(14,3), half-grid corrected; grid spacing 3.52 cm$^{-1}$.',
             ha='center', fontsize=9)
    fig.savefig(OUTPUT / 'benzonitrile_reference_sg14_3.png', dpi=200,
                bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def main():
    apply_manuscript_style(ROOT)
    curves, metrics, selected = load_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_reference_comparison(metrics)
    for modes, filename in [(['SG(14,3)'], 'benzonitrile_reference_sg14_3_full_normalized'),
                            (list(MODES), 'benzonitrile_reference_sg_comparison')]:
        fig, axes = plt.subplots(1, len(modes), figsize=(7.2*len(modes), 4.8), squeeze=False)
        fig.subplots_adjust(left=.10 if len(modes)==1 else .045,
                            right=.985, bottom=.18, top=.78, wspace=.24)
        for ax, mode in zip(axes[0], modes):
            plot_panel(ax, curves[mode], mode)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        handles.append(Line2D([], [], color='0.4', ls='--'))
        labels.append('Reference peak')
        fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False)
        fig.text(.5, .025, 'Fixed graph + harmonic; liquid solution metadata for water/CCl4. References fixed by author.',
                 ha='center', fontsize=9)
        fig.savefig(OUTPUT / f'{filename}.png', dpi=200, bbox_inches='tight', pad_inches=.06)
        plt.close(fig)
    raw = metrics[metrics.postprocessing == 'raw'].set_index('condition').peak_cm1
    metrics['peak_shift_from_raw_cm1'] = metrics.apply(lambda row: row.peak_cm1-raw[row.condition], axis=1)
    metrics.to_csv(OUTPUT / 'benzonitrile_reference_sg_metrics.csv', index=False)
    summary = dict(source=str(SOURCE), scipy_version=scipy.__version__, conditions=selected,
                   primary_postprocessing='SG(14,3)',
                   normalization={'primary_panel': 'peak positions only; no intensity axis',
                                  'companion_panels': 'nonnegative, full-spectrum maximum per curve'},
                   even_window='SciPy interior SG(14,3) evaluated at x+half grid spacing; coordinates corrected',
                   reference_origin={'water': 'author-specified approximate literature value 2235.5',
                                     'ccl4': 'author-specified approximate literature value 2232.3',
                                     'gas': 'native experimental record 342 in training split; quadratic peak, unsmoothed target'},
                   model_changed=False, new_inference=False,
                   water_minus_ccl4_cm1={mode: float(group.set_index('condition').loc['water','peak_cm1']-
                                                    group.set_index('condition').loc['ccl4','peak_cm1'])
                                        for mode, group in metrics.groupby('postprocessing')})
    (OUTPUT / 'benzonitrile_reference_sg_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(metrics.to_string(index=False))
    print(json.dumps(summary['water_minus_ccl4_cm1'], indent=2))


if __name__ == '__main__':
    main()
