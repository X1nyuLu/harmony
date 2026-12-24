"""IR/Raman region-wise molecule-paired ablation gains and pointwise 95% CIs."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE
from scripts.evaluation.regional_ablation import REGIONS, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'results/regional_ablation_sg14_3_v1')
    parser.add_argument('--separate-modalities', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'publication/generated/regional_ablation')
    args = parser.parse_args()
    manifest = json.loads((args.input/'manifest.json').read_text())
    if manifest['smoke_only']:
        raise ValueError('Smoke subset cannot be used for publication plot')
    records = pd.read_csv(args.input/'per_record_regions.csv')
    # Pool records before molecule-level aggregation and bootstrap. Repeated
    # conditions and both modalities of one molecule stay in the same cluster.
    if not args.separate_modalities:
        records['modality'] = 'combined'
    data = summarize(records, argparse.Namespace(
        bootstrap=manifest['bootstrap'], seed=manifest['seed']))
    apply_manuscript_style(ROOT)
    args.output.mkdir(parents=True, exist_ok=True)
    labels = [f'{lo}–{hi}' for lo, hi in REGIONS]
    for metric in ('mse', 'shape_mse', 'cosine'):
        modalities = ('ir', 'raman') if args.separate_modalities else ('combined',)
        fig, axes = plt.subplots(1, len(modalities), figsize=(12 if args.separate_modalities else 8, 4.8),
                                 squeeze=False, sharey=True)
        axes = axes[0]
        fig.subplots_adjust(left=.13, right=.98, bottom=.25, top=.82)
        for ax, modality in zip(axes, modalities):
            for branch, offset, color in zip(('graph', 'harmonic', 'metadata'),
                                             (-.24, 0, .24), ('blue', 'green', 'gray')):
                rows = data[(data.modality==modality) & (data.information==branch)
                            & (data.metric==metric)].set_index('region').loc[[s.replace('–','-') for s in labels]]
                x = np.arange(5)+offset
                y = rows.mean_gain.to_numpy()
                if metric == 'cosine':
                    low, high = rows.ci95_low.to_numpy(), rows.ci95_high.to_numpy()
                    ax.bar(x, y, width=.22, color=MAIN_PALETTE[color],
                           label=f'w/o {branch}', zorder=3)
                    ax.vlines(x, low, high, color='0.25', lw=1, zorder=4)
                    ax.hlines(low, x-.045, x+.045, color='0.25', lw=1, zorder=4)
                    ax.hlines(high, x-.045, x+.045, color='0.25', lw=1, zorder=4)
                else:
                    ax.vlines(x, rows.ci95_low, rows.ci95_high, color=MAIN_PALETTE[color], lw=1.5)
                    ax.plot(x, y, 'o', color=MAIN_PALETTE[color], label=branch.capitalize(), ms=5)
            ax.axhline(0, color='0.5', lw=.8, ls='--')
            ax.set_xticks(range(5), labels, rotation=25, ha='right')
            ax.set_xlabel(r'Wavenumber region (cm$^{-1}$)')
            ax.set_ylabel('MSE reduction (ablated − full)' if metric!='cosine'
                          else 'Cosine loss')
            if metric == 'cosine':
                ax.ticklabel_format(axis='y', style='plain', useOffset=False)
                ax.set_ylim(-.03, .105)
                ax.set_yticks([-.02, 0, .02, .04, .06, .08, .10])
            else:
                ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
            ax.spines[['right','top']].set_visible(False)
            ax.text(.02, .96, {'ir':'IR', 'raman':'Raman', 'combined':'IR + Raman'}[modality],
                    transform=ax.transAxes, va='top', fontsize=14)
            ax.margins(y=.20)
        fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False)
        direction = ('Cosine loss = full − ablated; positive values indicate performance loss' if metric == 'cosine'
                     else 'Positive = benefit from including the information')
        fig.text(.5, .025, direction+'.\n'
                 'Equal molecule weights within each panel; pointwise 95% bootstrap CIs.\n'
                 f'Prediction SG({manifest.get("sg_window", 0)},{manifest.get("sg_order", 3)}); graph removal also removes its fusion module.',
                 ha='center', fontsize=8)
        fig.savefig(args.output/f'regional_ablation_{metric}.png', dpi=200, bbox_inches='tight', pad_inches=.06)
        plt.close(fig)
    data.to_csv(args.output/'regional_ablation_summary.csv', index=False)
    displayed = data[data.metric.eq('cosine')].copy()
    displayed['cosine_loss'] = displayed.mean_gain
    displayed['loss_ci95_low'] = displayed.ci95_low
    displayed['loss_ci95_high'] = displayed.ci95_high
    displayed.to_csv(args.output/'regional_ablation_cosine_display.csv', index=False)
    manifest['cosine_display'] = 'Grouped bars: full minus ablated'
    manifest['plot_aggregation'] = ('IR/Raman records pooled; eligible records averaged within '
        'molecule and region, then equal molecule weights; bootstrap whole molecules. '
        'Not a 50:50 modality average; IR-rich cohort dominates.')
    if args.separate_modalities:
        manifest['plot_aggregation'] = 'Separate modalities; records averaged within molecule then equal molecule weights'
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
