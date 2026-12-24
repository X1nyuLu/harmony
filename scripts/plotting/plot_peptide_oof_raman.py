"""Plot all held-out powder and solution Raman predictions from the mixed five-fold run."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from publication.plotting.style import EXPERIMENT_COLOR, HARMONET_COLOR, apply_manuscript_style

ROOT = Path(__file__).resolve().parents[2]
NAME = "peptide-raman-powder-solution-cv5-v1"
DATA = ROOT / "datasets" / NAME
RESULT = ROOT / "results" / NAME
FIGURES = ROOT / "publication/generated" / NAME


def load_predictions():
    records = json.loads((DATA / "records.json").read_text())
    folds = json.loads((DATA / "folds.json").read_text())
    with (RESULT / "out_of_fold.csv").open() as f:
        scores = {(int(r["fold"]), r["sequence"], r["sample_phase"]): float(r["cosine"])
                  for r in csv.DictReader(f)}
    spectra = {}
    for fold, splits in enumerate(folds):
        grid = np.load(DATA.with_name(f"{NAME}-fold{fold}") / "grid.npy")
        with np.load(RESULT / f"fold{fold}/test_sg14.npz") as payload:
            for row, idx in enumerate(payload["sample_index"]):
                r = records[splits["test"][int(idx)]]
                seq, phase = r["sequence"], r["sample_phase"]
                valid = payload["mask"][row] & (grid >= 400) & (grid <= 3200)
                curves = [np.where(valid, payload[field][row], np.nan)
                          for field in ("target", "pred")]
                if (seq, phase) in spectra or not np.isfinite(np.asarray(curves)[:, valid]).all():
                    raise ValueError(f"Invalid prediction: {seq} {phase}")
                spectra[seq, phase] = (*curves, scores[fold, seq, phase], fold)
    if len(scores) != len(spectra):
        raise ValueError("Predictions and score table differ")
    return grid, spectra


def page(grid, spectra, rows, heading, ymax):
    fig, axes = plt.subplots(len(rows), 2, squeeze=False, figsize=(10.8, 1.55 + 1.95 * len(rows)))
    fig.subplots_adjust(left=.08, right=.98, bottom=.6/fig.get_figheight(),
                        top=1-.84/fig.get_figheight(), wspace=.13, hspace=.52)
    fig.text(.08, .985, heading, va="top", fontsize=13, weight="bold")
    fig.legend([Patch(color=EXPERIMENT_COLOR), Line2D([], [], color=HARMONET_COLOR)],
               ["Experiment", "HarmoNet"], loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(.985, .999), fontsize=10)
    for row, keys in enumerate(rows):
        for col, key in enumerate(keys):
            ax = axes[row, col]
            if key is None:
                ax.set_visible(False)
                continue
            seq, phase = key
            target, pred, score, fold = spectra[key]
            ax.fill_between(grid, 0, target, color=EXPERIMENT_COLOR, lw=0)
            ax.plot(grid, pred, color=HARMONET_COLOR, lw=1.15)
            condition = "Powder" if phase == "solid" else "Solution"
            ax.set_title(f"{seq}   {condition}", loc="left", fontsize=10.5, weight="bold")
            ax.set_title(f"Fold {fold}   cosine {score:.3f}", loc="right", fontsize=9)
            ax.set(xlim=(400, 3200), ylim=(-.035, ymax), xticks=[400, 1000, 1600, 2200, 2800, 3200],
                   yticks=[0, .5, 1])
            ax.tick_params(labelsize=8.5, labelleft=col == 0)
    fig.supxlabel(r"Raman shift (cm$^{-1}$)", fontsize=11, y=.018)
    fig.supylabel("Normalized intensity", fontsize=11, x=.015)
    return fig


def main():
    apply_manuscript_style(ROOT)
    grid, spectra = load_predictions()
    ymax = max(np.nanmax(v[:2]) for v in spectra.values()) * 1.04
    pairs = sorted(seq for seq, phase in spectra if phase == "liquid")
    paired_rows = [[(seq, "solid"), (seq, "liquid")] for seq in pairs]
    only = sorted(key for key in spectra if key[0] not in pairs)
    powder_rows = [[only[i], only[i+1] if i+1 < len(only) else None] for i in range(0, len(only), 2)]
    FIGURES.mkdir(parents=True, exist_ok=True)
    drawn = []
    with PdfPages(FIGURES / "all_test_predictions.pdf") as pdf:
        for heading, rows in [("Paired powder and solution Raman spectra", paired_rows),
                              ("Additional powder Raman spectra", powder_rows)]:
            for idx in np.array_split(np.arange(len(rows)), (len(rows)+3)//4):
                subset = [rows[i] for i in idx]
                fig = page(grid, spectra, subset, heading, ymax)
                pdf.savefig(fig)
                plt.close(fig)
                drawn.extend(k for row in subset for k in row if k is not None)
    if len(drawn) != len(spectra) or set(drawn) != set(spectra):
        raise ValueError("Incomplete PDF coverage")
    ranked = sorted(paired_rows, key=lambda row: np.mean([spectra[k][2] for k in row]))
    chosen = [ranked[i] for i in (0, len(ranked)//2, -1)]
    fig = page(grid, spectra, chosen, "Paired examples by mean cosine (lowest, median, highest)", ymax)
    fig.savefig(FIGURES / "paired_preview.png", dpi=190)
    plt.close(fig)
    print(f"Plotted {len(drawn)} spectra. Preview: {[r[0][0] for r in chosen]}")


if __name__ == "__main__":
    main()
