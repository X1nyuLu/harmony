"""Fig. 6 preview: spectral similarity (E) and order discrimination (F).

Use all reciprocal dipeptides measured in both phases, with out-of-fold
SG(14,3) predictions and a shared measured mask for each pair and phase.
"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from publication.plotting.style import (
    BASELINE_COLOR, GRAPH_COLOR, GRID_COLOR, HARMONET_COLOR, IR_COLOR,
    add_panel_label, apply_main_figure_style, create_panel_grid,
)

ROOT = Path(__file__).resolve().parents[2]
RUN = "peptide-raman-powder-solution-cv5-v1"
DATA = ROOT / "datasets" / RUN
RESULTS = ROOT / "results" / RUN
OUTPUT = ROOT / "publication/generated/peptide_sequencing_abcd"
PHASES = {"solid": "Powder", "liquid": "Solution"}


def load_dipeptides():
    records = json.loads((DATA / "records.json").read_text())
    folds = json.loads((DATA / "folds.json").read_text())
    spectra = {}
    for fold, split in enumerate(folds):
        with np.load(RESULTS / f"fold{fold}/test_sg14.npz") as saved:
            post = json.loads(saved["postprocessing"].item())
            if (post["sg_window"], post["sg_order"]) != (14, 3):
                raise ValueError(f"Unexpected postprocessing in fold {fold}")
            for row, index in enumerate(saved["sample_index"].ravel()):
                record = records[split["test"][index]]
                sequence = record["sequence"]
                if len(sequence) != 2:
                    continue
                key = sequence, record["sample_phase"]
                if key in spectra:
                    raise ValueError(f"Duplicate measurement: {key}")
                spectra[key] = (fold, saved["target"][row], saved["pred"][row], saved["mask"][row])
    if len(spectra) != 38:
        raise ValueError("Expected all 38 held-out dipeptide measurements")
    return spectra


def compare_reversals(spectra):
    rows = []
    for first in sorted({s for s, phase in spectra if s < s[::-1]}):
        second = first[::-1]
        if not all((s, phase) in spectra for s in (first, second) for phase in PHASES):
            continue
        for phase, label in PHASES.items():
            fold, a, pred_a, mask_a = spectra[first, phase]
            other_fold, b, pred_b, mask_b = spectra[second, phase]
            mask = mask_a & mask_b
            if fold != other_fold or not mask.any():
                raise ValueError(f"Unmatched comparison: {first}, {second}, {phase}")
            curves = np.stack([a, b, pred_a, pred_b])[:, mask].astype(float).clip(min=0)
            curves -= curves.min(axis=1, keepdims=True)
            norms = np.linalg.norm(curves, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError(f"Invalid spectra for {first}/{second} ({phase})")
            curves /= norms
            scores = curves @ curves.T
            rows.append(dict(first=first, second=second, condition=label, fold=fold,
                             points=mask.sum(), experimental=scores[0, 1], predicted=scores[2, 3],
                             first_matching=scores[0, 2], first_reversed=scores[0, 3],
                             second_matching=scores[1, 3], second_reversed=scores[1, 2],
                             first_margin=scores[0, 2] - scores[0, 3],
                             second_margin=scores[1, 3] - scores[1, 2]))
    return rows


def plot_similarity(ax, rows):
    y = np.arange(len(rows))
    ax.hlines(y, [r["experimental"] for r in rows], [r["predicted"] for r in rows],
              color=GRID_COLOR, linewidth=3)
    for key, name, marker, color in (
        ("experimental", "Exp.", "o", BASELINE_COLOR),
        ("predicted", "HarmoNet", "s", HARMONET_COLOR),
    ):
        ax.plot([r[key] for r in rows], y, marker, color=color, ms=10, label=name)
    ax.legend(frameon=False, loc="upper right", ncol=2, handletextpad=.2, columnspacing=.8)
    ax.set(xlim=(.835, 1.005), xticks=[.85, .90, .95, 1.00],
           xlabel="Spectral cosine for reversed sequences")
    ax.set_yticks(y, [f"{r['first']}/{r['second']}   {r['condition']}" for r in rows])


def plot_margins(ax, rows, sizes):
    ax.axvline(0, color=BASELINE_COLOR, linewidth=1.3, linestyle="--")
    for i, row in enumerate(rows):
        for key, offset in (("first", -.125), ("second", .125)):
            value = row[key + "_margin"]
            color = IR_COLOR if value < 0 else GRAPH_COLOR
            other = "second" if key == "first" else "first"
            right = value > row[other + "_margin"] or (value == row[other + "_margin"] and key == "first")
            ax.plot(value, i + offset, "o", ms=9, color=color)
            ax.annotate(row[key], (value, i + offset), xytext=(9 if right else -9, 0),
                        textcoords="offset points", ha="left" if right else "right",
                        va="center", fontsize=sizes["tick"])
    ax.text(-.0075, -1, "Reverse favored", ha="center", va="center", color=IR_COLOR)
    ax.text(.005, -1, "True favored", ha="center", va="center", color=GRAPH_COLOR)
    ax.set(xlim=(-.0168, .009), xticks=[-.015, -.010, -.005, 0, .005],
           xlabel="Cosine difference (true − reverse)", yticks=[])


def main():
    rows = compare_reversals(load_dipeptides())
    sizes = apply_main_figure_style(ROOT)
    fig, grid = create_panel_grid(1, 2, row_heights=[4.65])
    grid.update(wspace=.15)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    for ax, letter in zip(axes, "EF"):
        ax.set_ylim(len(rows) - .35, -1.6)
        ax.tick_params(axis="y", length=0, pad=8)
        for y in np.arange(1.5, len(rows)-1, 2):
            ax.axhline(y, color=GRID_COLOR, lw=1)
        add_panel_label(ax, letter, inside=True)
    plot_similarity(axes[0], rows)
    plot_margins(axes[1], rows, sizes)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "reversal_preview.png", bbox_inches="tight", pad_inches=.08, dpi=150)
    plt.close(fig)
    with (OUTPUT / "reversal_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
