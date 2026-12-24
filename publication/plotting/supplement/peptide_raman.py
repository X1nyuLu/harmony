"""Figure S5. Paired out-of-fold examples at the median for each peptide length."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from publication.plotting.peptide_cv import DATA, DISPLAY_RANGE, ROOT, describe, read_spectra
from publication.plotting.style import HARMONET_COLOR, MUTED_COLOR, TEXT_COLOR, apply_main_figure_style

OUTPUT = ROOT / "publication/generated/peptide_cv5"
PHASES = {"solid": "Powder", "liquid": "Aqueous solution"}


def select_pairs(cases):
    """Rank sequences by the mean of their powder and solution cosines."""
    pairs = []
    for length, count in ((2, 13), (3, 11), (4, 13)):
        scores = sorted((np.mean([cases[seq, ph]["cosine"] for ph in PHASES]), seq)
                        for seq, phase in cases if phase == "liquid" and len(seq) == length)
        if len(scores) != count:
            raise ValueError(f"Expected {count} paired {length}-mers")
        _, seq = scores[count // 2]
        pairs.append([cases[seq, phase] for phase in PHASES])
    return pairs


def draw_spectrum(ax, case):
    mask = case["mask"]
    x = case["grid"]
    measured = case["experiment"]
    predicted = case["prediction"]
    ax.fill_between(x, 0, np.where(mask, measured / measured[mask].max(), np.nan),
                    color=MUTED_COLOR, alpha=.35, lw=0, label="Exp.")
    ax.plot(x, np.where(mask, predicted / predicted[mask].max(), np.nan),
            color=HARMONET_COLOR, lw=1.15, label="HARMONY")
    ax.text(.025, .95, case["sequence"], ha="left", va="top", weight="bold",
            transform=ax.transAxes, color=TEXT_COLOR, fontsize=12)
    ax.text(.975, .95, f"Cosine {case['cosine']:.3f}", ha="right", va="top",
            transform=ax.transAxes, color=TEXT_COLOR, fontsize=10.5)
    ax.set(xlim=DISPLAY_RANGE, ylim=(0, 1.28), xticks=[400, 1000, 2000, 3000],
           yticks=[0, .5, 1])
    ax.tick_params(labelsize=10, length=3, width=.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(.9)


def create_figure(pairs):
    fig, axes = plt.subplots(3, 2, figsize=(9, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.087, right=.99, bottom=.099, top=.874, wspace=.08, hspace=.13)
    for row, pair in zip(axes, pairs):
        for ax, case in zip(row, pair):
            draw_spectrum(ax, case)
    for ax, label in zip(axes[0], PHASES.values()):
        ax.set_title(label, fontsize=13, pad=7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               ncol=2, frameon=False, fontsize=12)
    fig.supylabel("Normalized Raman intensity", x=.008, fontsize=12)
    fig.supxlabel("Wavenumber (cm$^{-1}$)", y=.014, fontsize=12)
    return fig


def export_splits():
    """Keep the source index so the fold allocation can be audited without LMDB."""
    records = json.loads((DATA / "records.json").read_text())
    folds = json.loads((DATA / "folds.json").read_text())
    with (OUTPUT / "split.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["record_index", "sequence", "phase", *[f"fold_{i}" for i in range(5)]])
        for i, record in enumerate(records):
            roles = []
            for split in folds:
                role, = [key for key, indices in split.items() if i in indices]
                roles.append(role)
            writer.writerow([i, record["sequence"], record["sample_phase"], *roles])


def main():
    apply_main_figure_style(ROOT)
    cases, audit = read_spectra()
    pairs = select_pairs(cases)
    fig = create_figure(pairs)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    export_splits()
    fig.savefig(OUTPUT / "paired_spectra.png", dpi=350, facecolor="white")
    plt.close(fig)
    audit.update(selection="Median paired mean cosine within each length",
                 examples=[describe(case) for pair in pairs for case in pair])
    (OUTPUT / "paired_spectra.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
