"""Paired experimental Raman spectra in powder and solution, using peptide v7 processing."""

import csv
from collections import defaultdict
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from publication.plotting.style import MAIN_PALETTE, apply_manuscript_style
from scripts.peptide.average_raman import weighted_average
from scripts.peptide.preprocess import process_spectrum
from scripts.plotting.plot_peptide_preprocessing import REFERENCE, load_parameters
from scripts.plotting.plot_peptide_raw_raman import ROOT, read_spectrum

ARCHIVE = ROOT / "液体拉曼2026.11.22(1).zip"
AUDIT = ROOT / "results/peptide_liquid_raman_20261122_audit/sample_audit.csv"
OUTPUT = ROOT / "publication/generated/peptide_powder_solution"
POWDER = {
    "20261117": ("peptide-upload-20261117/raman_averaged_v7", "sample_labels"),
    "historical_v7": ("peptide-raman-v7", "sequences"),
}


def load_pairs():
    grid, params = load_parameters(REFERENCE)
    with AUDIT.open() as stream:
        rows = {r["sample"]: r for r in csv.DictReader(stream) if r["powder_match"] == "True"}
    traces = defaultdict(list)
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            label, sep, _ = Path(member.filename).name.partition("-161.2mW-")
            if not sep:
                raise ValueError(f"Unrecognized acquisition name {member.filename}")
            if label in rows:
                x, y = read_spectrum(archive.read(member))
                traces[label].append(dict(x=x, y=y))

    pairs = {}
    for source, (folder, key) in POWDER.items():
        with np.load(ROOT / "datasets" / folder / "spectra_selected.npz") as data:
            np.testing.assert_allclose(grid, data["grid"], atol=.0002, rtol=0)
            labels = data[key].astype(str).tolist()
            for label, row in rows.items():
                if row["powder_source"] != source:
                    continue
                if labels.count(label) != 1 or len(traces[label]) != int(row["n"]):
                    raise ValueError(f"Unexpected pairing for {label}")
                i = labels.index(label)
                x, mean, *_ = weighted_average(traces[label], params.spike_threshold)
                liquid, lm, _, _ = process_spectrum(x, mean, grid, params, spikes_already_removed=True)
                powder, pm = data["spectra"][i], data["masks"][i]
                common = lm & pm
                a, b = liquid[common], powder[common]
                score = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                np.testing.assert_allclose(score, float(row["powder_cosine"]), atol=1e-5)
                pairs[label] = (np.where(pm, powder, np.nan), np.where(lm, liquid, np.nan), score)
    if pairs.keys() != rows.keys():
        raise ValueError("Paired spectra and audit labels differ")
    return grid, pairs


def draw_page(grid, pairs, labels):
    fig, axes = plt.subplots(len(labels), 2, squeeze=False, figsize=(11, 1.9 + 2.25 * len(labels)),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.085, right=.985, top=1-.96/fig.get_figheight(),
                        bottom=.72/fig.get_figheight(), wspace=.13, hspace=.47)
    for row, label in enumerate(labels):
        powder, liquid, score = pairs[label]
        for col, (limits, ticks) in enumerate([((400, 3200), [400, 1000, 1600, 2200, 2800, 3200]),
                                               ((600, 1800), [600, 900, 1200, 1500, 1800])]):
            ax = axes[row, col]
            ax.plot(grid, powder, color=MAIN_PALETTE["orange"], lw=1.35, label="Powder")
            ax.plot(grid, liquid, color=MAIN_PALETTE["blue"], lw=1.25, label="Solution")
            ax.set(xlim=limits, ylim=(-.035, 1.055), xticks=ticks, yticks=[0, .5, 1])
            ax.tick_params(labelsize=9, labelleft=col == 0)
            ax.spines[["right", "top"]].set_visible(False)
        axes[row, 0].set_title(label, loc="left", fontsize=12, fontweight="bold", pad=3)
        axes[row, 0].set_title(f"Cosine {score:.3f}", loc="right", fontsize=10, pad=3)
    for ax, title in zip(axes[0], ("Full measured window", "Fingerprint detail")):
        box = ax.get_position()
        fig.text((box.x0 + box.x1)/2, 1-.51/fig.get_figheight(), title,
                 ha="center", va="center", fontsize=12)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
               frameon=False, fontsize=11, bbox_to_anchor=(.5, 1.0))
    fig.supxlabel(r"Raman shift (cm$^{-1}$)", y=.014, fontsize=12)
    fig.supylabel("Normalized intensity", x=.012, fontsize=12)
    return fig


def main():
    apply_manuscript_style(ROOT)
    grid, pairs = load_pairs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tetras = sorted((s for s in pairs if len(s) == 4), key=lambda s: pairs[s][2])
    examples = [tetras[0], tetras[len(tetras)//2], tetras[-1]]
    fig = draw_page(grid, pairs, examples)
    fig.savefig(OUTPUT / "tetrapeptide_examples.png", dpi=180)
    plt.close(fig)
    ordered = sorted(pairs)
    with PdfPages(OUTPUT / "all_paired_raman.pdf") as pdf:
        for start in range(0, len(ordered), 3):
            fig = draw_page(grid, pairs, ordered[start:start+3])
            pdf.savefig(fig)
            plt.close(fig)
    print(f"{len(pairs)} paired samples. Preview: {examples}")


if __name__ == "__main__":
    main()
