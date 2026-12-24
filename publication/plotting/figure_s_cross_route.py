"""Supplementary Fig. S4: fixed-checkpoint cross-route robustness for IR/Raman.

Rows identify HarmoNet training inputs; columns identify inference inputs.
Cell colors identify matched routes only, never the magnitude of cosine.
"""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.patches import Rectangle

sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE, TEXT_COLOR

SOURCE = ROOT / "publication/generated/direct_harmonic/cross_route_means_sg14.csv"
OUT = ROOT / "publication/generated/supplement"
ROUTES = ["dft", "grad", "direct"]
ROUTE_LABELS = ["DFT", "Grad-EqV3", "Direct-EqV3"]
HIGHLIGHT_COLOR = MAIN_PALETTE["blue"]
FIGSIZE = (10.6, 4.8)


def load_matrices():
    frame = pd.read_csv(SOURCE)
    matrices = {}
    for task in ("exp_ir", "exp_raman"):
        subset = frame[frame.task == task]
        expected = {(train, test) for train in ROUTES for test in ROUTES}
        if len(subset) != 9 or set(zip(subset.train, subset.test)) != expected:
            raise ValueError(f"Incomplete or duplicate cross-route cells: {task}")
        matrix = subset.pivot(index="train", columns="test", values="mean_cosine")
        matrix = matrix.loc[ROUTES, ROUTES].to_numpy()
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite cross-route means: {task}")
        matrices[task] = matrix
    return matrices


def plot_matrix(ax, matrix, letter, modality):
    cmap = ListedColormap(["white", to_rgba(HIGHLIGHT_COLOR, alpha=.16)])
    ax.imshow(np.eye(3), cmap=cmap, vmin=0, vmax=1, aspect="equal")
    for row in range(3):
        matched = matrix[row, row]
        for col in range(3):
            label = f"{matrix[row, col]:.3f}"
            if row != col:
                label += f"\n({matrix[row, col] - matched:+.4f})"
            ax.text(col, row, label, ha="center", va="center", fontsize=11,
                    color=TEXT_COLOR, fontweight="bold" if row == col else "normal")
        ax.add_patch(Rectangle((row - .5, row - .5), 1, 1, fill=False,
                               edgecolor=HIGHLIGHT_COLOR, linewidth=1.5))
    ax.add_patch(Rectangle((-.5, -.5), 3, 3, fill=False,
                           edgecolor=TEXT_COLOR, linewidth=1.0, zorder=4, clip_on=False))
    ax.set(xticks=range(3), xticklabels=ROUTE_LABELS,
           yticks=range(3), yticklabels=ROUTE_LABELS,
           xlabel="Harmonic input at inference", ylabel="HarmoNet training input",
           xlim=(-.5, 2.5), ylim=(2.5, -.92))
    ax.tick_params(axis="both", length=0, labelsize=10)
    ax.set_xlabel(ax.get_xlabel(), fontsize=11, labelpad=8)
    ax.set_ylabel(ax.get_ylabel(), fontsize=11, labelpad=8)
    ax.text(.02, .985, letter, transform=ax.transAxes, ha="left", va="top", fontsize=16)
    ax.text(.5, .985, modality, transform=ax.transAxes, ha="center", va="top", fontsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    apply_manuscript_style(ROOT)
    matrices = load_matrices()
    fig = plt.figure(figsize=FIGSIZE)
    grid = fig.add_gridspec(1, 2, left=.13, right=.99, bottom=.17, top=.98, wspace=.48)
    for index, (task, letter, modality) in enumerate([
            ("exp_ir", "A", "IR"), ("exp_raman", "B", "Raman")]):
        plot_matrix(fig.add_subplot(grid[0, index]), matrices[task], letter, modality)
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "supp_cross_route_progressive.png"
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
