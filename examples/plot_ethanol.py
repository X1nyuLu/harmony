"""Plot the bundled ethanol spectra with NumPy and Matplotlib.

Run `python examples/plot_ethanol.py` to rebuild ethanol.png. The CSV is the
five-column output of predict_smiles.py for CCO (neat liquid, seed 624).
Predictions already include cubic Savitzky–Golay smoothing over 14 points.
All four traces are plotted as exported, without any additional processing.
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def main():
    csv = Path(__file__).with_name("ethanol.csv")
    data = np.genfromtxt(csv, delimiter=",", names=True)
    x = data["wavenumber_cm1"]
    ink, muted, teal = "#102D43", "#566C7E", "#007D78"
    fig = Figure(figsize=(11, 5.7), facecolor="white")
    axes = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=0.097, right=0.968, top=0.821, bottom=0.142, hspace=0.2)
    fig.text(0.048, 0.917, "Ethanol", color=ink, size=22, weight="bold", va="center")
    fig.text(0.183, 0.914, "Neat liquid", color=muted, size=14, va="center")

    for ax, channel in zip(axes, ("IR", "Raman")):
        theory = data[f"theory_{channel.lower()}"]
        predicted = data[f"predicted_{channel.lower()}_condition_1"]
        ax.fill_between(x, predicted, 0, color=teal, alpha=0.12, lw=0)
        ax.plot(x, theory, color=muted, lw=1.5, ls=(0, (3, 1.5)), label="Harmonic input")
        ax.plot(x, predicted, color=teal, lw=2.15, label="HarmoNet prediction")
        ax.text(0.015, 0.91, channel, transform=ax.transAxes, color=ink,
                size=15, weight="bold", va="top")
        ax.set_xlim(400, 4000)
        ax.set_ylim(0, 1.07)
        ax.set_yticks([0, 0.5, 1], labels=["0", "0.5", "1"])
        ax.tick_params(colors=muted, length=0, labelsize=11, pad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B4C6D0")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E9EE", lw=0.8)

    axes[0].legend(loc="center right", bbox_to_anchor=(0.98, 0.914),
                   bbox_transform=fig.transFigure, ncol=2, frameon=False,
                   fontsize=12, labelcolor=ink, columnspacing=1.6)
    axes[1].set_xticks(np.arange(400, 4001, 400))
    axes[1].set_xlabel("Wavenumber (cm⁻¹)", size=13, color=ink, labelpad=11)
    fig.text(0.026, 0.48, "Relative intensity", color=ink, rotation=90,
             size=13, va="center", ha="center")
    fig.savefig(csv.with_suffix(".png"), dpi=180)


if __name__ == "__main__":
    main()
