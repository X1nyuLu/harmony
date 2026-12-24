#!/usr/bin/env python3
"""Difference-view implementation for :mod:`scripts.conformers.visualize`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def peak_normalize(array):
    array = np.asarray(array, dtype=np.float64)
    return array / np.maximum(array.max(axis=-1, keepdims=True), 1e-12)


def cosine_matrix(array):
    array = np.asarray(array, dtype=np.float64)
    array = array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)
    return array @ array.T


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    data = np.load(args.npz)
    x = data["wavenumber"]
    n = len(data["relative_energy"])
    colors = plt.cm.viridis(np.linspace(0.08, 0.88, n))
    labels = [f"C{i + 1}  ΔE={energy:.3f} eV"
              for i, energy in enumerate(data["relative_energy"])]

    figure, axes = plt.subplots(3, 2, figsize=(15, 13),
                                gridspec_kw={"height_ratios": [1.2, 1.0, 0.9]})

    for column, (key, title) in enumerate([
        ("ir_spectrum", "IR"),
        ("raman_spectrum", "Raman"),
    ]):
        spectra = peak_normalize(data[key])
        for index, (spectrum, color, label) in enumerate(zip(spectra, colors, labels)):
            axes[0, column].plot(x, spectrum, color=color, lw=1.55,
                                 alpha=0.88, label=label)
            if index:
                axes[1, column].plot(x, spectrum - spectra[0], color=color,
                                     lw=1.35, label=f"C{index + 1} − C1")

        axes[0, column].set_title(f"Conformer-resolved {title}", fontsize=16)
        axes[0, column].set_ylabel("Normalized intensity", fontsize=12)
        axes[0, column].legend(frameon=False, fontsize=9, ncol=2)
        axes[0, column].grid(alpha=0.16)
        axes[0, column].set_ylim(-0.02, 1.04)
        axes[0, column].set_xlim(400, 4000)

        axes[1, column].axhline(0, color="black", lw=0.8, alpha=0.5)
        axes[1, column].set_title(f"{title} difference from lowest-energy C1",
                                  fontsize=14)
        axes[1, column].set_ylabel("Normalized difference", fontsize=12)
        axes[1, column].set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=12)
        if n > 1:
            axes[1, column].legend(frameon=False, fontsize=9, ncol=3)
        axes[1, column].grid(alpha=0.16)
        axes[1, column].set_xlim(400, 4000)

        matrix = cosine_matrix(data[key])
        image = axes[2, column].imshow(matrix, vmin=0.5, vmax=1.0,
                                       cmap="magma", interpolation="nearest")
        axes[2, column].set_title(f"Pairwise {title} cosine", fontsize=14)
        axes[2, column].set_xticks(range(n), [f"C{i + 1}" for i in range(n)])
        axes[2, column].set_yticks(range(n), [f"C{i + 1}" for i in range(n)])
        for row in range(n):
            for col in range(n):
                axes[2, column].text(col, row, f"{matrix[row, col]:.3f}",
                                     ha="center", va="center",
                                     color="white" if matrix[row, col] < 0.82 else "black",
                                     fontsize=10)
        figure.colorbar(image, ax=axes[2, column], fraction=0.046, pad=0.04)

    figure.suptitle(
        f"Small-molecule conformer sensitivity — {str(data['molecule_id'])}",
        fontsize=20,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.975))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
