#!/usr/bin/env python3
"""Summary-view implementation for :mod:`scripts.conformers.visualize`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw


def normalize(values):
    values = np.asarray(values, dtype=np.float64)
    maximum = values.max(axis=-1, keepdims=True)
    return values / np.maximum(maximum, 1e-12)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--temperature", type=float, default=298.0)
    args = parser.parse_args(argv)

    data = np.load(args.npz)
    output = args.output or args.npz.with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    n_conformers = len(data["relative_energy"])
    relative_energy = data["relative_energy"].astype(np.float64)
    thermal_energy = 8.617333262e-5 * args.temperature
    weights = np.exp(-relative_energy / thermal_energy)
    weights /= weights.sum()

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    structure_ax, summary_ax, ir_ax, raman_ax = axes.flat

    molecule = Chem.MolFromSmiles(str(data["canonical_smiles"]))
    image = Draw.MolToImage(molecule, size=(700, 500))
    structure_ax.imshow(image)
    structure_ax.axis("off")
    structure_ax.set_title(str(data["molecule_id"]), fontsize=17, weight="bold")

    summary_ax.axis("off")
    summary = [
        f"Selected conformers: {n_conformers}",
        f"Atoms (with H): {len(data['atomic_numbers'])}",
        f"Optimization converged: {int(data['optimization_converged'].sum())}/{n_conformers}",
        f"Final max force: {data['final_fmax'].max():.4f} eV Å⁻¹",
        f"Imaginary-mode count: {data['n_imaginary'].tolist()}",
        f"Lowest signed frequency: {data['min_signed_frequency_cm1'].min():.1f} cm⁻¹",
        "",
        "Relative energies (eV):",
        *[f"  conformer {i + 1}: {energy:.4f}  (w={weight:.3f})"
          for i, (energy, weight) in enumerate(zip(relative_energy, weights))],
    ]
    summary_ax.text(0.04, 0.96, "\n".join(summary), va="top", fontsize=13,
                    linespacing=1.45, family="monospace")
    summary_ax.set_title("Conformer diagnostics", fontsize=16)

    x_axis = data["wavenumber"]
    colors = plt.cm.viridis(np.linspace(0.12, 0.82, n_conformers))

    def plot_spectra(axis, spectrum_key, stick_key, title):
        raw_spectra = np.asarray(data[spectrum_key], dtype=np.float64)
        spectra = normalize(raw_spectra)
        # Populations weight physical intensities, not independently
        # peak-normalized conformers. Normalize only the final mixture.
        ensemble = normalize(np.sum(weights[:, None] * raw_spectra, axis=0))
        for index, (spectrum, color) in enumerate(zip(spectra, colors)):
            axis.plot(x_axis, spectrum, color=color, lw=1.35, alpha=0.78,
                      label=f"Conformer {index + 1}")
        if n_conformers > 1:
            axis.plot(x_axis, ensemble, color="black", lw=2.2,
                      label="Boltzmann-weighted ensemble")
        sticks = normalize(data[stick_key])
        for index, color in enumerate(colors):
            axis.vlines(data["frequency"][index], 0, 0.18 * sticks[index],
                        color=color, lw=0.8, alpha=0.7)
        axis.set_xlim(400, 4000)
        axis.set_ylim(0, 1.05)
        axis.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=13)
        axis.set_ylabel("Peak-normalized intensity", fontsize=13)
        axis.set_title(title, fontsize=16)
        axis.grid(alpha=0.16)
        axis.legend(frameon=False, fontsize=10)

    plot_spectra(ir_ax, "ir_spectrum", "mode_ir_intensity", "Predicted harmonic IR")
    if "raman_spectrum" in data:
        plot_spectra(raman_ax, "raman_spectrum", "mode_raman_activity",
                     "Predicted harmonic Raman")
    else:
        raman_ax.axis("off")
        raman_ax.text(0.5, 0.5, "Raman was not generated", ha="center", va="center")

    figure.suptitle("HARMONY conformer-spectrum generation", fontsize=20, y=0.995)
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
