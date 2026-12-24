"""Compare measured test-set IR spectra of cyclohexyl-acid homologues.

Use existing experimental arrays, paired by preparation, on their common
measured grid. No prediction or additional smoothing is applied. The example
overlay shows two KBr-disc records; the CSV also retains gas and CCl4 pairs.
"""
from pathlib import Path
import hashlib
import json
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE

SOURCE = ROOT / "publication/generated/metadata_cases/cyclohexyl_acid_series"
OUTPUT = ROOT / "publication/generated/similar_molecule_spectra"
GROUPS = {"gas_cell": [1368, 878, 1153], "kbr_disc": [2894, 2692],
          "solution_cell": [2893, 2693]}
REGIONS = [(400, 4000), (400, 2000), (1500, 1800), (2500, 4000)]
EXAMPLE = (2894, 2692)
COLORS = [MAIN_PALETTE["blue"], MAIN_PALETTE["green"]]


def load_inputs():
    frame = pd.read_csv(SOURCE / "spectra.csv")
    metadata = pd.read_csv(SOURCE / "metrics.csv").set_index("record_index")
    assert metadata.index.is_unique
    curves = {}
    for index in {i for ids in GROUPS.values() for i in ids}:
        curve = frame[frame.record_index == index].sort_values("wavenumber_cm1")
        assert len(curve) == 1024 and curve.wavenumber_cm1.is_unique
        curves[index] = curve.reset_index(drop=True)
    reference = curves[EXAMPLE[0]].wavenumber_cm1.to_numpy()
    for curve in curves.values():
        assert np.allclose(curve.wavenumber_cm1, reference)
    return metadata, curves


def compare_pairs(metadata, curves):
    rows = []
    for preparation, ids in GROUPS.items():
        for first, second in combinations(ids, 2):
            a, b = curves[first], curves[second]
            for field in ["phase", "preparation", "matrix_high", "matrix_low"]:
                assert metadata.loc[first, field] == metadata.loc[second, field]
            valid = (a.valid & b.valid & np.isfinite(a.experimental)
                     & np.isfinite(b.experimental))
            for low, high in REGIONS:
                mask = valid & a.wavenumber_cm1.between(low, high)
                x = a.loc[mask, "experimental"].to_numpy()
                y = b.loc[mask, "experimental"].to_numpy()
                denominator = np.linalg.norm(x) * np.linalg.norm(y)
                assert len(x) > 1 and denominator > 0
                rows.append(dict(
                    first_record=first, second_record=second,
                    first_name=metadata.loc[first, "name"],
                    second_name=metadata.loc[second, "name"],
                    preparation=preparation, low_cm1=low, high_cm1=high,
                    valid_points=len(x), cosine=float(x @ y / denominator)))
    return pd.DataFrame(rows)


def plot_spectra(ax, metadata, curves, scores, limits):
    first, second = EXAMPLE
    a, b = curves[first], curves[second]
    valid = a.valid & b.valid & np.isfinite(a.experimental) & np.isfinite(b.experimental)
    for number, index in enumerate(EXAMPLE):
        curve = curves[index]
        y = curve.experimental.to_numpy().copy()
        y[~valid] = np.nan
        ax.plot(curve.wavenumber_cm1, y, color=COLORS[number], lw=1.5,
                label=f"M{number + 1}")
    score = scores[(scores.first_record == first) & (scores.second_record == second)
                   & (scores.low_cm1 == limits[0]) & (scores.high_cm1 == limits[1])]
    assert len(score) == 1
    ax.text(.98, .94, f"Cosine = {score.iloc[0].cosine:.3f}",
            transform=ax.transAxes, ha="right", va="top")
    ax.set(xlim=limits, ylim=(-.02, 1.13), ylabel="Normalized intensity",
           xlabel=r"Wavenumber (cm$^{-1}$)")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, ncol=2)


def create_figure(metadata, curves, scores):
    fig = plt.figure(figsize=(10.8, 8.1))
    grid = fig.add_gridspec(3, 2, height_ratios=[.85, 2, 2],
                          left=.09, right=.98, top=.94, bottom=.08,
                          hspace=.55, wspace=.2)
    for number, index in enumerate(EXAMPLE):
        ax = fig.add_subplot(grid[0, number])
        molecule = Chem.MolFromSmiles(metadata.loc[index, "smiles"])
        ax.imshow(Draw.MolToImage(molecule, size=(700, 200)))
        ax.set_axis_off()
        ax.set_title(f"M{number + 1}: {metadata.loc[index, 'name']}", fontsize=12)
    plot_spectra(fig.add_subplot(grid[1, :]), metadata, curves, scores, (400, 4000))
    plot_spectra(fig.add_subplot(grid[2, :]), metadata, curves, scores, (400, 2000))
    fig.suptitle("Experimental IR spectra · KBr discs", y=.99, fontsize=14)
    return fig


def main():
    apply_manuscript_style(ROOT)
    metadata, curves = load_inputs()
    scores = compare_pairs(metadata, curves)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "pairwise_cosines.csv", index=False)
    provenance = dict(
        dataset=json.loads((SOURCE / "provenance.json").read_text())["dataset"],
        sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in [SOURCE / "spectra.csv", SOURCE / "metrics.csv"]},
        example_records=EXAMPLE, quantity="experimental versus experimental IR cosine",
        normalization="Existing full-valid-range min-max normalization; no local renormalization",
        mask="Intersection of both experimental validity masks and finite values",
        additional_smoothing=None,
        selection="Previously studied cyclohexyl-acid homologues, matched metadata; not a population estimate")
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    fig = create_figure(metadata, curves, scores)
    fig.savefig(OUTPUT / "kbr_acid_homologues.png", dpi=200)
    plt.close(fig)
    print(scores[(scores.high_cm1 == 4000) & (scores.low_cm1 == 400)].to_string(index=False))


if __name__ == "__main__":
    main()
