"""Plot two matched-preparation isomer pairs with distinct measured IR spectra.

Both pairs are SDBS KBr-disc records from the HarmoSpec test split. Each
figure shows the recorded structures, full-range experimental spectra and
a 400--2000 cm-1 view. Cosines use the common valid mask; no new SG is applied.
"""
from pathlib import Path
import hashlib
import json
import pickle
import sys

import lmdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import apply_manuscript_style, MAIN_PALETTE

DATASET = ROOT / "datasets/harmospec-v3-eqv3-fullml-direct-force/test.lmdb"
OUTPUT = ROOT / "publication/generated/similar_molecule_spectra/isomer_contrasts"
CASES = [
    ("fused_ring_isomers", "Fused-ring isomers", (2606, 3057)),
    ("chlorine_position_isomers", "Chlorine-position isomers", (2878, 2918)),
]
REGIONS = [(400, 4000), (400, 2000)]
COLORS = [MAIN_PALETTE["blue"], MAIN_PALETTE["green"]]
WAVE = np.linspace(400, 4000, 1024)


def load_pair(transaction, indices):
    records = [pickle.loads(transaction.get(str(i).encode())) for i in indices]
    for r in records:
        assert r["modality"] == "ir" and r["source"] == "sdbs"
        assert r["preparation"] == "kbr_disc"
    fields = ["source", "sample_phase", "preparation", "matrix_high", "matrix_low",
              "metadata_available", "metadata_inferred"]
    for key in fields:
        assert records[0][key] == records[1][key], key
    molecules = [Chem.MolFromSmiles(r["canonical_smiles"]) for r in records]
    formula = rdMolDescriptors.CalcMolFormula(molecules[0])
    assert formula == rdMolDescriptors.CalcMolFormula(molecules[1])
    spectra = np.asarray([r["experimental_spectrum"] for r in records], dtype=float)
    masks = np.asarray([r["valid_mask"] for r in records], dtype=bool)
    assert spectra.shape == masks.shape == (2, 1024)
    common = masks.all(axis=0) & np.isfinite(spectra).all(axis=0)
    assert common.sum() >= 900
    normalized = np.maximum(spectra, 0)
    for y in normalized:
        span = np.ptp(y[common])
        assert span > 0
        y -= np.min(y[common])
        y /= span
    fingerprints = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    structural_similarity = DataStructs.TanimotoSimilarity(
        *[fingerprints.GetFingerprint(mol) for mol in molecules])
    return records, molecules, formula, normalized, common, structural_similarity


def calculate_scores(spectra, common):
    rows = []
    for low, high in REGIONS:
        valid = common & (WAVE >= low) & (WAVE <= high)
        x, y = spectra[:, valid]
        denominator = np.linalg.norm(x) * np.linalg.norm(y)
        assert denominator > 0
        rows.append(dict(low_cm1=low, high_cm1=high, valid_points=int(valid.sum()),
                         cosine=float(x @ y / denominator)))
    return rows


def plot_spectra(ax, spectra, common, score):
    for number, y in enumerate(spectra):
        displayed = np.where(common, y, np.nan)
        ax.plot(WAVE, displayed, lw=1.5, color=COLORS[number],
                label=f"M{number + 1}")
    ax.set(xlim=(score["low_cm1"], score["high_cm1"]), ylim=(-.025, 1.16),
           ylabel="Normalized intensity", xlabel=r"Wavenumber (cm$^{-1}$)")
    ax.text(.98, .95, f'Cosine = {score["cosine"]:.3f}', ha="right", va="top",
            transform=ax.transAxes)
    ax.legend(loc="upper left", ncol=2, frameon=False)


def create_figure(title, indices, records, molecules, formula, spectra, common, scores):
    fig = plt.figure(figsize=(11, 8.6))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.2, 2, 2],
                          left=.09, right=.98, bottom=.09, top=.91,
                          hspace=.60, wspace=.16)
    for number, (index, record, molecule) in enumerate(zip(indices, records, molecules)):
        ax = fig.add_subplot(grid[0, number])
        ax.imshow(Draw.MolToImage(molecule, size=(1100, 320)))
        ax.set_axis_off()
        ax.set_title(f"M{number + 1} · SDBS {record['source_record_id']} "
                     f"· record {index}", fontsize=11, color=COLORS[number], pad=4)
    for row, score in enumerate(scores, 1):
        plot_spectra(fig.add_subplot(grid[row, :]), spectra, common, score)
    fig.suptitle(f"{title} · {formula} · KBr-disc IR", fontsize=14, y=.985)
    fig.text(.5, .018, "Experimental spectra; full-range normalization; "
             "no additional smoothing or local renormalization.",
             ha="center", fontsize=10)
    return fig


def main():
    apply_manuscript_style(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, curves, cases = [], [], []
    with lmdb.open(str(DATASET), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        for slug, title, indices in CASES:
            records, molecules, formula, spectra, common, tanimoto = load_pair(txn, indices)
            scores = calculate_scores(spectra, common)
            for score in scores:
                rows.append(dict(case=slug, first_record=indices[0], second_record=indices[1],
                                 formula=formula, morgan_tanimoto=tanimoto, **score))
            for number, index in enumerate(indices):
                for wave, valid, y in zip(WAVE, common, spectra[number]):
                    curves.append(dict(case=slug, record_index=index, wavenumber_cm1=wave,
                                       common_valid=bool(valid), experimental=float(y)))
            fig = create_figure(title, indices, records, molecules, formula, spectra, common, scores)
            fig.savefig(OUTPUT / f"{slug}.png", dpi=220)
            fig.savefig(OUTPUT / f"{slug}.pdf")
            plt.close(fig)
            cases.append(dict(case=slug, indices=indices,
                              smiles=[r["canonical_smiles"] for r in records],
                              source_ids=[r["source_record_id"] for r in records],
                              phase=records[0]["sample_phase"], preparation="kbr_disc",
                              matrix_high=records[0]["matrix_high"],
                              metadata_available=records[0]["metadata_available"],
                              metadata_inferred=records[0]["metadata_inferred"]))
    pd.DataFrame(rows).to_csv(OUTPUT / "metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(OUTPUT / "spectra.csv", index=False)
    provenance = dict(
        dataset=str(DATASET.relative_to(ROOT)), cases=cases,
        selection="Examples selected after a matched-metadata test-pair search for large spectral differences",
        matching="Same source, phase label, preparation, matrix and metadata availability/inference flags",
        metric="Experimental-versus-experimental cosine on common measured points",
        preprocessing="Nonnegative clamp and full-common-range min-max normalization; no additional SG",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
