"""Inspect test-set cyclohexyl carboxylic-acid homologues across IR conditions.

Read saved seam-epoch99 outputs, apply Fig. 3C SG(19, 4), and compare with
direct-force harmonic inputs and experimental targets. No model inference.
Full-spectrum normalization is retained in the carbonyl zoom. Cases were
selected by structure and metadata coverage, not predictive performance.
"""
from pathlib import Path
import hashlib
import json
import pickle
import sys

import lmdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rdkit import Chem
from rdkit.Chem import Draw
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import (
    apply_manuscript_style, IR_COLOR, HARMONET_COLOR, EXPERIMENT_COLOR,
)

DATASET = ROOT / "datasets/harmospec-v3-eqv3-fullml-direct-force/test.lmdb"
PREDICTIONS = ROOT / "results/harmonet_seam_final/predictions_exp_ir_epoch99.npz"
CHECKPOINT = "checkpoints/harmospec-v3-eqv3-fullml-direct-force/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-18-06-17-36396b/epoch99.pth"
OUTPUT = ROOT / "publication/generated/metadata_cases/cyclohexyl_acid_series"
CASES = [
    ("Cyclohexanecarboxylic acid", "O=C(O)C1CCCCC1", [1368, 2894, 2893]),
    ("Cyclohexylacetic acid", "O=C(O)CC1CCCCC1", [878, 2692, 2693]),
    ("3-Cyclohexylpropanoic acid", "O=C(O)CCC1CCCCC1", [1153, 3255, None]),
]
CONDITIONS = {
    "gas_cell": "Gas / gas cell",
    "kbr_disc": "KBr disc / phase unrecorded",
    "solution_cell": r"CCl$_4$ solution / phase unrecorded",
    "film": "Film / phase unrecorded",
}
WAVE = np.linspace(400, 4000, 1024)
SG_WINDOW, SG_ORDER = 19, 4


def cosine(a, b, mask):
    a, b = a[mask], b[mask]
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 0:
        raise ValueError("Zero-norm spectrum")
    return float(a @ b / denominator)


def normalize(curve, mask):
    curve = np.asarray(curve, dtype=float).copy()
    assert np.isfinite(curve[mask]).all()
    span = np.ptp(curve[mask])
    assert span > 0
    curve = (curve - curve[mask].min()) / span
    curve[~mask] = np.nan
    return curve


def load_inputs():
    records, metrics, curves = {}, [], []
    with np.load(PREDICTIONS) as pred, lmdb.open(
        str(DATASET), readonly=True, lock=False, subdir=False
    ) as env, env.begin() as txn:
        indices = pred["sample_index"]
        assert len(np.unique(indices)) == len(indices)
        for name, smiles, ids in CASES:
            harmonic_reference = None
            for idx in ids:
                if idx is None:
                    continue
                r = pickle.loads(txn.get(str(idx).encode()))
                assert r["canonical_smiles"] == smiles and r["modality"] == "ir"
                assert r["full_ml_valid"] and r["eqv3_optimization_converged"]
                position = np.flatnonzero(indices == idx)
                assert len(position) == 1
                j = position[0]
                mask = np.asarray(r["valid_mask"], dtype=bool)
                target = np.asarray(r["experimental_spectrum"], dtype=float)
                harmonic = np.asarray(r["harmonic_spectrum"], dtype=float)
                raw = pred["pred"][j].astype(float)
                assert np.array_equal(mask, pred["mask"][j])
                assert np.allclose(target, pred["target"][j], equal_nan=True)
                assert mask.sum() >= 900 and np.isfinite(raw).all()
                assert np.isfinite(harmonic).all()
                if harmonic_reference is None:
                    harmonic_reference = harmonic
                else:
                    assert np.allclose(harmonic_reference, harmonic)
                smoothed = np.maximum(savgol_filter(raw, SG_WINDOW, SG_ORDER), 0)
                displayed = {
                    "experimental": normalize(target, mask),
                    "harmonic": normalize(harmonic, mask),
                    "predicted": normalize(smoothed, mask),
                }
                score = cosine(displayed["predicted"], displayed["experimental"], mask)
                hscore = cosine(displayed["harmonic"], displayed["experimental"], mask)
                records[idx] = dict(record=r, mask=mask, curves=displayed,
                                    cosine=score, harmonic_cosine=hscore)
                metrics.append(dict(
                    record_index=idx, name=name, smiles=smiles,
                    phase=r["sample_phase"], preparation=r["preparation"],
                    matrix_high=r["matrix_high"], matrix_low=r["matrix_low"],
                    valid_points=int(mask.sum()), displayed_cosine=score,
                    displayed_harmonic_cosine=hscore,
                    raw_cosine=cosine(raw, target, mask),
                    sg_cosine_before_display_normalization=cosine(smoothed, target, mask),
                ))
                for k, wave in enumerate(WAVE):
                    curves.append(dict(record_index=idx, wavenumber_cm1=wave,
                                       valid=bool(mask[k]), raw_prediction=raw[k],
                                       **{key: value[k] for key, value in displayed.items()}))
    return records, pd.DataFrame(metrics), pd.DataFrame(curves)


def plot_panel(ax, idx, data, limits):
    if idx is None:
        ax.text(.5, .5, "No KBr / CCl$_4$ IR record\nin the test set",
                transform=ax.transAxes, ha="center", va="center", color=".45")
        ax.set_axis_off()
        return
    d = data[idx]
    c = d["curves"]
    ax.fill_between(WAVE, 0, c["experimental"], color=EXPERIMENT_COLOR, lw=0)
    ax.plot(WAVE, c["harmonic"], color=IR_COLOR, ls="--", lw=1.2)
    ax.plot(WAVE, c["predicted"], color=HARMONET_COLOR, lw=1.3)
    ax.set(xlim=limits, ylim=(0, 1.24), yticks=[0, .5, 1])
    ax.text(.025, .97, f"Record {idx} · {CONDITIONS[d['record']['preparation']]}",
            transform=ax.transAxes, va="top", fontsize=10)
    ax.text(.98, .82, f"cos(pred, exp) = {d['cosine']:.3f}\n"
            f"cos(harm, exp) = {d['harmonic_cosine']:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([500, 1500, 2500, 3500] if limits[0] == 400
                 else [1500, 1600, 1700, 1800, 1900])


def create_figure(data, limits, output):
    fig = plt.figure(figsize=(17.4, 11.3))
    gs = fig.add_gridspec(4, 3, height_ratios=[.75, 2.3, 2.3, 2.3],
                          left=.06, right=.98, bottom=.09, top=.94,
                          wspace=.2, hspace=.38)
    for column, (name, smiles, indices) in enumerate(CASES):
        structure = fig.add_subplot(gs[0, column])
        structure.imshow(Draw.MolToImage(Chem.MolFromSmiles(smiles), size=(650, 130)))
        structure.set_axis_off()
        structure.set_title(name, fontsize=12, pad=1)
        for row, idx in enumerate(indices):
            ax = fig.add_subplot(gs[row + 1, column])
            plot_panel(ax, idx, data, limits)
            if idx is not None:
                if column == 0:
                    ax.set_ylabel("Normalized intensity", fontsize=11)
                if row == 2 or (column == 2 and row == 1):
                    ax.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=11)
    handles = [Patch(facecolor=EXPERIMENT_COLOR, label="Experimental"),
               Line2D([], [], color=IR_COLOR, ls="--", label="EqV3 harmonic"),
               Line2D([], [], color=HARMONET_COLOR, label="HarmoNet seam + SG(19, 4)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .995),
               ncol=3, frameon=False, fontsize=12)
    fig.text(.5, .025, "Each curve min–max normalized on the record's full valid range; "
             "cosines use that range, including in the zoom.\n"
             "Unknown phase is retained. Film is an additional condition, not a KBr substitute.",
             ha="center", fontsize=10, color=".35")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    apply_manuscript_style(ROOT)
    plt.rcParams.update({"font.size": 11, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "savefig.bbox": None})
    records, metrics, spectra = load_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    spectra.to_csv(OUTPUT / "spectra.csv", index=False)
    for limits, name in [((400, 4000), "spectra_overview.png"),
                         ((1500, 1900), "carbonyl_zoom.png")]:
        create_figure(records, limits, OUTPUT / name)
    audit = dict(dataset=str(DATASET.relative_to(ROOT)),
                 predictions=str(PREDICTIONS.relative_to(ROOT)), checkpoint=CHECKPOINT,
                 predictions_sha256=hashlib.sha256(PREDICTIONS.read_bytes()).hexdigest(),
                 script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 indices=list(records), sg_window=SG_WINDOW, sg_order=SG_ORDER,
                 normalization="independent min-max over each record's full valid range",
                 selection="structure and condition availability, not performance",
                 caveats=["No new inference; cached seam-epoch99 predictions",
                          "SG(19,4) follows exploratory Fig3C, not a new validated optimum",
                          "Sources differ between gas and SDBS preparations; not a causal phase isolation",
                          "Invalid spectral regions excluded; zoom not renormalized"])
    (OUTPUT / "provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(metrics.to_string(index=False))
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
