"""Audit existing benzonitrile records and plot full-range solvent IR predictions.

Run after predict_smiles.py has produced benzonitrile_water_ccl4.
No new inference, spectral scaling, or smoothing is applied here.
"""
from pathlib import Path
import json
import pickle

import lmdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/smiles_predictions/benzonitrile_water_ccl4"
SMILES = "N#Cc1ccccc1"

report = json.loads((OUTPUT / "report.json").read_text())
bundle = np.load(OUTPUT / "spectra.npz")
x = bundle["wavenumber_cm1"]
predictions = {}
for index, condition in enumerate(report["metadata_conditions"]["ir"]):
    values = condition["values"]
    assert values["matrix_high"] == values["matrix_low"]
    assert values["matrix_boundary_cm1"] is None
    predictions[values["matrix_high"]] = bundle["predicted_ir"][index]

records = []
experimental = None
for split in ("train", "val", "test"):
    env = lmdb.open(str(ROOT / f"datasets/harmospec-v3/{split}.lmdb"),
                    subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        for key, payload in txn.cursor():
            if not key.decode().isdigit():
                continue
            record = pickle.loads(payload)
            if record.get("canonical_smiles") != SMILES:
                continue
            fields = ("experimental_id", "source", "modality", "sample_phase",
                      "preparation", "matrix_high", "matrix_low", "matrix_boundary_cm1")
            records.append({"split": split, "record_index": int(key),
                            **{field: record.get(field) for field in fields}})
            if (record["modality"] == "ir" and record["matrix_high"] == "ccl4"
                    and record["matrix_low"] == "ccl4"):
                assert experimental is None, "Multiple CCl4 references: select explicitly"
                experimental = record
    env.close()
assert experimental is not None
pd.DataFrame(records).to_csv(OUTPUT / "dataset_records.csv", index=False)
mask = np.asarray(experimental["valid_mask"], dtype=bool)
target = np.asarray(experimental["experimental_spectrum"], dtype=float)
mask &= np.isfinite(target)
pd.DataFrame({"wavenumber_cm1": x, "predicted_water_ir": predictions["water"],
              "predicted_ccl4_ir": predictions["ccl4"],
              "experimental_ccl4_ir": np.where(mask, target, np.nan),
              "experimental_ccl4_valid_mask": mask,
              "eqv3_harmonic_ir": bundle["theory_ir"]}).to_csv(
                  OUTPUT / "ir_solvent_comparison.csv", index=False)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, constrained_layout=True)
axes[0].plot(x, predictions["water"], color="#398D8A", lw=1.8,
             label="HARMONY: water (exploratory)")
axes[0].plot(x, predictions["ccl4"], color="#C84362", lw=1.8,
             label="HARMONY: CCl4")
axes[0].set_title("Benzonitrile: full-range solution IR predictions")
axes[1].plot(x, np.where(mask, target, np.nan), color="0.45", lw=1.5,
             label="SDBS: CCl4 experiment (training record)")
axes[1].plot(x, predictions["ccl4"], color="#C84362", lw=1.8,
             label="HARMONY: CCl4 (liquid phase specified)")
axes[1].set_title("CCl4 reference — stored phase is unknown; not a held-out test")
for ax in axes:
    ax.set_ylabel("Normalized intensity")
    ax.set_xlim(400, 4000)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10, frameon=False)
axes[1].set_xlabel("Wavenumber (cm$^{-1}$)")
fig.savefig(OUTPUT / "ir_solvent_comparison.png", dpi=250)
plt.close(fig)

for solvent, color in (("water", "#398D8A"), ("ccl4", "#C84362")):
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    ax.plot(x, predictions[solvent], color=color, lw=1.8)
    ax.set(xlim=(400, 4000), xlabel="Wavenumber (cm$^{-1}$)",
           ylabel="Normalized intensity",
           title=f"Benzonitrile in {solvent}: HARMONY IR prediction")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT / f"predicted_ir_{solvent}.png", dpi=250)
    plt.close(fig)
print(f"Wrote IR-only plots and data to {OUTPUT}")

# Standalone comparison: retain the exported intensities without rescaling.
observed = target[mask]
predicted = predictions["ccl4"][mask]
cosine = float(np.dot(observed, predicted) /
               (np.linalg.norm(observed) * np.linalg.norm(predicted)))
pearson = float(np.corrcoef(observed, predicted)[0, 1])
fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
ax.plot(x, np.where(mask, target, np.nan), color="0.45", lw=1.6,
        label="Experiment (SDBS, training record)")
ax.plot(x, predictions["ccl4"], color="#C84362", lw=1.8,
        label="HARMONY prediction")
ax.set(xlim=(400, 4000), xlabel="Wavenumber (cm$^{-1}$)",
       ylabel="Normalized intensity", title="Benzonitrile in CCl$_4$: IR")
ax.text(.97, .76, f"Cosine = {cosine:.3f}\nPearson r = {pearson:.3f}",
        transform=ax.transAxes, ha="right", va="top")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper right", fontsize=10, frameon=False)
fig.text(.5, -.025,
         "Stored experimental phase: unknown; prediction: liquid / solution cell.",
         ha="center", fontsize=9)
fig.savefig(OUTPUT / "ccl4_experiment_vs_prediction.png", dpi=250,
            bbox_inches="tight")
plt.close(fig)
comparison = {
    "experimental_id": experimental["experimental_id"],
    "experimental_split": "train",
    "experimental_phase": experimental["sample_phase"],
    "predicted_phase": "liquid",
    "matrix_high": "ccl4", "matrix_low": "ccl4",
    "valid_points": int(mask.sum()), "cosine": cosine, "pearson_r": pearson,
    "note": "Training-record comparison with differing phase labels; not held-out accuracy.",
}
(OUTPUT / "ccl4_comparison_metrics.json").write_text(json.dumps(comparison, indent=2) + "\n")
print(json.dumps(comparison, indent=2))
