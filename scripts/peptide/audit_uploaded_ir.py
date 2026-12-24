"""Audit repeat consistency and actual baseline decisions in uploaded IR.

No new correction is selected and no training targets are written. Adjacent
extrema are a geometric inspection flag, not evidence of an acquisition fault.
"""

import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from publication.plotting.style import MAIN_PALETTE, apply_manuscript_style
from scripts.plotting.plot_peptide_ir_raman import load_pairs, INPUT, ROOT
from scripts.plotting.plot_peptide_raw_raman import member_name, read_spectrum


FIGURES = ROOT / "publication/generated/peptide_upload_20261117"
OUTPUT = FIGURES / "ir_quality_audit"
EXAMPLES = ["AI", "AILST", "AIS", "YCHM"]


def load_route(folder):
    with np.load(folder / "paired_preview_spectra.npz") as data:
        rows = {str(label): data["ir"][i].copy()
                for i, label in enumerate(data["sample_labels"])}
        grid = data["grid"].copy()
    decisions = {r["sample_label"]: r for r in
                 json.loads((folder / "ir_preprocessing_diagnostics.json").read_text())}
    return grid, rows, decisions


def audit_repeats(records, native_decisions, inverted_decisions):
    rows, correlations = [], []
    for record in records:
        x, y = record["ir_x"], record["ir_mean"]
        window = (x >= 500) & (x <= 3200)
        repeats = np.array([np.interp(x, t["x"], t["y"]) for t in record["traces"]])[:, window]
        paired = (np.corrcoef(repeats)[np.triu_indices(len(repeats), 1)]
                  if len(repeats) > 1 else np.array([]))
        correlations.extend(paired.tolist())
        smooth = savgol_filter(y, 7, 2)
        span = np.ptp(smooth[window])
        peaks, _ = find_peaks(smooth, prominence=.2 * span)
        troughs, _ = find_peaks(-smooth, prominence=.2 * span)
        peaks = peaks[(x[peaks] >= 1500) & (x[peaks] <= 1800)]
        troughs = troughs[(x[troughs] >= 1500) & (x[troughs] <= 1800)]
        pairs = [(float(x[i]), float(x[j])) for i in peaks for j in troughs
                 if abs(x[i] - x[j]) <= 100]
        label = record["label"]
        rows.append(dict(sample_label=label, repeats=len(repeats),
                         repeat_pearson_median=float(np.median(paired)) if len(paired) else np.nan,
                         adjacent_extrema_inspection_flag=bool(pairs),
                         adjacent_extrema_pairs_cm1=json.dumps(pairs),
                         native_baseline=native_decisions[label]["baseline_method"],
                         inverted_baseline=inverted_decisions[label]["baseline_method"]))
    return pd.DataFrame(rows), correlations


def plot_examples(records, grid, native, inverted, nd, invd):
    fig, axes = plt.subplots(4, 3, figsize=(16, 12))
    fig.subplots_adjust(left=.055, right=.985, bottom=.06, top=.92, hspace=.55, wspace=.25)
    fig.suptitle("IR audit: original repeats and the two existing processing routes", fontsize=15)
    for row, label in enumerate(EXAMPLES):
        record = next(r for r in records if r["label"] == label)
        for col, limits in [(0, (500, 4000)), (1, (1500, 1800))]:
            ax = axes[row, col]
            for i, trace in enumerate(record["traces"]):
                ax.plot(trace["x"], trace["y"], lw=.9, alpha=.85,
                        color=list(MAIN_PALETTE.values())[i % 5], label=f"R{i+1}")
            ax.set_xlim(*limits)
            visible = np.concatenate([t["y"][(t["x"] >= limits[0]) & (t["x"] <= limits[1])]
                                      for t in record["traces"]])
            margin = max(float(np.ptp(visible)) * .1, .01)
            ax.set_ylim(visible.min() - margin, visible.max() + margin)
            ax.set_title(f"{label} · {'raw full range' if col == 0 else 'raw local detail'}", loc="left", fontsize=11)
            ax.set_ylabel("Exported intensity", fontsize=10)
            ax.legend(fontsize=8, frameon=False, ncol=3)
        ax = axes[row, 2]
        for values, decisions, color, name in [(native, nd, "blue", "Native polarity"),
                                               (inverted, invd, "orange", "Linear inversion")]:
            baseline = "baseline skipped" if decisions[label]["baseline_method"] == "none" else "baseline applied"
            ax.plot(grid, values[label], color=MAIN_PALETTE[color], lw=1,
                    label=f"{name}: {baseline}")
        ax.set_xlim(500, 3200)
        ax.set_ylim(-.04, 1.3)
        ax.set_title(f"{label} · current normalized outputs", loc="left", fontsize=11)
        ax.set_ylabel("Normalized intensity", fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    for ax in axes.flat:
        ax.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=10)
        ax.tick_params(labelsize=9)
    return fig


def plot_controls():
    inventory = pd.read_csv(INPUT / "audit/spectra_inventory.csv").fillna("")
    rows = inventory[(inventory.modality == "IR") & inventory.control.astype(bool)]
    rows = rows.drop_duplicates("numeric_sha256")
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 2.2 * len(rows)), squeeze=False)
    fig.subplots_adjust(left=.09, right=.98, bottom=.065, top=.95, hspace=.55)
    fig.suptitle("Exported IR controls (not used for a second background subtraction)", fontsize=13)
    for ax, row in zip(axes.flat, rows.to_dict("records")):
        with zipfile.ZipFile(INPUT / "raw" / row["archive"]) as archive:
            item = next(i for i in archive.infolist() if member_name(i) == row["path"])
            x, y = read_spectrum(archive.read(item))
        ax.plot(x, y, color=MAIN_PALETTE["gray"], lw=1)
        ax.set_xlim(500, 4000)
        ax.set_title(Path(row["path"]).name, loc="left", fontsize=11)
        ax.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=10)
        ax.set_ylabel("Exported intensity", fontsize=10)
        ax.tick_params(labelsize=9)
    return fig, rows


def main():
    records, _, _ = load_pairs(INPUT)
    grid, native, nd = load_route(FIGURES / "paired_ir_raman_absorption")
    inverted_grid, inverted, invd = load_route(FIGURES / "paired_ir_raman_linear_inverted")
    assert np.array_equal(grid, inverted_grid)
    report, correlations = audit_repeats(records, nd, invd)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT / "per_sample.csv", index=False)
    summary = dict(paired_samples=len(records), repeat_pairs=len(correlations),
                   median_repeat_pearson=float(np.median(correlations)),
                   native_baseline_skipped=int((report.native_baseline == "none").sum()),
                   linear_inverted_baseline_skipped=int((report.inverted_baseline == "none").sum()),
                   adjacent_extrema_inspection_flags=int(report.adjacent_extrema_inspection_flag.sum()),
                   inspection_rule="Native SG(7,2); both peak and trough prominence >=20% of 500–3200 range; both within 1500–1800 and separated <=100 cm^-1",
                   interpretation="Repeat consistency is not accuracy; extrema flags are not failure labels; no physical cause assigned",
                   training_ready=False, example_selection=EXAMPLES)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    apply_manuscript_style(ROOT)
    fig = plot_examples(records, grid, native, inverted, nd, invd)
    fig.savefig(OUTPUT / "raw_repeat_and_processing_audit.png", dpi=170)
    fig.savefig(OUTPUT / "raw_repeat_and_processing_audit.pdf")
    plt.close(fig)
    fig, controls = plot_controls()
    fig.savefig(OUTPUT / "raw_controls.png", dpi=160)
    plt.close(fig)
    controls.to_csv(OUTPUT / "control_manifest.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
