#!/usr/bin/env python3
"""Merge repeated Raman measurements before historical v7 preprocessing.

Within a sample, group by acquisition folder, instrument, laser power,
excitation wavelength and integration time. Despike each native trace, estimate
its noise on 400–3200 cm^-1, and average with inverse noise-variance weights.
Apply the v7 numerical pipeline, then select the highest-SNR passing condition
per original sample label. Preserve all condition-level results and weights.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from scripts.peptide.preprocess import process_spectrum, replace_cosmic_spikes, robust_snr
from scripts.plotting.plot_peptide_preprocessing import REFERENCE, load_parameters
from scripts.plotting.plot_peptide_raw_raman import ROOT, INPUT, load_inputs, overview_figure
from publication.plotting.style import apply_manuscript_style


DATA_OUTPUT = ROOT / "datasets/peptide-upload-20261117/raman_averaged_v7"
FIGURE_OUTPUT = ROOT / "publication/generated/peptide_upload_20261117/raman_averaged_v7"


def filename_number(pattern, filename):
    match = re.search(pattern, filename, re.IGNORECASE)
    return float(match.group(1)) if match else None


def acquisition_condition(trace):
    path = Path(trace["path"])
    power = filename_number(r"-(\d+(?:\.\d+)?)mW", path.name)
    exposure = filename_number(r"-(\d+(?:\.\d+)?)s(?:-|\(|（|\.)", path.name)
    header_exposure = trace.get("intigration times(ms)")
    if header_exposure:
        measured = float(header_exposure) / 1000
        if exposure is not None and not np.isclose(exposure, measured):
            raise ValueError(f"Filename/header exposure mismatch {trace['path']}")
        exposure = measured
    wavelength = filename_number(r"-(785)(?:nm)?(?:-|\.)", path.name)
    return {"archive": trace["archive"], "folder": str(path.parent),
            "instrument": trace.get("model", "") or "unknown",
            "power_mw": power, "integration_seconds": exposure,
            "laser_wavelength_nm": wavelength}


def weighted_average(traces, spike_threshold):
    cleaned, noise, spike_counts = [], [], []
    lower = max(trace["x"].min() for trace in traces)
    upper = min(trace["x"].max() for trace in traces)
    reference = np.sort(traces[0]["x"])
    common_x = reference[(reference >= lower) & (reference <= upper)]
    if len(common_x) < 16:
        raise ValueError("Insufficient common acquisition support")
    interpolated = False
    for trace in traces:
        order = np.argsort(trace["x"])
        x = trace["x"][order]
        y, spikes = replace_cosmic_spikes(trace["y"][order], spike_threshold)
        region = (x >= 400) & (x <= 3200)
        amplitude, sigma, _ = robust_snr(y[region])
        valid = np.isfinite(sigma) and sigma > 0 and amplitude > 0
        noise.append(sigma if valid else np.nan)
        spike_counts.append(spikes)
        same_grid = np.array_equal(x, common_x)
        interpolated |= not same_grid
        cleaned.append(y if same_grid else np.interp(common_x, x, y))
    noise = np.asarray(noise)
    valid = np.isfinite(noise)
    weights = np.zeros(len(traces))
    if valid.any():
        weights[valid] = (noise[valid].min() / noise[valid]) ** 2
        weights /= weights.sum()
    else:
        # Preserve an inspectable output for an all-flat/undefined-noise group.
        weights[:] = 1 / len(traces)
    mean = np.average(np.stack(cleaned), axis=0, weights=weights)
    return common_x, mean, weights, noise, spike_counts, interpolated, bool(valid.any())


def build_averages(groups, grid, parameters):
    rows, contributors, spectra, masks, averaged_raw = [], [], [], [], []
    for label, traces in groups.items():
        conditions = defaultdict(list)
        for trace in traces:
            key = json.dumps(acquisition_condition(trace), sort_keys=True)
            conditions[key].append(trace)
        for condition_text, repeats in sorted(conditions.items()):
            condition = json.loads(condition_text)
            x, mean, weights, noise, spikes, interpolated, noise_valid = weighted_average(
                repeats, parameters.spike_threshold)
            spectrum, mask, raw, qc = process_spectrum(
                x, mean, grid, parameters, spikes_already_removed=True)
            mask &= np.isfinite(spectrum)
            qc["signal_pass"] = bool(qc["signal_pass"] and noise_valid)
            index = len(rows)
            rows.append({"index": index, "sample_label": label, **condition,
                         "replicates": len(repeats), "effective_replicates": float(1 / np.sum(weights**2)),
                         "native_grid_interpolation": interpolated,
                         "noise_weights_defined": noise_valid,
                         "preaverage_spikes_removed": int(sum(spikes)),
                         "finite_valid_points": int(mask.sum()), **qc})
            for trace, weight, sigma, count in zip(repeats, weights, noise, spikes):
                contributors.append({"condition_index": index, "sample_label": label,
                                     "archive": trace["archive"], "raw_file": trace["path"],
                                     "sha256": trace["sha256"], "weight": float(weight),
                                     "noise_sigma_counts": float(sigma), "spikes_removed": count})
            spectra.append(spectrum)
            masks.append(mask)
            averaged_raw.append(raw)
    report = pd.DataFrame(rows)
    report["selected"] = False
    passing = report.loc[report["signal_pass"]]
    best = passing.groupby("sample_label")["snr_db"].idxmax()
    report.loc[best, "selected"] = True
    arrays = dict(grid=grid, spectra=np.stack(spectra), masks=np.stack(masks),
                  averaged_despiked_input=np.stack(averaged_raw),
                  sample_labels=report["sample_label"].to_numpy(dtype=str))
    return report, pd.DataFrame(contributors), arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--data-output", type=Path, default=DATA_OUTPUT)
    parser.add_argument("--figure-output", type=Path, default=FIGURE_OUTPUT)
    args = parser.parse_args()
    grid, parameters = load_parameters(args.reference)
    groups = load_inputs(args.input)
    report, contributors, arrays = build_averages(groups, grid, parameters)
    args.data_output.mkdir(parents=True, exist_ok=True)
    args.figure_output.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.data_output / "condition_qc.csv", index=False)
    contributors.to_csv(args.data_output / "replicate_weights.csv", index=False)
    np.savez_compressed(args.data_output / "condition_spectra.npz", **arrays)
    selected = report.loc[report["selected"]].copy()
    indices = selected.index.to_numpy()
    selected.insert(0, "output_index", np.arange(len(selected)))
    selected.rename(columns={"index": "condition_index"}).to_csv(
        args.data_output / "manifest_selected.csv", index=False)
    np.savez_compressed(args.data_output / "spectra_selected.npz", grid=grid,
                        spectra=arrays["spectra"][indices], masks=arrays["masks"][indices],
                        sample_labels=arrays["sample_labels"][indices], condition_indices=indices)
    previous = pd.read_csv(args.input / "raman_v7/qc_report.csv")
    previous = previous.loc[previous["highest_snr_passing_trace_for_label"],
                            ["sample_label", "snr_db"]].rename(columns={"snr_db": "best_single_snr_db"})
    comparison = selected[["sample_label", "snr_db"]].merge(previous, on="sample_label", how="outer")
    comparison["snr_difference_db"] = comparison["snr_db"] - comparison["best_single_snr_db"]
    comparison.to_csv(args.data_output / "snr_comparison.csv", index=False)
    summary = {
        "source_spectra": len(contributors), "sample_labels": len(groups),
        "acquisition_groups": len(report), "passing_acquisition_groups": int(report["signal_pass"].sum()),
        "selected_sample_labels": len(selected),
        "labels_without_passing_group": sorted(set(groups) - set(selected["sample_label"])),
        "weighting": "Inverse variance of native despiked low-half adjacent-difference noise, 400–3200 cm^-1",
        "selection": "Highest processed-SNR passing acquisition group per sample label",
        "median_snr_difference_from_best_single_db": float(comparison["snr_difference_db"].median()),
        "samples_with_higher_snr": int((comparison["snr_difference_db"] > 0).sum()),
        "parameters": vars(parameters),
        "reference": str(args.reference.resolve()),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "pipeline_sha256": hashlib.sha256((ROOT / "scripts/peptide/preprocess.py").read_bytes()).hexdigest(),
        "identity_status": "Original sample names; sequence and terminal-modification verification pending",
        "manual_qc": "Pending review of current batch",
    }
    (args.data_output / "metadata.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    apply_manuscript_style(ROOT)
    plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "custom",
                         "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.cal": "Arial"})
    items = [(row.sample_label, [{"x": grid, "y": arrays["spectra"][row.Index]}])
             for row in selected.itertuples()]
    pages = (len(items) + 11) // 12
    with PdfPages(args.figure_output / "one_spectrum_per_sample.pdf") as pdf:
        for page in range(pages):
            fig = overview_figure(items[page * 12:(page + 1) * 12], page + 1, pages)
            fig.suptitle(f"Weighted replicate averages · v7 preprocessing · {page + 1}/{pages}",
                         fontsize=16, y=0.985)
            fig.supylabel("Normalized intensity", fontsize=13, x=0.008)
            for ax in fig.axes:
                ax.set_ylim(-0.04, 1.12)
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                legend = ax.get_legend()
                if legend is not None:
                    legend.remove()
            fig.savefig(args.figure_output / f"overview_{page + 1:02d}.png", dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Saved one-spectrum-per-sample previews to {args.figure_output}", flush=True)


if __name__ == "__main__":
    main()
