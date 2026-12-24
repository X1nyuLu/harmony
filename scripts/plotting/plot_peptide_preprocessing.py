#!/usr/bin/env python3
"""Apply the historical peptide v7 numerical pipeline to uploaded Raman files.

Export all processed traces, masks and automatic QC, plus paired raw/processed
views. Grouping uses original sample labels, with sequence identity unverified.
Historical manual rejection IDs and fixed pilot metadata are not transferred.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from scripts.peptide.preprocess import process_spectrum
from scripts.plotting.plot_peptide_raw_raman import (
    ROOT, INPUT, DISPLAY_NAMES, WINDOW, draw_spectra, load_inputs, overview_figure,
)
from publication.plotting.style import apply_manuscript_style


REFERENCE = ROOT / "datasets/peptide-raman-v7/metadata.json"
DATA_OUTPUT = ROOT / "datasets/peptide-upload-20261117/raman_v7"
FIGURE_OUTPUT = ROOT / "publication/generated/peptide_upload_20261117/raman_v7"


def load_parameters(reference):
    metadata = json.loads(reference.read_text())
    settings = metadata["preprocessing"]
    names = ["sg_window", "sg_order", "post_sg_window", "post_sg_order",
             "baseline", "baseline_strength", "baseline_iterations",
             "baseline_degree", "baseline_gradient", "segment_baseline_strength",
             "segment_baseline_iterations", "edge_window", "edge_threshold", "min_snr_db"]
    parameters = {name: settings[name] for name in names}
    parameters.update(
        segment_baseline_start=settings["segment_baseline_start_cm1"],
        spike_threshold=settings["spike_threshold_mad"],
        detector_cutoff=settings["detector_cutoff_cm1"],
        min_coverage=0.60, min_peaks=3,
    )
    grid_config = metadata["grid"]
    grid = np.linspace(grid_config["min"], grid_config["max"], grid_config["points"])
    return grid, SimpleNamespace(**parameters)


def preprocess_groups(groups, grid, parameters):
    processed_groups, rows, spectra, masks, raw_grid = {}, [], [], [], []
    for label, traces in groups.items():
        processed_groups[label] = []
        for replicate, trace in enumerate(traces, 1):
            order = np.argsort(trace["x"])
            spectrum, mask, raw, qc = process_spectrum(
                trace["x"][order], trace["y"][order], grid, parameters)
            # A flat trace has undefined percentile normalization in v7.
            # Preserve its NaNs and mark those bins invalid in this export.
            mask = mask & np.isfinite(spectrum)
            qc["finite_valid_points"] = int(mask.sum())
            spectra.append(spectrum)
            masks.append(mask)
            raw_grid.append(raw)
            processed_groups[label].append({**trace, "x": grid, "y": spectrum})
            flags = []
            if qc["baseline_fraction"] > 0.95:
                flags.append("high_baseline_fraction")
            if qc["cosmic_spikes_replaced"] > 10:
                flags.append("many_cosmic_spikes")
            if not qc["snr_pass"]:
                flags.append("low_snr")
            if qc["edge_bins_removed_left"] + qc["edge_bins_removed_right"] > 16:
                flags.append("large_edge_mask")
            rows.append({"index": len(rows), "sample_label": label,
                         "curve": f"R{replicate}", "archive": trace["archive"],
                         "raw_file": trace["path"], "sha256": trace["sha256"],
                         "review_flags": ";".join(flags), **qc})
    report = pd.DataFrame(rows)
    report["highest_snr_passing_trace_for_label"] = False
    passing = report.loc[report["signal_pass"]]
    best_indices = passing.groupby("sample_label")["snr_db"].idxmax()
    report.loc[best_indices, "highest_snr_passing_trace_for_label"] = True
    arrays = dict(grid=grid, spectra=np.stack(spectra), masks=np.stack(masks),
                  despiked_interpolated_spectra=np.stack(raw_grid),
                  sample_labels=report["sample_label"].to_numpy(dtype=str),
                  source_files=report["raw_file"].to_numpy(dtype=str))
    return processed_groups, report, arrays


def comparison_figure(label, original, processed):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.16, top=0.85, wspace=0.23)
    draw_spectra(axes[0], label, original, WINDOW)
    draw_spectra(axes[1], label, processed, WINDOW)
    axes[0].set_title("Original export", loc="right", fontsize=10, pad=8)
    axes[1].set_title("Historical v7 preprocessing", loc="right", fontsize=10, pad=8)
    axes[0].set_ylabel("Exported intensity (counts)", fontsize=11)
    axes[1].set_ylabel("Normalized intensity", fontsize=11)
    axes[1].set_ylim(-0.04, 1.12)
    axes[1].ticklabel_format(axis="y", style="plain", useOffset=False)
    for ax in axes:
        ax.set_xlabel("Raman shift (cm$^{-1}$)", fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--data-output", type=Path, default=DATA_OUTPUT)
    parser.add_argument("--figure-output", type=Path, default=FIGURE_OUTPUT)
    args = parser.parse_args()
    grid, parameters = load_parameters(args.reference)
    groups = load_inputs(args.input)
    processed, report, arrays = preprocess_groups(groups, grid, parameters)
    args.data_output.mkdir(parents=True, exist_ok=True)
    args.figure_output.mkdir(parents=True, exist_ok=True)
    samples = args.figure_output / "samples"
    samples.mkdir(exist_ok=True)
    np.savez_compressed(args.data_output / "spectra.npz", **arrays)
    report.to_csv(args.data_output / "qc_report.csv", index=False)
    summary = {
        "reference": str(args.reference.resolve()),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "pipeline_sha256": hashlib.sha256((ROOT / "scripts/peptide/preprocess.py").read_bytes()).hexdigest(),
        "parameters": vars(parameters),
        "grid": {"min": float(grid.min()), "max": float(grid.max()), "points": len(grid)},
        "records": len(report), "sample_labels": len(groups),
        "automatic_qc_pass": int(report["signal_pass"].sum()),
        "labels_with_passing_trace": int(report["highest_snr_passing_trace_for_label"].sum()),
        "labels_without_passing_trace": sorted(set(groups) - set(report.loc[report["signal_pass"], "sample_label"])),
        "manual_qc": "Pending review of current batch",
        "identity": "Original sample labels; sequences and terminal modifications unverified",
        "selection": "All spectra preserved; highest-SNR passing trace flagged within each sample label",
        "metadata": "See original exports; fixed historical pilot metadata not assigned",
        "undefined_normalization": "NaN bins from flat traces are masked invalid",
    }
    (args.data_output / "metadata.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    apply_manuscript_style(ROOT)
    plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "custom",
                         "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.cal": "Arial"})
    with PdfPages(args.figure_output / "raw_vs_processed.pdf") as pdf:
        for number, (label, traces) in enumerate(groups.items(), 1):
            fig = comparison_figure(label, traces, processed[label])
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", DISPLAY_NAMES.get(label, label)).strip("_")
            fig.savefig(samples / f"{number:02d}_{slug}.png", dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
    items = list(processed.items())
    pages = (len(items) + 11) // 12
    with PdfPages(args.figure_output / "processed_overview.pdf") as pdf:
        for page in range(pages):
            fig = overview_figure(items[page * 12:(page + 1) * 12], page + 1, pages)
            fig.suptitle(f"Raman spectra · historical v7 preprocessing · {page + 1}/{pages}",
                         fontsize=16, y=0.985)
            fig.supylabel("Normalized intensity", fontsize=13, x=0.008)
            for ax in fig.axes:
                ax.set_ylim(-0.04, 1.12)
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            fig.savefig(args.figure_output / f"processed_overview_{page + 1:02d}.png", dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Figures saved to {args.figure_output}", flush=True)


if __name__ == "__main__":
    main()
