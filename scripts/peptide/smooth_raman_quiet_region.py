"""Preview local SG smoothing of averaged peptide Raman spectra.

Keep the historical normalization and masks. Blend SG(31,3) into 1900–2800
cm^-1 with 50 cm^-1 cosine transitions inside both boundaries. This is a
derived preprocessing variant, not a change to the training dataset.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from publication.plotting.style import MAIN_PALETTE, apply_manuscript_style


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets/peptide-upload-20261117/raman_averaged_v7/spectra_selected.npz"
OUTPUT = ROOT / "datasets/peptide-upload-20261117/raman_averaged_v7_local_sg31"
FIGURES = ROOT / "publication/generated/peptide_upload_20261117/raman_averaged_v7_local_sg31"
DISPLAY_NAMES = {"胰岛素": "Insulin"}


def smooth_region(grid, spectra, masks, *, lower, upper, transition, window, order):
    if not 0 < transition <= (upper - lower) / 2:
        raise ValueError("Transition must fit within half the selected region")
    if window % 2 != 1 or not 0 <= order < window:
        raise ValueError("Use an odd SG window larger than the polynomial order")
    if not np.allclose(np.diff(grid), np.diff(grid)[0]) or np.diff(grid)[0] <= 0:
        raise ValueError("SG requires an increasing uniform grid")
    inside = (grid >= lower) & (grid <= upper)
    distance = np.minimum(grid - lower, upper - grid)
    weight = (1 - np.cos(np.pi * np.clip(distance / transition, 0, 1))) / 2
    result = spectra.copy()
    for index, (spectrum, mask) in enumerate(zip(spectra, masks)):
        valid = inside & mask & np.isfinite(spectrum)
        positions = np.flatnonzero(valid)
        for segment in np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1):
            if len(segment) < window:
                continue
            filtered = np.maximum(savgol_filter(spectrum[segment], window, order), 0)
            result[index, segment] = ((1 - weight[segment]) * spectrum[segment]
                                      + weight[segment] * filtered)
    return result, weight


def summarize(grid, before, after, masks, labels, lower, upper):
    rows = []
    for index, label in enumerate(labels):
        valid = masks[index] & (grid >= lower) & (grid <= upper)
        pairs = valid[:-1] & valid[1:]
        row = {"sample_label": label, "valid_region_points": int(valid.sum())}
        for name, values in [("before", before[index]), ("after", after[index])]:
            row[f"region_rms_{name}"] = float(np.sqrt(np.mean(values[valid] ** 2)))
            row[f"adjacent_difference_rms_{name}"] = float(
                np.sqrt(np.mean(np.diff(values)[pairs] ** 2)))
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_figure(grid, before, after, masks, labels, indices, args):
    fig, axes = plt.subplots(len(indices), 2, figsize=(13, 3.1 * len(indices) + 0.6),
                             squeeze=False)
    fig.subplots_adjust(left=.075, right=.985, bottom=.08, top=.91,
                        wspace=.23, hspace=.48)
    for row, index in enumerate(indices):
        old = np.where(masks[index], before[index], np.nan)
        new = np.where(masks[index], after[index], np.nan)
        for column, limits in enumerate([(400, 3200), (1850, 2850)]):
            ax = axes[row, column]
            ax.plot(grid, old, color=MAIN_PALETTE["gray"], alpha=.65, lw=1,
                    label="Weighted average + v7 preprocessing")
            ax.plot(grid, new, color=MAIN_PALETTE["blue"], lw=1.2,
                    label=f"Additional local SG({args.window},{args.order})")
            for edge in (args.lower, args.upper):
                ax.axvline(edge, color="#BBBBBB", lw=.7, ls=":")
            ax.set_xlim(*limits)
            visible = (grid >= limits[0]) & (grid <= limits[1]) & masks[index]
            peak = float(np.nanmax(np.r_[old[visible], new[visible]]))
            ax.set_ylim(-.04 * max(peak, .01), 1.12 * max(peak, .01))
            label = DISPLAY_NAMES.get(str(labels[index]), str(labels[index]))
            ax.set_title(label + (" · full spectrum" if column == 0 else " · local detail"),
                         loc="left", fontsize=12)
            ax.set_xlabel(r"Wavenumber (cm$^{-1}$)", fontsize=11)
            ax.set_ylabel("Normalized intensity", fontsize=11)
            ax.tick_params(labelsize=9)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--lower", type=float, default=1900)
    parser.add_argument("--upper", type=float, default=2800)
    parser.add_argument("--transition", type=float, default=50)
    parser.add_argument("--window", type=int, default=31)
    parser.add_argument("--order", type=int, default=3)
    args = parser.parse_args()
    with np.load(args.source, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    grid, before, masks, labels = [arrays[key] for key in
                                   ("grid", "spectra", "masks", "sample_labels")]
    if before.shape != masks.shape or before.shape != (len(labels), len(grid)):
        raise ValueError("Spectra, masks and labels must align")
    if not np.isfinite(before[masks]).all():
        raise ValueError("Valid input points must be finite")
    after, blend = smooth_region(grid, before, masks, lower=args.lower, upper=args.upper,
                                 transition=args.transition, window=args.window, order=args.order)
    unchanged = (grid <= args.lower) | (grid >= args.upper)
    assert np.array_equal(before[:, unchanged], after[:, unchanged], equal_nan=True)
    assert np.array_equal(before[~masks], after[~masks], equal_nan=True)
    report = summarize(grid, before, after, masks, labels, args.lower, args.upper)
    for path in (args.output, args.figures):
        path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "spectra_selected.npz", **{**arrays, "spectra": after})
    report.to_csv(args.output / "region_comparison.csv", index=False)
    preview = report.nlargest(3, "adjacent_difference_rms_before").index.to_numpy()
    metadata = {
        "source": str(args.source),
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "samples": len(labels), "region_cm1": [args.lower, args.upper],
        "sg_window_points": args.window, "sg_order": args.order,
        "window_span_cm1": float((args.window - 1) * np.diff(grid)[0]),
        "cosine_transition_cm1": args.transition,
        "processing": "Local SG after v7 normalization; nonnegative filtered component; no renormalization",
        "outside_region_unchanged": True, "masks_unchanged": True,
        "training_dataset_replaced": False,
        "preview_selection": "Three largest pre-smoothing adjacent-difference RMS values in the region",
        "preview_labels": labels[preview].tolist(),
        "median_adjacent_difference_rms_before": float(report.adjacent_difference_rms_before.median()),
        "median_adjacent_difference_rms_after": float(report.adjacent_difference_rms_after.median()),
        "median_region_rms_before": float(report.region_rms_before.median()),
        "median_region_rms_after": float(report.region_rms_after.median()),
        "metric_note": "Roughness and signal RMS, not measured noise or training loss",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    apply_manuscript_style(ROOT)
    with PdfPages(args.figures / "all_samples_comparison.pdf") as pdf:
        for start in range(0, len(labels), 3):
            fig = comparison_figure(grid, before, after, masks, labels,
                                    range(start, min(start + 3, len(labels))), args)
            pdf.savefig(fig)
            plt.close(fig)
    fig = comparison_figure(grid, before, after, masks, labels, preview, args)
    fig.savefig(args.figures / "quiet_region_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
