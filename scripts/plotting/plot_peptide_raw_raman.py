#!/usr/bin/env python3
"""Inspect uploaded Raman exports at native sampling and intensity.

Read the audited Raman files from their original archives. Plot every trace,
grouping replicate suffixes under the original sample name. Individual pages
show full acquisition support and a 400–3200 cm^-1 view. No smoothing, baseline
correction, clipping, interpolation, normalization or quality selection is used.
BWSpec intensity is the instrument-exported Dark Subtracted #1 column.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import MAIN_PALETTE, apply_manuscript_style


INPUT = ROOT / "datasets/peptide-upload-20261117"
OUTPUT = ROOT / "publication/generated/peptide_upload_20261117/raw_raman"
COLORS = list(MAIN_PALETTE.values())
DISPLAY_NAMES = {"胰岛素": "Insulin", "SP_0": "SP_0 (unassigned)"}
WINDOW = (400, 3200)


def member_name(info):
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("utf8")
    except UnicodeError:
        return info.filename


def read_spectrum(blob):
    lines = blob.decode("utf-8-sig").splitlines()
    headers = next((i for i, line in enumerate(lines)
                    if line.startswith("Pixel;")), None)
    if headers is not None:
        fields = [field.strip() for field in lines[headers].split(";")]
        columns = (fields.index("Raman Shift"), fields.index("Dark Subtracted #1"))
        data_lines = lines[headers + 1:]
    else:
        columns = (0, 1)
        data_lines = lines
    pairs = []
    for line in data_lines:
        fields = re.split(r"[;,\s]+", line.strip())
        if len(fields) <= max(columns):
            continue
        try:
            pair = [float(fields[column]) for column in columns]
        except ValueError:
            continue
        pairs.append(pair)
    data = np.asarray(pairs, dtype=float)
    if len(data) < 16 or not np.isfinite(data).all():
        raise ValueError("Invalid numeric Raman export")
    difference = np.diff(data[:, 0])
    if not (np.all(difference > 0) or np.all(difference < 0)):
        raise ValueError("Raman shift must be strictly monotonic")
    return data[:, 0], data[:, 1]


def load_inputs(source):
    with (source / "audit/spectra_inventory.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["modality"] == "Raman"]
    groups = defaultdict(list)
    identities = set()
    for archive_name in sorted({row["archive"] for row in rows}):
        with zipfile.ZipFile(source / "raw" / archive_name) as archive:
            members = {member_name(info): info for info in archive.infolist()}
            for row in rows:
                if row["archive"] != archive_name:
                    continue
                identity = (archive_name, row["path"])
                if identity in identities:
                    raise ValueError(f"Duplicate inventory entry {identity}")
                identities.add(identity)
                blob = archive.read(members[row["path"]])
                if hashlib.sha256(blob).hexdigest() != row["sha256"]:
                    raise ValueError(f"Source changed since audit {identity}")
                x, y = read_spectrum(blob)
                label = re.sub(r"\(\d+\)$", "", row["label"]).strip()
                groups[label].append({**row, "x": x, "y": y})
    return dict(sorted(groups.items(), key=lambda item: item[0].casefold()))


def draw_spectra(ax, label, traces, window):
    for index, trace in enumerate(traces):
        ax.plot(trace["x"], trace["y"], color=COLORS[index % len(COLORS)],
                linestyle="-" if index < len(COLORS) else "--",
                linewidth=0.8, alpha=0.85, label=f"R{index + 1}")
    ax.set_xlim(*window)
    visible = np.concatenate([trace["y"][(trace["x"] >= window[0])
                                        & (trace["x"] <= window[1])]
                              for trace in traces])
    visible = visible[np.isfinite(visible)]
    if len(visible):
        low, high = float(visible.min()), float(visible.max())
    else:
        low, high = 0.0, 1.0
        ax.text(0.5, 0.5, "Flat signal\nNormalization undefined", transform=ax.transAxes,
                ha="center", va="center", fontsize=10)
    margin = max((high - low) * 0.07, 1.0)
    ax.set_ylim(low - margin, high + margin)
    ax.set_title(DISPLAY_NAMES.get(label, label), loc="left", fontsize=12, pad=8)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.tick_params(labelsize=9)
    ax.grid(axis="y", color="#dddddd", linewidth=0.5, alpha=0.6)
    ax.legend(loc="upper right", frameon=False, ncol=min(3, len(traces)),
              fontsize=8, handlelength=1.5, columnspacing=0.7)


def individual_figure(label, traces):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.16, top=0.87, wspace=0.23)
    support = (min(trace["x"].min() for trace in traces),
               max(trace["x"].max() for trace in traces))
    for ax, window, title in zip(axes, (support, WINDOW),
                                ("Full acquisition range", "400–3200 cm$^{-1}$")):
        draw_spectra(ax, label, traces, window)
        ax.set_title(title, loc="right", fontsize=10, pad=8)
        ax.set_xlabel("Raman shift (cm$^{-1}$)", fontsize=11)
        ax.set_ylabel("Exported intensity (counts)", fontsize=11)
    return fig


def overview_figure(items, page, pages):
    fig, axes = plt.subplots(4, 3, figsize=(15, 13))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.065, top=0.915,
                        hspace=0.52, wspace=0.28)
    for ax, (label, traces) in zip(axes.flat, items):
        draw_spectra(ax, label, traces, WINDOW)
        ax.set_xticks([400, 1000, 2000, 3000])
    for ax in list(axes.flat)[len(items):]:
        ax.set_visible(False)
    fig.suptitle(f"Uploaded Raman spectra · native intensities · {page}/{pages}",
                 fontsize=16, y=0.985)
    fig.supxlabel("Raman shift (cm$^{-1}$)", fontsize=13, y=0.015)
    fig.supylabel("Exported intensity (counts)", fontsize=13, x=0.008)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    groups = load_inputs(args.input)
    if not groups:
        raise ValueError("No Raman records found")
    args.output.mkdir(parents=True, exist_ok=True)
    individual = args.output / "samples"
    individual.mkdir(exist_ok=True)
    apply_manuscript_style(ROOT)
    plt.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "custom",
                         "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.cal": "Arial"})
    manifest = []
    with PdfPages(args.output / "all_samples.pdf") as pdf:
        for number, (label, traces) in enumerate(groups.items(), 1):
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", DISPLAY_NAMES.get(label, label)).strip("_")
            filename = f"{number:02d}_{slug}.png"
            fig = individual_figure(label, traces)
            fig.savefig(individual / filename, dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
            for replicate, trace in enumerate(traces, 1):
                manifest.append({"sample_label": label, "curve": f"R{replicate}",
                                 "archive": trace["archive"], "path": trace["path"],
                                 "format": trace["format"], "intensity_column": trace["intensity"],
                                 "sha256": trace["sha256"],
                                 "points": len(trace["x"]),
                                 "sample_png": f"samples/{filename}", "pdf_page": number})
    items = list(groups.items())
    pages = (len(items) + 11) // 12
    with PdfPages(args.output / "overview.pdf") as pdf:
        for page in range(pages):
            fig = overview_figure(items[page * 12:(page + 1) * 12], page + 1, pages)
            fig.savefig(args.output / f"overview_{page + 1:02d}.png", dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
    with (args.output / "trace_manifest.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    summary = {"sample_labels": len(groups), "spectra": len(manifest),
               "overview_pages": pages, "sample_pages": len(groups),
               "intensity": "Instrument-exported Dark Subtracted #1 where labelled; otherwise original two-column intensity",
               "processing": "Native arrays, no smoothing, baseline correction, resampling, clipping or normalization",
               "grouping": "Original labels with trailing replicate parentheses removed; sequence identities unverified",
               "overview_window_cm1": WINDOW, "individual_views": ["full acquisition", WINDOW]}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
