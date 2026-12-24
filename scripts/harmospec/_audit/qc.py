#!/usr/bin/env python3
"""Visualize ExpSpec v3 QC statistics and representative cleaned spectra."""

import argparse
import ast
import pickle
from collections import Counter
from pathlib import Path

import lmdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


GRID = np.linspace(400.0, 4000.0, 1024)
CATEGORIES = (
    ("IR · clean", "ir", lambda frame: frame.signal_pass & frame.qc_flags.eq("[]")),
    ("IR · low confidence", "ir",
     lambda frame: frame.qc_flags.str.contains("low_trace_confidence", na=False)),
    ("IR · high edge (diagnostic only)", "ir",
     lambda frame: frame.signal_pass & frame.qc_flags.str.contains(
         "high_edge_amplitude", na=False)),
    ("Raman · clean", "raman",
     lambda frame: frame.signal_pass & frame.qc_flags.eq("[]")),
)


def read_lmdb(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                    readahead=False)
    records = {}
    with env.begin() as txn:
        length = pickle.loads(txn.get(b"length"))
        for index in range(length):
            record = pickle.loads(txn.get(str(index).encode("ascii")))
            records[record["experimental_id"]] = record
    env.close()
    return records


def sample_ids(frame, modality, selector, count, rng):
    candidates = frame[frame.modality.eq(modality) & selector(frame)]
    candidates = candidates[candidates.experimental_id.notna()]
    count = min(count, len(candidates))
    if count == 0:
        return []
    return rng.choice(candidates.experimental_id.to_numpy(), count,
                      replace=False)


def plot_samples(qc, records, output, seed, count, version):
    rng = np.random.default_rng(seed)
    figure, axes = plt.subplots(len(CATEGORIES), count, figsize=(4.3 * count, 10),
                                sharex=True, sharey=True)
    for row, (label, modality, selector) in enumerate(CATEGORIES):
        identifiers = sample_ids(qc, modality, selector, count, rng)
        for column in range(count):
            axis = axes[row, column]
            if column >= len(identifiers):
                axis.axis("off")
                axis.text(0.5, 0.5, "No valid records\nfor this category",
                          ha="center", va="center", transform=axis.transAxes,
                          fontsize=11)
                continue
            identifier = identifiers[column]
            record = records[identifier]
            spectrum = np.asarray(record["spectrum"], dtype=float)
            mask = np.asarray(record["mask"], dtype=bool)
            axis.plot(GRID[mask], spectrum[mask], color="#c84d44", lw=1.35)
            axis.fill_between(GRID[mask], 0, spectrum[mask], color="#e9958d",
                              alpha=0.22)
            axis.set_title(
                f"SDBS {record['file_id']} · {record.get('condition', '')}\n"
                f"conf={record['trace_confidence']:.2f}, "
                f"edge={record['edge_amplitude']:.2f}", fontsize=9)
            axis.grid(alpha=0.16)
            if column == 0:
                axis.set_ylabel(f"{label}\nNormalized intensity")
            if row == len(CATEGORIES) - 1:
                axis.set_xlabel("Wavenumber (cm⁻¹)")
    figure.suptitle(f"ExpSpec {version}: representative SDBS preprocessing outcomes",
                    fontsize=15)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_dashboard(qc, output, version):
    successful = qc[qc.ai_read_pass].copy()
    flag_counts = Counter()
    for value in qc.qc_flags.fillna("[]"):
        try:
            flag_counts.update(ast.literal_eval(value))
        except (SyntaxError, ValueError):
            flag_counts[value] += 1
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    grouped = qc.groupby("modality")[["ai_read_pass", "signal_pass"]].mean()
    grouped.plot.bar(ax=axes[0], color=["#4776b4", "#d05a4e"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Pass rate")
    axes[0].set_xlabel("")
    axes[0].legend(["AI-readable", "Signal QC"])
    names, values = zip(*flag_counts.most_common(6))
    axes[1].barh(names[::-1], values[::-1], color="#8c6bb1")
    axes[1].set_xlabel("Spectra")
    axes[1].set_title("Most frequent QC flags")
    for modality, color in (("ir", "#3478a8"), ("raman", "#d17b34")):
        values = successful.loc[successful.modality.eq(modality),
                                "trace_confidence"].dropna()
        if values.empty:
            continue
        axes[2].hist(values, bins=30, density=True, alpha=0.55,
                     label=modality.upper(), color=color)
    axes[2].axvline(0.75, color="black", ls="--", lw=1, label="QC threshold")
    axes[2].set_xlabel("Trace confidence")
    axes[2].set_ylabel("Density")
    axes[2].legend()
    figure.suptitle(f"ExpSpec {version} SDBS quality-control summary", fontsize=15)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=Path("datasets/expspec/raw_v3"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/plots/harmospec_audit/qc"),
    )
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--samples-per-category", type=int, default=3)
    args = parser.parse_args(argv)
    qc = pd.read_csv(args.input_dir / "qc_report.csv", low_memory=False)
    sdbs_qc = qc[qc.source.eq("sdbs")].copy()
    records = read_lmdb(args.input_dir / "sdbs_exp.lmdb")
    version = args.input_dir.name.replace("raw_", "")
    stem = f"expspec_{version}"
    plot_dashboard(sdbs_qc, args.output_dir / f"{stem}_qc_dashboard.png", version)
    plot_samples(sdbs_qc, records, args.output_dir / f"{stem}_qc_samples.png",
                 args.seed, args.samples_per_category, version)
    print(f"Wrote QC figures to {args.output_dir}")


if __name__ == "__main__":
    main()
