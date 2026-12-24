#!/usr/bin/env python3
"""Compare raw-v6 experimental spectra with the matched DFT spectra."""

import argparse
import pickle
from pathlib import Path

import lmdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from tqdm import tqdm


GRID = np.linspace(400.0, 4000.0, 1024)
RDLogger.DisableLog("rdApp.*")


def read_lmdb(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                    readahead=False, max_readers=1)
    try:
        with env.begin() as txn:
            length = pickle.loads(txn.get(b"length"))
            for index in range(length):
                yield pickle.loads(txn.get(str(index).encode("ascii")))
    finally:
        env.close()


def canonical_inchi(record):
    if record.get("inchi"):
        return record["inchi"]
    value = record.get("smiles") or record.get("kekule_smiles")
    try:
        molecule = Chem.MolFromSmiles(value) if value else None
        return Chem.MolToInchi(molecule) if molecule is not None else None
    except Exception:
        return None


def theory_index(path):
    result = {}
    for record in tqdm(read_lmdb(path), desc="Index DFT spectra"):
        inchi = canonical_inchi(record)
        source = record.get("source")
        if inchi and source:
            result.setdefault((source, inchi), {
                "ir": np.asarray(record["ir"], dtype=np.float64),
                "raman": np.asarray(record["raman"], dtype=np.float64),
            })
    return result


def experimental_records(raw_dir):
    nist = pd.read_parquet(raw_dir / "nist_exp.parquet").to_dict("records")
    yield from nist
    yield from read_lmdb(raw_dir / "sdbs_exp.lmdb")


def normalize(values, mask):
    values = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)
    values = np.maximum(values, 0.0) * mask
    total = values.sum()
    return values / total if total > 0 else values


def metrics(theory, experiment, mask):
    mask = np.asarray(mask, dtype=bool)
    theory = np.nan_to_num(np.asarray(theory), nan=0.0)
    experiment = np.nan_to_num(np.asarray(experiment), nan=0.0)
    valid = mask & np.isfinite(theory) & np.isfinite(experiment)
    denominator = np.linalg.norm(theory[valid]) * np.linalg.norm(experiment[valid])
    cosine = np.dot(theory[valid], experiment[valid]) / denominator if denominator else np.nan
    p = normalize(theory, valid)
    q = normalize(experiment, valid)
    wasserstein = np.abs(np.cumsum(p) - np.cumsum(q)).sum() * (GRID[1] - GRID[0])
    return float(cosine), float(wasserstein)


def collect(raw_dir, index):
    rows, spectra = [], {}
    for record in tqdm(experimental_records(raw_dir), total=60958,
                       desc="Compare experiment with DFT"):
        source = record.get("source")
        modality = record.get("modality") or record.get("spec_type")
        key = (source, record.get("inchi"))
        if modality not in {"ir", "raman"} or key not in index:
            continue
        experiment = np.asarray(record.get("spectrum"), dtype=np.float64)
        mask = np.asarray(record.get("mask", np.isfinite(experiment)), dtype=bool)
        theory = index[key][modality]
        cosine, wasserstein = metrics(theory, experiment, mask)
        experimental_id = record.get("experimental_id", str(len(rows)))
        rows.append({
            "experimental_id": experimental_id,
            "source": source,
            "modality": modality,
            "signal_pass": bool(record.get("signal_pass", True)),
            "ai_read_pass": bool(record.get("ai_read_pass", True)),
            "qc_flags": "|".join(record.get("qc_flags", [])),
            "cosine": cosine,
            "wasserstein_cm1": wasserstein,
        })
        spectra[experimental_id] = (theory, experiment, mask)
    return pd.DataFrame(rows), spectra


def group_name(source, modality):
    return f"{source.upper()} {modality.upper()}"


def plot_distributions(frame, destination):
    groups = list(frame.groupby(["source", "modality"], sort=False))
    colors = {True: "#2878B5", False: "#D9534F"}
    fig, axes = plt.subplots(len(groups), 2, figsize=(12, 3.2 * len(groups)),
                             squeeze=False)
    for row, ((source, modality), group) in enumerate(groups):
        name = group_name(source, modality)
        for passed in (True, False):
            values = group[group.signal_pass == passed]
            if len(values) < 2:
                continue
            suffix = "pass" if passed else "fail"
            axes[row, 0].hist(values.cosine.dropna(), bins=50, density=True,
                              histtype="step", linewidth=1.8,
                              color=colors[passed], label=f"QC {suffix}")
            axes[row, 1].hist(values.wasserstein_cm1.dropna(), bins=50,
                              density=True, histtype="step", linewidth=1.8,
                              color=colors[passed], label=f"QC {suffix}")
        axes[row, 0].set_ylabel(f"{name}\nDensity")
        axes[row, 0].legend(fontsize=8, frameon=False)
        for axis in axes[row]:
            axis.grid(alpha=0.18)
    axes[-1, 0].set_xlabel("DFT–experiment cosine (higher is better)")
    axes[-1, 1].set_xlabel("CDF / Wasserstein-1 distance (cm⁻¹; lower is better)")
    fig.suptitle("ExpSpec raw-v6 similarity to matched DFT spectra", fontsize=15)
    fig.tight_layout()
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_examples(frame, spectra, destination):
    groups = list(frame.groupby(["source", "modality"], sort=False))
    fig, axes = plt.subplots(len(groups), 3, figsize=(15, 3.25 * len(groups)),
                             sharex=True, sharey=True, squeeze=False)
    quantiles = (0.9, 0.5, 0.1)
    labels = ("High similarity", "Median similarity", "Low similarity")
    for row_index, ((source, modality), group) in enumerate(groups):
        passed = group[group.signal_pass & group.cosine.notna()].sort_values("cosine")
        for column, (quantile, label) in enumerate(zip(quantiles, labels)):
            target = passed.cosine.quantile(quantile)
            sample = passed.iloc[(passed.cosine - target).abs().argmin()]
            theory, experiment, mask = spectra[sample.experimental_id]
            axis = axes[row_index, column]
            exp_plot = np.where(mask, experiment, np.nan)
            axis.fill_between(GRID, 0, exp_plot, color="#B7D4EA", alpha=0.72,
                              label="Experiment")
            axis.plot(GRID, theory, color="#D1495B", linestyle="--",
                      linewidth=1.4, label="DFT")
            axis.set_title(
                f"{label}\ncos={sample.cosine:.3f}, W1={sample.wasserstein_cm1:.0f} cm⁻¹",
                fontsize=10)
            axis.text(0.02, 0.96,
                      f"{group_name(source, modality)}\n"
                      f"{str(sample.experimental_id)[:34]}",
                      transform=axis.transAxes, va="top", fontsize=8)
            axis.grid(alpha=0.15)
            if row_index == len(groups) - 1:
                axis.set_xlabel("Wavenumber (cm⁻¹)")
            if column == 0:
                axis.set_ylabel("Normalized intensity")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper center")
    fig.suptitle("Representative raw-v6 experimental and DFT spectra", fontsize=15)
    fig.tight_layout()
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path,
                        default=Path("datasets/expspec/raw_v6"))
    parser.add_argument("--theory-lmdb", type=Path,
                        default=Path("datasets/expspec/staging/records.lmdb"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/plots/harmospec_audit/dft"),
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame, spectra = collect(args.raw_dir, theory_index(args.theory_lmdb))
    report = args.raw_dir / "dft_similarity.csv"
    frame.to_csv(report, index=False)
    summary = frame.groupby(["source", "modality", "signal_pass"])[
        ["cosine", "wasserstein_cm1"]].agg(["count", "mean", "median", "std"])
    summary.to_csv(args.raw_dir / "dft_similarity_summary.csv")
    print(summary.round(4).to_string())
    print(f"Matched {len(frame)} spectra; report: {report}")

    plot_distributions(frame, args.output_dir / "expspec_v6_dft_similarity.png")
    plot_examples(frame, spectra, args.output_dir / "expspec_v6_dft_examples.png")
    print(f"Figures written to {args.output_dir}")


if __name__ == "__main__":
    main()
