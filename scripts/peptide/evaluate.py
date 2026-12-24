#!/usr/bin/env python3
"""Zero-shot evaluation of a HarmoSpec-trained HarmoNet on peptide Raman data."""

from __future__ import annotations

import argparse
import lmdb
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from regression_eval import compute_metrics, load_model, print_metrics
from scripts.peptide.common import add_gaussian_log_arguments, prepare_samples
from utils.metadata import MetadataCollater


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen HarmoNet on peptide Raman spectra")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--peptide-dir", default="datasets/peptide-raman-v7")
    add_gaussian_log_arguments(parser)
    parser.add_argument("--metadata-dir", default="datasets/harmospec-v2")
    parser.add_argument("--train-lmdb", default="datasets/harmospec-v2/train.lmdb")
    parser.add_argument("--output-dir", default="results/peptide_zeroshot")
    parser.add_argument("--sample-class", choices=("peptide", "all"),
                        default="peptide")
    parser.add_argument("--raman-fwhm", type=float, default=12.0)
    parser.add_argument(
        "--theory-wavelength-nm", type=float, default=785.0,
        help="Incident wavelength used to construct the peptide Raman input")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def infer(model, samples, collater, device, batch_size):
    loader = DataLoader(
        samples, batch_size=batch_size, shuffle=False, collate_fn=collater)
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            output = model(batch.to(device), return_loss=False)
            predictions.append(output["hidden_states"].detach().cpu().numpy())
    return np.concatenate(predictions)


def add_metrics(frame, prefix, metrics):
    for name, values in metrics.items():
        frame[f"{prefix}_{name}"] = values


def audit_training_overlap(frame, train_lmdb):
    """Mark exact stereochemical canonical-SMILES overlap with training data."""
    targets = {}
    for sequence, smiles in zip(frame["sequence"], frame["smiles"]):
        molecule = Chem.MolFromSmiles(smiles)
        canonical = Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True)
        targets[canonical] = sequence
    found = set()
    env = lmdb.open(
        str(train_lmdb), subdir=False, readonly=True, lock=False,
        readahead=False)
    with env.begin() as transaction:
        length = pickle.loads(transaction.get(b"length"))
        for index in range(length):
            raw = transaction.get(str(index).encode())
            if raw is None:
                continue
            smiles = pickle.loads(raw).get("smiles")
            molecule = Chem.MolFromSmiles(smiles) if smiles else None
            if molecule is None:
                continue
            canonical = Chem.MolToSmiles(
                molecule, canonical=True, isomericSmiles=True)
            if canonical in targets:
                found.add(targets[canonical])
    env.close()
    frame["exact_smiles_seen_in_train"] = frame["sequence"].isin(found)
    return found


def plot_spectra(grid, rows, prediction, output):
    columns = 2
    plot_rows = int(math.ceil(len(rows) / columns))
    fig, axes = plt.subplots(plot_rows, columns, figsize=(15, 2.7 * plot_rows),
                             sharex=True, squeeze=False)
    for axis, row, pred in zip(axes.flat, rows, prediction):
        mask = row["mask"]
        x = grid[mask]
        exp = row["experiment"][mask]
        dft = row["dft_raman"][mask]
        pred = pred[mask]
        exp = exp / max(float(np.nanmax(exp)), 1e-8)
        dft = dft / max(float(np.nanmax(dft)), 1e-8)
        pred = pred / max(float(np.nanmax(pred)), 1e-8)
        axis.fill_between(x, exp, color="#A7A9AC", alpha=0.60,
                          label="Experiment")
        axis.plot(x, dft, color="#2166AC", linewidth=1.25,
                  linestyle=(0, (5, 3)), label="Harmonic DFT")
        axis.plot(x, pred, color="#C62828", linewidth=1.7,
                  label="Zero-shot HarmoNet")
        axis.set_title(row["sequence"], loc="left", fontsize=10, weight="bold")
        axis.set_ylim(0, 1.08)
        axis.grid(alpha=0.18)
    for axis in axes.flat[len(rows):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Wavenumber (cm$^{-1}$)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.995),
               ncol=3, frameon=False)
    fig.suptitle("Peptide Raman zero-shot predictions", fontsize=16,
                 weight="bold", x=0.03, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid, samples, rows, coverage = prepare_samples(args)
    coverage.to_csv(output_dir / "coverage.csv", index=False)
    if not samples:
        raise RuntimeError("No peptide has a usable Gaussian frequency log")

    model = load_model(args.ckpt, device)
    collater = MetadataCollater(args.metadata_dir)
    prediction = infer(model, samples, collater, device, args.batch_size)
    experiment = np.stack([row["experiment"] for row in rows])
    mask = np.stack([row["mask"] for row in rows])
    dft = np.stack([row["dft_raman"] for row in rows])
    prediction_metrics = compute_metrics(prediction, experiment, mask)
    dft_metrics = compute_metrics(dft, experiment, mask)
    print_metrics(dft_metrics, "Peptide harmonic DFT", len(grid))
    summary = print_metrics(
        prediction_metrics, "Peptide zero-shot HarmoNet", len(grid))

    frame = pd.DataFrame([{key: value for key, value in row.items()
                           if key not in {"dft_raman", "experiment", "mask"}}
                          for row in rows])
    add_metrics(frame, "dft", dft_metrics)
    add_metrics(frame, "prediction", prediction_metrics)
    frame["cosine_gain_vs_dft"] = (
        frame["prediction_cosine"] - frame["dft_cosine"])
    train_overlap = audit_training_overlap(frame, args.train_lmdb)
    frame.to_csv(output_dir / "per_sample.csv", index=False)
    np.savez_compressed(
        output_dir / "predictions.npz", grid=grid, prediction=prediction,
        experiment=experiment, dft=dft, mask=mask,
        sample_id=frame["sample_id"].to_numpy(),
        sequence=frame["sequence"].to_numpy())
    plot_spectra(grid, rows, prediction, output_dir / "spectra_grid.png")

    status_counts = coverage["status"].value_counts().to_dict()
    report = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "sample_class": args.sample_class,
        "eligible_records": int(len(coverage)),
        "status_counts": {key: int(value) for key, value in status_counts.items()},
        "evaluated_records": int(len(frame)),
        "exact_train_smiles_overlap": int(len(train_overlap)),
        "raman_fwhm_cm1": args.raman_fwhm,
        "theory_wavelength_nm": args.theory_wavelength_nm,
        "experimental_mask_max_cm1": float(grid[mask.any(axis=0)].max()),
        "dft_mean_cosine": float(np.nanmean(dft_metrics["cosine"])),
        "prediction_mean_cosine": summary["cosine"],
        "mean_cosine_gain_vs_dft": float(frame["cosine_gain_vs_dft"].mean()),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved zero-shot results to {output_dir}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
