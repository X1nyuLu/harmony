#!/usr/bin/env python3
"""Ten-shot peptide Raman fine-tuning from a HarmoSpec HarmoNet checkpoint."""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import lmdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from regression_eval import compute_metrics, load_model, print_metrics
from scripts.peptide.common import (
    add_gaussian_log_arguments,
    make_split,
    prepare_samples,
)
from utils.metadata import MetadataCollater
from utils.dataloader import ExpSpecDataset


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Fine-tune HarmoNet on amino-acid controls plus a "
                     "few-shot peptide Raman support set"))
    parser.add_argument("--ckpt", required=True)
    parser.add_argument(
        "--prepared-dir", type=Path, default=None,
        help=("Prepared peptide LMDB bundle from build_dataset.py. When set, "
              "Gaussian logs are not parsed again."))
    parser.add_argument("--peptide-dir", default="datasets/peptide-raman-v7")
    add_gaussian_log_arguments(parser)
    parser.add_argument("--metadata-dir", default="datasets/harmospec-v2")
    parser.add_argument(
        "--output-dir",
        default="results/peptide_finetune_controls_plus_10shot")
    parser.add_argument(
        "--shots", type=int, default=10,
        help=("Number of peptide spectra in the support set. All usable "
              "amino-acid controls are added to training independently."))
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument(
        "--split-strategy", choices=("structure", "random"),
        default="structure",
        help=("Use deterministic farthest-point peptide support selection "
              "(default), or sample peptide support records at random. "
              "Amino-acid controls are always training-only."))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--tune", choices=("head", "last2", "full"), default="last2",
        help="Train output head only, last two Transformer blocks, or all parameters")
    parser.add_argument("--raman-fwhm", type=float, default=12.0)
    parser.add_argument("--theory-wavelength-nm", type=float, default=785.0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_data(args):
    if args.prepared_dir is not None:
        return load_prepared_data(args.prepared_dir)
    options = SimpleNamespace(
        peptide_dir=args.peptide_dir,
        g16_dirs=args.g16_dirs,
        metadata_dir=args.metadata_dir,
        sample_class="all",
        raman_fwhm=args.raman_fwhm,
        theory_wavelength_nm=args.theory_wavelength_nm,
    )
    return prepare_samples(options)


def load_prepared_data(prepared_dir):
    """Load the immutable all-record LMDB while retaining analysis fields."""
    prepared_dir = Path(prepared_dir)
    lmdb_path = prepared_dir / "all.lmdb"
    dataset = ExpSpecDataset(str(lmdb_path))
    env = lmdb.open(
        str(lmdb_path), subdir=False, readonly=True, lock=False,
        readahead=False, max_readers=4)
    rows = []
    try:
        with env.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            if length != len(dataset):
                raise ValueError("Prepared LMDB length metadata is inconsistent")
            for index in range(length):
                record = pickle.loads(
                    transaction.get(str(index).encode("ascii")))
                sample = dataset[index]
                rows.append({
                    "sample_index": index,
                    "sample_id": record["experimental_id"],
                    "sequence": record["sequence"],
                    "sequence_length": record["sequence_length"],
                    "sample_class": record["sample_class"],
                    "smiles": record["smiles"],
                    "g16_log": record["g16_log"],
                    "g16_source": record["g16_source"],
                    "num_atoms_g16": len(record["atomic_numbers"]),
                    "num_heavy_atoms_graph": int(
                        sample.graph_atomic_numbers.gt(1).sum()),
                    "num_modes": len(record["mode_frequency"]),
                    "num_imaginary_modes": record["num_imaginary_modes"],
                    "dft_raman": np.asarray(record["raman"], dtype=np.float32),
                    "experiment": np.asarray(
                        record["exp_raman"], dtype=np.float32),
                    "mask": np.asarray(record["mask"], dtype=bool),
                })
    finally:
        env.close()
    grid = np.load(prepared_dir / "grid.npy").astype(np.float32)
    coverage = pd.read_csv(prepared_dir / "coverage.csv")
    samples = [dataset[index] for index in range(len(dataset))]
    return grid, samples, rows, coverage


def configure_trainable(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = []
    if mode == "head":
        modules = [model.final_norm, model.output_head]
    elif mode == "last2":
        modules = [*model.blocks[-2:], model.final_norm, model.output_head]
    elif mode == "full":
        modules = [model]
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def predict(model, samples, collater, device, batch_size):
    loader = DataLoader(
        samples, batch_size=batch_size, shuffle=False, collate_fn=collater)
    prediction = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            output = model(batch.to(device), return_loss=False)
            prediction.append(output["hidden_states"].cpu().numpy())
    return np.concatenate(prediction)


def train(model, samples, collater, args):
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        samples, batch_size=args.batch_size, shuffle=True,
        collate_fn=collater, generator=generator)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1))
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(batch.to(args.device), return_loss=True)
            loss = output["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        mean_loss = float(np.mean(losses))
        history.append({
            "epoch": epoch,
            "train_loss": mean_loss,
            "lr": optimizer.param_groups[0]["lr"],
        })
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            print(f"Epoch {epoch + 1:3d}/{args.epochs}: train_loss={mean_loss:.7f}")
    return pd.DataFrame(history)


def metric_frame(rows, before, after):
    experiment = np.stack([row["experiment"] for row in rows])
    mask = np.stack([row["mask"] for row in rows])
    dft = np.stack([row["dft_raman"] for row in rows])
    metrics = {
        "dft": compute_metrics(dft, experiment, mask),
        "before": compute_metrics(before, experiment, mask),
        "after": compute_metrics(after, experiment, mask),
    }
    frame = pd.DataFrame({
        "sample_id": [row["sample_id"] for row in rows],
        "sequence": [row["sequence"] for row in rows],
        "sequence_length": [row["sequence_length"] for row in rows],
        "num_heavy_atoms_graph": [row["num_heavy_atoms_graph"] for row in rows],
    })
    for prefix, values in metrics.items():
        for name, vector in values.items():
            frame[f"{prefix}_{name}"] = vector
    frame["finetune_cosine_gain"] = frame["after_cosine"] - frame["before_cosine"]
    return frame, metrics


def plot_heldout(grid, rows, before, after, output):
    fig, axes = plt.subplots(len(rows), 1, figsize=(13, 2.7 * len(rows)),
                             sharex=True, squeeze=False)
    for axis, row, pred_before, pred_after in zip(
            axes.flat, rows, before, after):
        valid = row["mask"]
        x = grid[valid]
        curves = [
            row["experiment"][valid], row["dft_raman"][valid],
            pred_before[valid], pred_after[valid],
        ]
        curves = [curve / max(float(np.nanmax(curve)), 1e-8) for curve in curves]
        exp, dft, zero, tuned = curves
        axis.fill_between(x, exp, color="#B0B0B0", alpha=0.55,
                          label="Experiment")
        axis.plot(x, dft, color="#2166AC", linestyle=(0, (5, 3)),
                  linewidth=1.2, label="785-nm DFT")
        axis.plot(x, zero, color="#E08214", linewidth=1.4,
                  label="Zero-shot")
        axis.plot(x, tuned, color="#B2182B", linewidth=1.8,
                  label="10-shot fine-tuned")
        axis.set_title(row["sequence"], loc="left", weight="bold")
        axis.set_ylim(0, 1.08)
        axis.grid(alpha=0.18)
    axes[-1, 0].set_xlabel("Wavenumber (cm$^{-1}$)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.995),
               ncol=4, frameon=False)
    fig.suptitle("Held-out peptide Raman transfer", x=0.04, ha="left",
                 fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid, samples, rows, coverage = prepare_data(args)
    if len(samples) <= args.shots:
        raise ValueError(
            f"Need more than {args.shots} usable samples; found {len(samples)}")

    train_indices, test_indices, test_neighbors = make_split(
        rows, args.shots, args.split_strategy, args.seed)
    train_index_set = set(train_indices)
    train_samples = [samples[index] for index in train_indices]
    test_samples = [samples[index] for index in test_indices]
    train_rows = [rows[index] for index in train_indices]
    test_rows = [rows[index] for index in test_indices]
    split_records = []
    for index, row in enumerate(rows):
        record = {
            "sequence": row["sequence"],
            "sample_class": row["sample_class"],
            "g16_source": row["g16_source"],
            "split": "train" if index in train_index_set else "test",
            "nearest_train_sequence": "",
            "max_train_tanimoto": np.nan,
        }
        record.update(test_neighbors.get(index, {}))
        split_records.append(record)
    split = pd.DataFrame(split_records)
    split.to_csv(output_dir / "split.csv", index=False)
    coverage.to_csv(output_dir / "coverage.csv", index=False)

    metadata_dir = args.prepared_dir or args.metadata_dir
    collater = MetadataCollater(metadata_dir)
    model = load_model(args.ckpt, device)
    trainable, total = configure_trainable(model, args.tune)
    print(f"Trainable parameters: {trainable:,}/{total:,} ({trainable/total:.1%})")
    before_train = predict(model, train_samples, collater, device, args.batch_size)
    before_test = predict(model, test_samples, collater, device, args.batch_size)
    history = train(model, train_samples, collater, args)
    after_train = predict(model, train_samples, collater, device, args.batch_size)
    after_test = predict(model, test_samples, collater, device, args.batch_size)

    train_frame, train_metrics = metric_frame(train_rows, before_train, after_train)
    test_frame, test_metrics = metric_frame(test_rows, before_test, after_test)
    train_frame.to_csv(output_dir / "train_metrics.csv", index=False)
    test_frame.to_csv(output_dir / "heldout_metrics.csv", index=False)
    history.to_csv(output_dir / "training_history.csv", index=False)
    torch.save({
        "model": model.state_dict(), "source_checkpoint": args.ckpt,
        "shots": args.shots, "seed": args.seed, "tune": args.tune,
        "epochs": args.epochs,
    }, output_dir / "finetuned.pth")
    np.savez_compressed(
        output_dir / "heldout_predictions.npz", grid=grid,
        before=before_test, after=after_test,
        experiment=np.stack([row["experiment"] for row in test_rows]),
        dft=np.stack([row["dft_raman"] for row in test_rows]),
        mask=np.stack([row["mask"] for row in test_rows]),
        sequence=test_frame["sequence"].to_numpy())
    plot_heldout(
        grid, test_rows, before_test, after_test,
        output_dir / "heldout_spectra.png")

    print("\nHeld-out before fine-tuning:")
    before_summary = print_metrics(
        test_metrics["before"], "Zero-shot", len(grid))
    print("\nHeld-out after fine-tuning:")
    after_summary = print_metrics(
        test_metrics["after"], "10-shot fine-tuned", len(grid))
    report = {
        "source_checkpoint": str(Path(args.ckpt).resolve()),
        "seed": args.seed,
        "split_strategy": args.split_strategy,
        "peptide_shots": args.shots,
        "amino_acid_controls": sum(
            row["sample_class"] == "amino_acid_control"
            for row in train_rows),
        "total_training_samples": len(train_samples),
        "heldout": len(test_samples),
        "heldout_sample_class": "peptide",
        "gaussian_log_sources": {
            source: sum(row["g16_source"] == source for row in rows)
            for source in sorted({row["g16_source"] for row in rows})
        },
        "train_sequences": [row["sequence"] for row in train_rows],
        "heldout_sequences": [row["sequence"] for row in test_rows],
        "all_observed_residues": sorted(set(
            "".join(row["sequence"] for row in rows))),
        "training_residues": sorted(set(
            "".join(row["sequence"] for row in train_rows))),
        "missing_training_residues": sorted(
            set("".join(row["sequence"] for row in rows))
            - set("".join(row["sequence"] for row in train_rows))),
        "heldout_max_train_tanimoto": {
            rows[index]["sequence"]: test_neighbors[index]["max_train_tanimoto"]
            for index in test_indices if index in test_neighbors
        },
        "tune": args.tune,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "epochs": args.epochs,
        "lr": args.lr,
        "theory_wavelength_nm": args.theory_wavelength_nm,
        "heldout_cosine_before": before_summary["cosine"],
        "heldout_cosine_after": after_summary["cosine"],
        "heldout_cosine_gain": (
            after_summary["cosine"] - before_summary["cosine"]),
        "train_cosine_before": float(
            np.nanmean(train_metrics["before"]["cosine"])),
        "train_cosine_after": float(
            np.nanmean(train_metrics["after"]["cosine"])),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
