#!/usr/bin/env python3
"""Build the peptide Raman few-shot fine-tuning LMDB bundle.

The builder joins the manually selected/cleaned 785-nm experimental spectra
with Gaussian harmonic calculations, freezes a structure-aware support split,
and stores self-contained records compatible with ``ExpSpecDataset`` and the
HarmoSpec metadata-v2 collater.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import lmdb
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pred_spectrum import lorenz_broadening
from scripts.peptide.common import (
    add_gaussian_log_arguments,
    make_split,
    metadata_payload,
    prepare_samples,
)
from utils.g16_vibration import parse_g16_frequency_log


METADATA_FILES = (
    "metadata_schema.json",
    "metadata_vocab.json",
    "metadata_train_stats.json",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--peptide-dir", type=Path, default=Path("datasets/peptide-raman-v7"))
    parser.add_argument(
        "--metadata-dir", type=Path, default=Path("datasets/harmospec-v2"))
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("datasets/peptide-raman-finetune-v1"))
    add_gaussian_log_arguments(parser)
    parser.add_argument("--shots", type=int, default=10)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument(
        "--split-strategy", choices=("structure", "random"),
        default="structure")
    parser.add_argument("--raman-fwhm", type=float, default=12.0)
    parser.add_argument("--ir-fwhm", type=float, default=12.0)
    parser.add_argument("--theory-wavelength-nm", type=float, default=785.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _normalize(values):
    values = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0)
    values = np.clip(values, 0.0, None)
    maximum = float(values.max(initial=0.0))
    return values / maximum if maximum > 0 else values


def _record(row, grid, ir_fwhm, theory_wavelength_nm):
    vibration = parse_g16_frequency_log(row["g16_log"])
    frequency = torch.as_tensor(vibration["mode_frequency"])
    ir_intensity = torch.as_tensor(vibration["mode_ir_intensity"])
    valid = torch.isfinite(frequency) & torch.isfinite(ir_intensity) & frequency.gt(0)
    ir = lorenz_broadening(
        frequency[valid], ir_intensity[valid], torch.as_tensor(grid),
        sigma=ir_fwhm,
    ).numpy()
    payload = row["metadata_record"]
    record = {
        "source": "peptide_raman",
        "experimental_id": row["sample_id"],
        "file_id": row["sample_id"],
        "sequence": row["sequence"],
        "sequence_length": row["sequence_length"],
        "sample_class": row["sample_class"],
        "smiles": row["smiles"],
        "modality": "raman",
        "ir": _normalize(ir),
        "raman": _normalize(row["dft_raman"]),
        "exp_raman": np.asarray(row["experiment"], dtype=np.float32),
        "mask": np.asarray(row["mask"], dtype=bool),
        "metadata_version": "harmospec-metadata-v2",
        "g16_log": row["g16_log"],
        "g16_source": row["g16_source"],
        "num_imaginary_modes": row["num_imaginary_modes"],
        "theory_wavelength_nm": float(theory_wavelength_nm),
    }
    for key in (
        "atomic_numbers", "coordinates", "atomic_masses", "hessian",
        "mode_id", "mode_frequency_raw", "mode_frequency",
        "mode_displacements", "mode_displacements_normalized",
        "mode_ir_intensity", "mode_raman_activity",
    ):
        record[key] = vibration[key]
    record.update(payload)
    return record


def _write_lmdb(path, records):
    temporary = Path(f"{path}.incomplete")
    if temporary.exists():
        temporary.unlink()
    env = lmdb.open(
        str(temporary), subdir=False, map_size=int(2e10), meminit=False,
        map_async=True,
    )
    try:
        with env.begin(write=True) as transaction:
            for index, record in enumerate(records):
                transaction.put(
                    str(index).encode("ascii"),
                    pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL),
                )
            transaction.put(b"length", pickle.dumps(len(records)))
        env.sync()
    finally:
        env.close()
    os.replace(temporary, path)
    lock = Path(f"{temporary}-lock")
    if lock.exists():
        lock.unlink()


def main():
    args = parse_args()
    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{args.output_dir} exists; pass --overwrite to rebuild it")
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)

    options = SimpleNamespace(
        peptide_dir=args.peptide_dir,
        g16_dirs=args.g16_dirs,
        metadata_dir=args.metadata_dir,
        sample_class="all",
        raman_fwhm=args.raman_fwhm,
        theory_wavelength_nm=args.theory_wavelength_nm,
    )
    grid, samples, rows, coverage = prepare_samples(options)
    del samples
    if not rows:
        raise RuntimeError("No experimental/Gaussian peptide pairs were usable")
    failed = coverage[coverage["status"] != "usable"]
    if not failed.empty:
        raise RuntimeError(
            "Refusing to create an incomplete peptide dataset; failed rows:\n"
            + failed[["sequence", "status", "error"]].to_string(index=False))

    # Keep the semantic payload in each record so the bundle can be consumed
    # independently of the original HarmoSpec directory.
    schema = json.loads((args.metadata_dir / "metadata_schema.json").read_text())
    semantic_fields = schema["categorical_fields"] + schema["continuous_fields"]
    for row in rows:
        row["metadata_record"] = metadata_payload(schema)
    records = [
        _record(row, grid, args.ir_fwhm, args.theory_wavelength_nm)
        for row in rows
    ]

    train_indices, heldout_indices, neighbors = make_split(
        rows, args.shots, args.split_strategy, args.seed)
    train_set = set(int(index) for index in train_indices)
    heldout_set = set(int(index) for index in heldout_indices)
    if train_set & heldout_set or train_set | heldout_set != set(range(len(rows))):
        raise RuntimeError("Fine-tuning split is overlapping or incomplete")

    split_rows = []
    for index, row in enumerate(rows):
        item = {
            "record_index": index,
            "sample_id": row["sample_id"],
            "sequence": row["sequence"],
            "sequence_length": row["sequence_length"],
            "sample_class": row["sample_class"],
            "split": "train" if index in train_set else "heldout",
            "g16_log": row["g16_log"],
            "num_modes": row["num_modes"],
            "num_imaginary_modes": row["num_imaginary_modes"],
            "nearest_train_sequence": "",
            "max_train_tanimoto": np.nan,
        }
        item.update(neighbors.get(index, {}))
        split_rows.append(item)

    _write_lmdb(args.output_dir / "all.lmdb", records)
    _write_lmdb(
        args.output_dir / "train.lmdb",
        [records[index] for index in train_indices],
    )
    _write_lmdb(
        args.output_dir / "heldout.lmdb",
        [records[index] for index in heldout_indices],
    )
    # ``regression_eval.py --split test`` follows the standard dataset name;
    # retain the explicit heldout filename as the scientifically clearer one.
    _write_lmdb(
        args.output_dir / "test.lmdb",
        [records[index] for index in heldout_indices],
    )
    np.save(args.output_dir / "grid.npy", grid)
    coverage.to_csv(args.output_dir / "coverage.csv", index=False)
    pd.DataFrame(split_rows).to_csv(args.output_dir / "split.csv", index=False)
    for filename in METADATA_FILES:
        shutil.copy2(args.metadata_dir / filename, args.output_dir / filename)

    train_sequences = [rows[index]["sequence"] for index in train_indices]
    all_residues = sorted(set("".join(row["sequence"] for row in rows)))
    train_residues = sorted(set("".join(train_sequences)))
    summary = {
        "version": "peptide-raman-finetune-v1",
        "source_experiment_dir": str(args.peptide_dir),
        "metadata_contract": str(args.metadata_dir),
        "records": len(records),
        "amino_acid_controls": sum(
            row["sample_class"] == "amino_acid_control" for row in rows),
        "peptides": sum(row["sample_class"] == "peptide" for row in rows),
        "train_records": len(train_indices),
        "train_amino_acid_controls": sum(
            rows[index]["sample_class"] == "amino_acid_control"
            for index in train_indices),
        "train_peptide_shots": sum(
            rows[index]["sample_class"] == "peptide"
            for index in train_indices),
        "heldout_peptides": len(heldout_indices),
        "split_strategy": args.split_strategy,
        "seed": args.seed,
        "grid": {
            "min_cm1": float(grid[0]), "max_cm1": float(grid[-1]),
            "points": len(grid), "masked_above_cm1": 3200.0,
        },
        "experimental_domain": {
            "modality": "raman", "laser_wavelength_nm": 785.0,
            "sample_phase": "solid", "preparation": "powder",
        },
        "theory": {
            "frequency_scale": 0.965,
            "raman_excitation_wavelength_nm": args.theory_wavelength_nm,
            "raman_fwhm_cm1": args.raman_fwhm,
            "ir_fwhm_cm1": args.ir_fwhm,
        },
        "all_residues": all_residues,
        "training_residues": train_residues,
        "missing_training_residues": sorted(set(all_residues) - set(train_residues)),
        "metadata_fields": semantic_fields,
    }
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Prepared peptide fine-tuning dataset: {args.output_dir}")


if __name__ == "__main__":
    main()
