#!/usr/bin/env python3
"""Collect DFT optimization/frequency timings for a HarmoSpec split.

This is the DFT half of the within-HARMONY efficiency ablation::

    DFT opt + DFT freq
    DFT opt + EqV3 freq
    EqV3 opt + EqV3 freq

HarmoSpec-v3 fixes one target-free theory medoid per molecule.  The medoid's
``source`` and ``source_record_id`` point back to the exact Gaussian log used
to construct that theory record, so no SMILES-only timing substitution is
needed.  The stored frequencies are scaled by 0.965 for spectrum rendering;
they are unscaled before checking the resolved Gaussian log.

The output unit is one unique molecule, even when that molecule has multiple
experimental spectra or metadata conditions in the requested split.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.harmospec.collect_gas_ir_dft_timing import (  # noqa: E402
    _finite_statistics,
    _mode_match,
    parse_gaussian_log,
)


DEFAULT_NIST_DIR = Path(
    "datasets/gaussian/experimental_datasets/nist_ir/theo/nist_ir_log"
)
DEFAULT_SDBS_DIR = Path(
    "datasets/gaussian/experimental_datasets/sdbs/sdbs_log"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/harmospec-v3"))
    parser.add_argument(
        "--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--nist-log-dir", type=Path, default=DEFAULT_NIST_DIR)
    parser.add_argument("--sdbs-log-dir", type=Path, default=DEFAULT_SDBS_DIR)
    parser.add_argument(
        "--frequency-scale", type=float, default=0.965,
        help="Scale applied to stored HarmoSpec mode frequencies")
    parser.add_argument(
        "--max-mode-rmse", type=float, default=5.0,
        help="Reject a resolved log above this raw-frequency RMSE (cm^-1)")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/figure4_efficiency/stage_replacement"))
    return parser.parse_args()


def _read_lmdb_records(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records = []
    env = lmdb.open(
        str(path), subdir=False, readonly=True, lock=False, readahead=False)
    try:
        with env.begin() as transaction:
            for _, raw in transaction.cursor():
                value = pickle.loads(raw)
                if isinstance(value, dict):
                    records.append(value)
    finally:
        env.close()
    return records


def _theory_index(path: Path) -> dict[str, dict]:
    records = _read_lmdb_records(path)
    index = {}
    for record in records:
        theory_id = str(record.get("theory_id", ""))
        if not theory_id:
            continue
        if theory_id in index:
            raise ValueError(f"duplicate theory_id in sidecar: {theory_id}")
        index[theory_id] = record
    return index


def _unique_split_molecules(records: list[dict]) -> list[dict]:
    by_molecule: dict[str, dict] = {}
    theory_by_molecule: dict[str, set[str]] = {}
    for record in records:
        molecule_id = str(
            record.get("molecule_id") or record.get("canonical_smiles") or "")
        theory_id = str(record.get("theory_id", ""))
        if not molecule_id or not theory_id:
            raise ValueError("split record lacks molecule_id/canonical_smiles or theory_id")
        theory_by_molecule.setdefault(molecule_id, set()).add(theory_id)
        by_molecule.setdefault(molecule_id, {
            "molecule_id": molecule_id,
            "canonical_smiles": str(record.get("canonical_smiles", "")),
            "theory_id": theory_id,
        })
    conflicts = {
        key: sorted(values) for key, values in theory_by_molecule.items()
        if len(values) != 1
    }
    if conflicts:
        example = next(iter(conflicts.items()))
        raise ValueError(
            "the split does not use exactly one theory medoid per molecule; "
            f"example={example}")
    return sorted(by_molecule.values(), key=lambda item: item["molecule_id"])


def _log_path(theory: dict, nist_dir: Path, sdbs_dir: Path) -> Path:
    source = str(theory.get("source", "")).lower()
    source_record_id = str(theory.get("source_record_id", ""))
    if not source_record_id:
        raise ValueError("theory record has no source_record_id")
    if source == "nist":
        # The released experimental-dataset archive uses ``<id>.log``.
        # Keep compatibility with the older ``NISTIR-<id>.log`` layout so
        # timing audits remain reproducible across archived snapshots.
        candidates = (
            nist_dir / f"{source_record_id}.log",
            nist_dir / f"NISTIR-{source_record_id}.log",
        )
        return next((path for path in candidates if path.is_file()), candidates[0])
    if source == "sdbs":
        return sdbs_dir / f"{source_record_id}.log"
    raise ValueError(f"unsupported theory source: {source!r}")


def collect(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    if args.frequency_scale <= 0:
        raise ValueError("--frequency-scale must be positive")
    split_records = _read_lmdb_records(
        args.dataset / f"{args.split}.lmdb")
    molecules = _unique_split_molecules(split_records)
    theory_records = _theory_index(args.dataset / "theory_records.lmdb")

    rows = []
    for molecule in tqdm(molecules, desc=f"Gaussian timing ({args.split})"):
        theory_id = molecule["theory_id"]
        theory = theory_records.get(theory_id)
        row = dict(molecule)
        if theory is None:
            row.update(status="missing_theory_sidecar", usable=False)
            rows.append(row)
            continue
        source = str(theory.get("source", "")).lower()
        source_record_id = str(theory.get("source_record_id", ""))
        row.update(source=source, source_record_id=source_record_id)
        try:
            path = _log_path(theory, args.nist_log_dir, args.sdbs_log_dir)
        except ValueError as error:
            row.update(status=str(error), usable=False)
            rows.append(row)
            continue
        row["dft_log_path"] = str(path.resolve())
        if not path.is_file():
            row.update(status="missing_log", usable=False)
            rows.append(row)
            continue

        parsed = parse_gaussian_log(path)
        stored_frequency = np.asarray(
            theory.get("mode_frequency", []), dtype=np.float64).reshape(-1)
        raw_frequency = stored_frequency / args.frequency_scale
        mode_rmse = _mode_match(raw_frequency, parsed["frequencies"])
        usable = bool(
            math.isfinite(mode_rmse)
            and mode_rmse <= args.max_mode_rmse
            and parsed["normal_termination"]
            and parsed["is_opt_freq"]
            and parsed["optimization_completed"]
            and parsed["stage_timing_available"]
            and math.isfinite(parsed["opt_elapsed_seconds"])
            and math.isfinite(parsed["freq_elapsed_seconds"])
        )
        if not parsed["normal_termination"]:
            status = "abnormal_termination"
        elif not parsed["is_opt_freq"]:
            status = "not_combined_opt_freq"
        elif not parsed["optimization_completed"]:
            status = "optimization_not_completed"
        elif not parsed["stage_timing_available"]:
            status = "missing_stage_timing"
        elif not math.isfinite(mode_rmse) or mode_rmse > args.max_mode_rmse:
            status = "mode_mismatch"
        else:
            status = "matched"
        atomic_numbers = np.asarray(
            theory.get("atomic_numbers", []), dtype=np.int64)
        row.update({
            "status": status,
            "usable": usable,
            "mode_frequency_rmse_cm1": mode_rmse,
            "heavy_atom_count": int(np.count_nonzero(atomic_numbers > 1)),
            "total_atom_count": int(atomic_numbers.size),
            "dft_opt_elapsed_seconds": parsed["opt_elapsed_seconds"],
            "dft_freq_elapsed_seconds": parsed["freq_elapsed_seconds"],
            "dft_total_elapsed_seconds": parsed["elapsed_seconds"],
            "dft_opt_cpu_seconds": parsed["opt_cpu_seconds"],
            "dft_freq_cpu_seconds": parsed["freq_cpu_seconds"],
            "dft_total_cpu_seconds": parsed["cpu_seconds"],
            "dft_nproc_shared": parsed["nproc_shared"],
            "dft_memory": parsed["memory"],
            "dft_route": parsed["route"],
        })
        rows.append(row)

    table = pd.DataFrame(rows)
    usable = table[table["usable"].fillna(False)].copy()
    summary = {
        "version": "harmospec-stage-replacement-dft-timing-v1",
        "dataset": str(args.dataset.resolve()),
        "split": args.split,
        "unit": "one unique molecule/theory medoid",
        "molecules": int(len(table)),
        "usable_molecules": int(len(usable)),
        "coverage": float(len(usable) / len(table)) if len(table) else 0.0,
        "frequency_scale_removed_for_log_matching": args.frequency_scale,
        "maximum_mode_frequency_rmse_cm1": args.max_mode_rmse,
        "status_counts": {
            str(key): int(value)
            for key, value in Counter(table["status"]).items()
        },
        "dft_optimization_elapsed_time": _finite_statistics(
            usable["dft_opt_elapsed_seconds"]),
        "dft_frequency_elapsed_time": _finite_statistics(
            usable["dft_freq_elapsed_seconds"]),
        "dft_total_elapsed_time": _finite_statistics(
            usable["dft_total_elapsed_seconds"]),
        "resource_counts": {
            "nproc_shared": {
                str(key): int(value) for key, value in Counter(
                    usable["dft_nproc_shared"].dropna().astype(int)).items()
            },
            "memory": {
                str(key): int(value)
                for key, value in Counter(usable["dft_memory"]).items()
            },
        },
        "timing_contract": {
            "optimization": "first Gaussian elapsed-time entry",
            "frequency": "remaining internal Link1 elapsed-time entries",
            "total": "sum of all Gaussian elapsed-time entries",
        },
    }
    return table, summary


def main() -> None:
    args = parse_args()
    table, summary = collect(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir / "dft_timing_per_molecule.csv"
    summary_path = args.output_dir / "dft_timing_summary.json"
    table.to_csv(table_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"DFT timing table: {table_path}")
    print(f"DFT timing summary: {summary_path}")


if __name__ == "__main__":
    main()
