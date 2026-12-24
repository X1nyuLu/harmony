#!/usr/bin/env python3
"""Select and materialize the fixed HarmoSpec-v3 test-only CP2K IR panel.

Selection is independent of experimental intensity and model performance.  A
candidate must be an explicit gas-phase IR record in the HarmoSpec-v3 test
split, have at least 95% measured-grid coverage, be a neutral closed-shell
single-component molecule with 4--14 heavy atoms, and have exactly one usable
Gaussian opt+freq log for its canonical molecular graph.  The unique-log
criterion makes historical DFT timing assignment unambiguous.

The final 45 molecules are balanced over heavy-atom strata and selected with
Morgan-fingerprint MaxMin diversity inside each stratum.  Starting structures
are regenerated from SMILES with the same deterministic ETKDGv3 + MMFF94/UFF
protocol used by the from-2D benchmarks; HarmoSpec geometries are never read.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import lmdb
import numpy as np
from ase import Atoms
from ase.io import write
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.harmospec.collect_gas_ir_dft_timing import (
    canonical_smiles as canonical_log_smiles,
    parse_gaussian_log,
)
from scripts.harmospec.prepare_gas_ir_ai2md import rdkit_optimized_structure


GRID_MIN_CM1 = 400.0
GRID_MAX_CM1 = 4000.0
GRID_POINTS = 1024
DEFAULT_NIST_DIR = Path("datasets/gaussian/nist_ir")
DEFAULT_OUTPUT = Path("md_runs/gas_ir_v3_test_cp2k_45")
DEFAULT_FREEZE = Path("scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv")
ALLOWED_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br"}
STRATUM_QUOTAS = {
    "4-5": 7,
    "6-7": 8,
    "8-9": 8,
    "10-11": 8,
    "12-13": 7,
    "14": 7,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/harmospec-v3"))
    parser.add_argument("--split", default="test", choices=("test",))
    parser.add_argument("--nist-dir", type=Path, default=DEFAULT_NIST_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--freeze-csv", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--min-coverage", type=float, default=0.95)
    parser.add_argument("--num-conformers", type=int, default=8)
    parser.add_argument("--etkdg-prune-rms", type=float, default=0.25)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def canonical_molecule(smiles: str) -> tuple[Chem.Mol, str]:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    canonical = Chem.MolToSmiles(
        molecule, canonical=True, isomericSmiles=True
    )
    return molecule, canonical


def stratum(heavy_atoms: int) -> str:
    if heavy_atoms == 14:
        return "14"
    lower = 4 + 2 * ((heavy_atoms - 4) // 2)
    return f"{lower}-{lower + 1}"


def finite_float(value, default=float("nan")) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def record_rank(record: dict, index: int) -> tuple[float, float, int]:
    return (
        finite_float(record.get("grid_coverage"), 0.0),
        finite_float(record.get("snr_db"), float("-inf")),
        -index,
    )


def load_test_candidates(args: argparse.Namespace) -> tuple[list[dict], Counter]:
    path = args.dataset_dir / f"{args.split}.lmdb"
    if not path.is_file():
        raise FileNotFoundError(path)
    rejected = Counter()
    by_smiles: dict[str, dict] = {}
    env = lmdb.open(
        str(path), subdir=False, readonly=True, lock=False,
        readahead=False, max_readers=1,
    )
    with env.begin() as transaction:
        length = pickle.loads(transaction.get(b"length"))
        for index in range(length):
            record = pickle.loads(transaction.get(str(index).encode("ascii")))
            if record.get("modality") != "ir" or record.get("sample_phase") != "gas":
                continue
            try:
                molecule, canonical = canonical_molecule(
                    record.get("canonical_smiles", "")
                )
            except ValueError:
                rejected["invalid_smiles"] += 1
                continue
            if len(Chem.GetMolFrags(molecule)) != 1:
                rejected["multiple_fragments"] += 1
                continue
            if Chem.GetFormalCharge(molecule) != 0:
                rejected["charged"] += 1
                continue
            if sum(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
                rejected["open_shell"] += 1
                continue
            heavy_atoms = molecule.GetNumHeavyAtoms()
            if not 4 <= heavy_atoms <= 14:
                rejected["outside_heavy_atom_range"] += 1
                continue
            elements = {atom.GetSymbol() for atom in molecule.GetAtoms()}
            if not elements <= ALLOWED_ELEMENTS:
                rejected["unsupported_elements"] += 1
                continue
            mask = np.asarray(record.get("valid_mask", []), dtype=bool)
            experimental = np.asarray(
                record.get("experimental_spectrum", []), dtype=np.float64
            )
            harmonic = np.asarray(
                record.get("harmonic_spectrum", []), dtype=np.float64
            )
            if (
                mask.shape != (GRID_POINTS,)
                or experimental.shape != (GRID_POINTS,)
                or harmonic.shape != (GRID_POINTS,)
            ):
                rejected["invalid_spectrum_contract"] += 1
                continue
            coverage = float(mask.mean())
            if coverage < args.min_coverage:
                rejected["low_coverage"] += 1
                continue
            item = {
                "record_index": index,
                "record": record,
                "molecule": molecule,
                "canonical_smiles": canonical,
                "heavy_atom_count": heavy_atoms,
                "elements": sorted(elements),
                "coverage": coverage,
                "mask": mask,
                "experimental_ir": experimental,
                "harmonic_dft_ir": harmonic,
            }
            previous = by_smiles.get(canonical)
            if previous is None or record_rank(record, index) > record_rank(
                previous["record"], previous["record_index"]
            ):
                if previous is not None:
                    rejected["lower_quality_replicate"] += 1
                by_smiles[canonical] = item
            else:
                rejected["lower_quality_replicate"] += 1
    env.close()
    return list(by_smiles.values()), rejected


def index_gaussian_logs(nist_dir: Path) -> dict[str, list[str]]:
    label_path = nist_dir / "nist_ir_label.json"
    log_dir = nist_dir / "nist_ir_log"
    if not label_path.is_file() or not log_dir.is_dir():
        raise FileNotFoundError(
            f"expected nist_ir_label.json and nist_ir_log under {nist_dir}"
        )
    labels = json.loads(label_path.read_text())
    by_smiles: dict[str, list[str]] = defaultdict(list)
    for index, smiles in labels.items():
        canonical = canonical_log_smiles(smiles)
        if canonical is not None:
            by_smiles[canonical].append(str(index))
    return by_smiles


def attach_unique_dft_logs(
        candidates: list[dict], nist_dir: Path) -> tuple[list[dict], Counter]:
    by_smiles = index_gaussian_logs(nist_dir)
    log_dir = nist_dir / "nist_ir_log"
    parsed_cache = {}
    rejected = Counter()
    eligible = []
    for item in candidates:
        usable = []
        for index in by_smiles.get(item["canonical_smiles"], []):
            path = log_dir / f"NISTIR-{index}.log"
            if not path.is_file():
                continue
            parsed = parsed_cache.setdefault(index, parse_gaussian_log(path))
            if not (
                parsed["normal_termination"]
                and parsed["is_opt_freq"]
                and parsed["optimization_completed"]
                and parsed["negative_frequency_count"] == 0
                and math.isfinite(parsed["elapsed_seconds"])
            ):
                continue
            usable.append((index, path, parsed))
        if len(usable) != 1:
            rejected[
                "no_usable_dft_log" if not usable else "ambiguous_dft_logs"
            ] += 1
            continue
        index, path, parsed = usable[0]
        item.update({
            "dft_nist_index": int(index),
            "dft_log_path": str(path.resolve()),
            "dft_elapsed_seconds": parsed["elapsed_seconds"],
            "dft_cpu_seconds": parsed["cpu_seconds"],
            "dft_opt_elapsed_seconds": parsed["opt_elapsed_seconds"],
            "dft_freq_elapsed_seconds": parsed["freq_elapsed_seconds"],
            "dft_stage_timing_available": parsed["stage_timing_available"],
            "dft_nproc_shared": parsed["nproc_shared"],
            "dft_memory": parsed["memory"],
            "dft_route": parsed["route"],
            "dft_frequency_count": parsed["frequency_count"],
            "dft_minimum_frequency_cm1": parsed["minimum_frequency_cm1"],
        })
        eligible.append(item)
    return eligible, rejected


def select_diverse_panel(candidates: list[dict], seed: int) -> list[dict]:
    pools: dict[str, list[dict]] = defaultdict(list)
    for item in candidates:
        pools[stratum(item["heavy_atom_count"])].append(item)
    for label, quota in STRATUM_QUOTAS.items():
        if len(pools[label]) < quota:
            raise ValueError(
                f"stratum {label} has {len(pools[label])} candidates, needs {quota}"
            )

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    picker = MaxMinPicker()
    selected = []
    for offset, (label, quota) in enumerate(STRATUM_QUOTAS.items()):
        pool = sorted(pools[label], key=lambda item: item["canonical_smiles"])
        fingerprints = [generator.GetFingerprint(item["molecule"]) for item in pool]
        indices = picker.LazyBitVectorPick(
            fingerprints, len(pool), quota, seed=int(seed + offset)
        )
        for index in indices:
            item = pool[int(index)]
            item["stratum"] = label
            item["stratum_population"] = len(pool)
            item["stratum_sampled"] = quota
            selected.append(item)
    selected.sort(key=lambda item: (
        item["heavy_atom_count"], item["canonical_smiles"]
    ))
    if len(selected) != 45 or sum(STRATUM_QUOTAS.values()) != 45:
        raise AssertionError("invalid selected panel size")
    return selected


def clean_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{path} is not empty; pass --overwrite")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def write_panel(selected: list[dict], rejected: Counter, args: argparse.Namespace) -> None:
    clean_output(args.output_dir, args.overwrite)
    structures = args.output_dir / "structures"
    references = args.output_dir / "references"
    structures.mkdir()
    references.mkdir()
    grid = np.linspace(GRID_MIN_CM1, GRID_MAX_CM1, GRID_POINTS, dtype=np.float32)
    rows = []
    freeze_rows = []
    for panel_index, item in enumerate(selected):
        sample_id = f"v3_gas_ir_{panel_index:03d}"
        geometry_args = argparse.Namespace(
            seed=args.seed + panel_index,
            etkdg_prune_rms=args.etkdg_prune_rms,
            num_conformers=args.num_conformers,
            rdkit_max_iters=args.rdkit_max_iters,
        )
        geometry = rdkit_optimized_structure(
            item["canonical_smiles"], geometry_args
        )
        xyz_path = structures / f"{sample_id}.xyz"
        reference_path = references / f"{sample_id}.npz"
        atoms = Atoms(
            numbers=geometry["atomic_numbers"],
            positions=geometry["coordinates"],
        )
        atoms.info.update({
            "smiles": item["canonical_smiles"],
            "harmospec_split": "test",
            "harmospec_record_index": item["record_index"],
            "geometry_origin": "rdkit_etkdgv3_forcefield",
        })
        write(xyz_path, atoms, format="extxyz")
        np.savez_compressed(
            reference_path,
            frequency_cm1=grid,
            experimental_ir=item["experimental_ir"].astype(np.float32),
            harmonic_dft_ir=item["harmonic_dft_ir"].astype(np.float32),
            mask=item["mask"].astype(bool),
            record_index=np.asarray(item["record_index"], dtype=np.int64),
            canonical_smiles=np.asarray(item["canonical_smiles"]),
            experimental_id=np.asarray(item["record"].get("experimental_id", "")),
        )
        record = item["record"]
        row = {
            "panel_index": panel_index,
            "sample_id": sample_id,
            "record_index": item["record_index"],
            "canonical_smiles": item["canonical_smiles"],
            "heavy_atom_count": item["heavy_atom_count"],
            "total_atom_count": len(geometry["atomic_numbers"]),
            "elements": ";".join(sorted(set(item["elements"]) | {"H"})),
            "stratum": item["stratum"],
            "stratum_population": item["stratum_population"],
            "stratum_sampled": item["stratum_sampled"],
            "population_weight": item["stratum_population"] / item["stratum_sampled"],
            "source": record.get("source", ""),
            "experimental_id": record.get("experimental_id", ""),
            "source_record_id": record.get("source_record_id", ""),
            "sample_phase": record.get("sample_phase", ""),
            "preparation": record.get("preparation", ""),
            "grid_coverage": item["coverage"],
            "snr_db": finite_float(record.get("snr_db")),
            "theory_id": record.get("theory_id", ""),
            "dft_nist_index": item["dft_nist_index"],
            "dft_log_path": item["dft_log_path"],
            "dft_elapsed_seconds": item["dft_elapsed_seconds"],
            "dft_cpu_seconds": item["dft_cpu_seconds"],
            "dft_opt_elapsed_seconds": item["dft_opt_elapsed_seconds"],
            "dft_freq_elapsed_seconds": item["dft_freq_elapsed_seconds"],
            "dft_stage_timing_available": item["dft_stage_timing_available"],
            "dft_nproc_shared": item["dft_nproc_shared"],
            "dft_memory": item["dft_memory"],
            "dft_route": item["dft_route"],
            "dft_frequency_count": item["dft_frequency_count"],
            "dft_minimum_frequency_cm1": item["dft_minimum_frequency_cm1"],
            "geometry_origin": "smiles_etkdgv3_forcefield",
            "rdkit_force_field": geometry["force_field"],
            "rdkit_force_field_energy_kcal_mol": geometry[
                "force_field_energy_kcal_mol"
            ],
            "rdkit_force_field_converged": geometry["force_field_converged"],
            "rdkit_force_field_status": geometry["force_field_status"],
            "rdkit_generated_conformers": geometry["generated_conformers"],
            "structure_path": str(xyz_path.resolve()),
            "reference_path": str(reference_path.resolve()),
        }
        rows.append(row)
        freeze_rows.append({
            key: row[key] for key in (
                "panel_index", "sample_id", "record_index", "canonical_smiles",
                "experimental_id", "dft_nist_index", "stratum",
            )
        })

    manifest_path = args.output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.freeze_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.freeze_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(freeze_rows[0]))
        writer.writeheader()
        writer.writerows(freeze_rows)

    summary = {
        "version": "harmospec-v3-test-gas-ir-cp2k-panel-v1",
        "source_dataset": str(args.dataset_dir),
        "split": "test",
        "seed": args.seed,
        "selected_samples": len(rows),
        "selection": (
            "fixed heavy-atom quotas + Morgan-MaxMin diversity; no target or model score"
        ),
        "filters": {
            "explicit_gas_ir": True,
            "single_component_neutral_closed_shell": True,
            "heavy_atom_range": [4, 14],
            "minimum_grid_coverage": args.min_coverage,
            "exactly_one_normal_stable_gaussian_opt_freq_log": True,
        },
        "stratum_quotas": STRATUM_QUOTAS,
        "selected_by_stratum": dict(Counter(row["stratum"] for row in rows)),
        "selected_by_heavy_atoms": dict(Counter(
            str(row["heavy_atom_count"]) for row in rows
        )),
        "selected_elements": dict(Counter(
            element for row in rows for element in row["elements"].split(";")
        )),
        "rejected": dict(rejected),
        "dft_total_elapsed_seconds": float(sum(
            row["dft_elapsed_seconds"] for row in rows
        )),
        "manifest": str(manifest_path.resolve()),
        "frozen_identity_csv": str(args.freeze_csv.resolve()),
    }
    (args.output_dir / "sampling_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
    args = parse_args()
    if not 0 < args.min_coverage <= 1:
        raise ValueError("--min-coverage must be in (0, 1]")
    if args.num_conformers <= 0 or args.rdkit_max_iters <= 0:
        raise ValueError("RDKit conformer counts and iterations must be positive")
    RDLogger.DisableLog("rdApp.warning")
    candidates, record_rejected = load_test_candidates(args)
    candidates, log_rejected = attach_unique_dft_logs(candidates, args.nist_dir)
    rejected = record_rejected + log_rejected
    selected = select_diverse_panel(candidates, args.seed)
    write_panel(selected, rejected, args)


if __name__ == "__main__":
    main()
