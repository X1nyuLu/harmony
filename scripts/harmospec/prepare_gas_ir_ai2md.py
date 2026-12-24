#!/usr/bin/env python3
"""Prepare a molecule-disjoint gas-phase IR panel for AI2MD benchmarking.

The panel is drawn only from explicitly labelled gas-phase IR records in one
HarmoSpec split.  Molecules are deduplicated by canonical SMILES, divided into
two-heavy-atom strata, and selected within each stratum with RDKit MaxMin
fingerprint diversity.  The default 48-molecule panel covers 4--14 heavy atoms,
which matches the QMe14S training domain of the bundled AI2MD checkpoints.

The default cohort is the fixed 45-molecule DFT-timed panel used by every
accuracy/runtime comparison.  Coordinates are generated only from canonical
SMILES with RDKit ETKDGv3 followed by MMFF94 (UFF fallback); DFT coordinates
stored in HarmoSpec are deliberately never read.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import lmdb
import numpy as np
from ase import Atoms
from ase.io import write
from rdkit import Chem
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker


GRID_MIN_CM1 = 400.0
GRID_MAX_CM1 = 4000.0
GRID_POINTS = 1024
DEFAULT_COHORT_CSV = Path(
    "scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a diverse gas-phase HarmoSpec IR panel for AI2MD"
    )
    parser.add_argument("--ds", default="harmospec-v3")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("md_runs/gas_ir_detanet_md_qme14s_benchmark"),
    )
    parser.add_argument(
        "--cohort-csv", type=Path, default=DEFAULT_COHORT_CSV,
        help=(
            "Fixed paired cohort. Rows with dft_usable_timing=false are "
            "excluded when that optional column is present."
        ),
    )
    parser.add_argument("--n-samples", type=int, default=48)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--min-heavy-atoms", type=int, default=4)
    parser.add_argument(
        "--max-heavy-atoms", type=int, default=14,
        help="Default follows the QMe14S AI2MD training domain",
    )
    parser.add_argument(
        "--stratum-width", type=int, default=2,
        help="Heavy-atom width of balanced sampling strata",
    )
    parser.add_argument("--min-grid-coverage", type=float, default=0.80)
    parser.add_argument("--num-conformers", type=int, default=8)
    parser.add_argument("--etkdg-prune-rms", type=float, default=0.25)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def canonical_molecule(smiles: str) -> tuple[Chem.Mol, str]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    canonical = Chem.MolToSmiles(molecule, canonical=True)
    return molecule, canonical


def _finite_float(value, default=float("nan")) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _record_rank(record: dict, index: int) -> tuple[float, float, float, int]:
    """Choose the cleanest experimental replicate without using DFT similarity."""
    mask = np.asarray(
        record.get("valid_mask", record.get("mask", [])), dtype=bool
    )
    observed = float(mask.mean()) if mask.size else 0.0
    coverage = _finite_float(record.get("grid_coverage"), observed)
    score = _finite_float(record.get("score"), 0.0)
    return observed, coverage, score, -index


def load_candidates(args: argparse.Namespace) -> tuple[list[dict], Counter]:
    lmdb_path = Path("datasets") / args.ds / f"{args.split}.lmdb"
    if not lmdb_path.is_file():
        raise FileNotFoundError(lmdb_path)

    rejected = Counter()
    by_smiles: dict[str, dict] = {}
    eligible_records: list[dict] = []
    env = lmdb.open(
        str(lmdb_path), subdir=False, readonly=True, lock=False, readahead=False
    )
    with env.begin() as transaction:
        length = pickle.loads(transaction.get(b"length"))
        for index in range(length):
            record = pickle.loads(transaction.get(str(index).encode()))
            modality = record.get("modality")
            is_v3 = "experimental_spectrum" in record
            if record.get("sample_phase") != "gas":
                continue
            if is_v3 and modality != "ir":
                continue
            if not is_v3 and "exp_ir" not in record:
                continue
            if record.get("signal_pass") is False or record.get("ai_read_pass") is False:
                rejected["qc_failed"] += 1
                continue
            try:
                molecule, canonical = canonical_molecule(
                    record.get("canonical_smiles") or record.get("smiles", "")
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
            if not args.min_heavy_atoms <= heavy_atoms <= args.max_heavy_atoms:
                rejected["outside_heavy_atom_range"] += 1
                continue
            mask = np.asarray(
                record.get("valid_mask", record.get("mask", [])), dtype=bool
            )
            target = np.asarray(
                record.get("experimental_spectrum", record.get("exp_ir", [])),
                dtype=np.float64,
            )
            dft_ir = np.asarray(
                record.get("harmonic_spectrum", record.get("ir", [])),
                dtype=np.float64,
            )
            if target.shape != (GRID_POINTS,) or dft_ir.shape != (GRID_POINTS,):
                rejected["invalid_spectrum_shape"] += 1
                continue
            coverage = float(mask.mean()) if mask.shape == target.shape else 0.0
            if coverage < args.min_grid_coverage:
                rejected["low_grid_coverage"] += 1
                continue

            candidate = {
                "record_index": index,
                "record": record,
                "molecule": molecule,
                "canonical_smiles": canonical,
                "heavy_atoms": heavy_atoms,
                "target": target,
                "dft_ir": dft_ir,
                "mask": mask,
                "coverage": coverage,
            }
            eligible_records.append(candidate)
            previous = by_smiles.get(canonical)
            if previous is None or _record_rank(record, index) > _record_rank(
                previous["record"], previous["record_index"]
            ):
                if previous is not None:
                    rejected["duplicate_replicate"] += 1
                by_smiles[canonical] = candidate
            else:
                rejected["duplicate_replicate"] += 1
    env.close()
    # A fixed cohort identifies one exact experiment and therefore needs every
    # eligible replicate until it is relocated. Diversity sampling, by
    # contrast, deliberately keeps one clean record per molecule.
    if args.cohort_csv:
        return eligible_records, rejected
    return list(by_smiles.values()), rejected


def stratum_label(heavy_atoms: int, args: argparse.Namespace) -> str:
    offset = (heavy_atoms - args.min_heavy_atoms) // args.stratum_width
    lower = args.min_heavy_atoms + offset * args.stratum_width
    upper = min(lower + args.stratum_width - 1, args.max_heavy_atoms)
    return str(lower) if lower == upper else f"{lower}-{upper}"


def allocate_quotas(strata: dict[str, list[dict]], n_samples: int) -> dict[str, int]:
    labels = sorted(strata, key=lambda value: int(value.split("-")[0]))
    if n_samples > sum(len(strata[label]) for label in labels):
        raise ValueError("requested more samples than the eligible unique-molecule pool")
    quotas = {label: 0 for label in labels}
    remaining = n_samples
    while remaining:
        progressed = False
        for label in labels:
            if quotas[label] < len(strata[label]) and remaining:
                quotas[label] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise RuntimeError("unable to allocate all sampling slots")
    return quotas


def select_panel(candidates: list[dict], args: argparse.Namespace):
    strata: dict[str, list[dict]] = defaultdict(list)
    for candidate in candidates:
        strata[stratum_label(candidate["heavy_atoms"], args)].append(candidate)
    quotas = allocate_quotas(strata, args.n_samples)
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    picker = MaxMinPicker()
    selected = []
    stratum_sizes = {label: len(pool) for label, pool in strata.items()}
    for offset, label in enumerate(sorted(strata, key=lambda x: int(x.split("-")[0]))):
        pool = sorted(strata[label], key=lambda row: row["canonical_smiles"])
        quota = quotas[label]
        fps = [fingerprint.GetFingerprint(row["molecule"]) for row in pool]
        picks = picker.LazyBitVectorPick(
            fps, len(pool), quota, seed=int(args.seed + offset)
        )
        for pick in picks:
            row = pool[int(pick)]
            row["stratum"] = label
            row["stratum_population"] = len(pool)
            row["stratum_sampled"] = quota
            row["population_weight"] = len(pool) / quota
            selected.append(row)
    selected.sort(key=lambda row: (row["heavy_atoms"], row["canonical_smiles"]))
    return selected, quotas, stratum_sizes


def _bool_value(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def select_fixed_cohort(candidates: list[dict], args: argparse.Namespace):
    """Resolve the exact paired DFT-timed cohort without re-sampling it."""
    if not args.cohort_csv.is_file():
        raise FileNotFoundError(args.cohort_csv)
    with args.cohort_csv.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    if not source_rows:
        raise ValueError(f"empty cohort CSV: {args.cohort_csv}")
    required = {"panel_index", "record_index", "canonical_smiles"}
    missing = required.difference(source_rows[0])
    if missing:
        raise ValueError(f"cohort CSV is missing columns: {sorted(missing)}")
    if "dft_usable_timing" in source_rows[0]:
        source_rows = [
            row for row in source_rows
            if _bool_value(row.get("dft_usable_timing", False))
        ]

    by_index = {item["record_index"]: item for item in candidates}
    by_experiment: dict[str, list[dict]] = defaultdict(list)
    by_canonical: dict[str, list[dict]] = defaultdict(list)
    for item in candidates:
        by_experiment[str(item["record"].get("experimental_id", ""))].append(item)
        by_canonical[item["canonical_smiles"]].append(item)
    selected = []
    for source in sorted(source_rows, key=lambda row: int(row["panel_index"])):
        record_index = int(source["record_index"])
        expected = source["canonical_smiles"]
        expected_experiment = source.get("experimental_id", "")
        item = by_index.get(record_index)
        index_is_current = (
            item is not None
            and item["canonical_smiles"] == expected
            and (
                not expected_experiment
                or item["record"].get("experimental_id") == expected_experiment
            )
        )
        if not index_is_current:
            matches = [
                candidate for candidate in by_experiment.get(expected_experiment, [])
                if candidate["canonical_smiles"] == expected
            ] if expected_experiment else []
            if not matches:
                matches = by_canonical.get(expected, [])
            if len(matches) != 1:
                raise ValueError(
                    f"cannot uniquely relocate cohort row {record_index}: "
                    f"smiles={expected!r}, experimental_id={expected_experiment!r}, "
                    f"matches={len(matches)}"
                )
            item = matches[0]
        if item["canonical_smiles"] != expected:
            raise ValueError(
                f"cohort identity mismatch for record {record_index}: "
                f"{item['canonical_smiles']!r} != {expected!r}"
            )
        item["panel_index"] = int(source["panel_index"])
        item["sample_id"] = source.get("sample_id") or (
            f"gas_ir_{item['panel_index']:03d}"
        )
        item["stratum"] = source.get("stratum") or stratum_label(
            item["heavy_atoms"], args
        )
        item["stratum_population"] = int(
            float(source.get("stratum_population") or 0)
        )
        item["stratum_sampled"] = int(
            float(source.get("stratum_sampled") or 0)
        )
        item["population_weight"] = float(
            source.get("population_weight") or 1.0
        )
        selected.append(item)
    return selected


def rdkit_optimized_structure(smiles: str, args: argparse.Namespace) -> dict:
    """Generate a deterministic 2D→3D force-field-optimized base conformer."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    molecule = Chem.AddHs(molecule)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(args.seed)
    params.pruneRmsThresh = float(args.etkdg_prune_rms)
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    conformer_ids = list(AllChem.EmbedMultipleConfs(
        molecule, numConfs=args.num_conformers, params=params
    ))
    if not conformer_ids:
        params.useRandomCoords = True
        conformer_ids = list(AllChem.EmbedMultipleConfs(
            molecule, numConfs=args.num_conformers, params=params
        ))
    if not conformer_ids:
        raise RuntimeError(f"RDKit ETKDG failed for {smiles!r}")

    if AllChem.MMFFHasAllMoleculeParams(molecule):
        force_field = "MMFF94"
        optimized = AllChem.MMFFOptimizeMoleculeConfs(
            molecule, numThreads=0, maxIters=args.rdkit_max_iters,
            mmffVariant="MMFF94",
        )
    elif AllChem.UFFHasAllMoleculeParams(molecule):
        force_field = "UFF"
        optimized = AllChem.UFFOptimizeMoleculeConfs(
            molecule, numThreads=0, maxIters=args.rdkit_max_iters,
        )
    else:
        raise RuntimeError(f"no RDKit force field supports {smiles!r}")

    ranked = sorted(
        (
            (int(status), float(energy), int(conformer_id))
            for conformer_id, (status, energy) in zip(conformer_ids, optimized)
            if math.isfinite(float(energy))
        ),
        key=lambda item: (item[0] != 0, item[1]),
    )
    if not ranked:
        raise RuntimeError(f"RDKit force-field optimization failed for {smiles!r}")
    status, energy, conformer_id = ranked[0]
    positions = np.asarray(
        molecule.GetConformer(conformer_id).GetPositions(), dtype=np.float64
    )
    numbers = np.asarray(
        [atom.GetAtomicNum() for atom in molecule.GetAtoms()], dtype=np.int64
    )
    return {
        "atomic_numbers": numbers,
        "coordinates": positions,
        "force_field": force_field,
        "force_field_energy_kcal_mol": energy,
        "force_field_converged": status == 0,
        "force_field_status": status,
        "generated_conformers": len(conformer_ids),
    }


def _clean_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"{path} is not empty; pass --overwrite")
    if path.exists() and overwrite:
        for child in path.iterdir():
            if child.is_dir():
                import shutil

                shutil.rmtree(child)
            else:
                child.unlink()
    path.mkdir(parents=True, exist_ok=True)


def write_panel(selected, quotas, stratum_sizes, rejected, args):
    _clean_output_dir(args.output_dir, args.overwrite)
    structures = args.output_dir / "structures"
    references = args.output_dir / "references"
    structures.mkdir()
    references.mkdir()
    grid = np.linspace(GRID_MIN_CM1, GRID_MAX_CM1, GRID_POINTS, dtype=np.float32)
    rows = []
    for offset, item in enumerate(selected):
        panel_index = int(item.get("panel_index", offset))
        sample_id = item.get("sample_id", f"gas_ir_{panel_index:03d}")
        xyz_path = structures / f"{sample_id}.xyz"
        ref_path = references / f"{sample_id}.npz"
        geometry = rdkit_optimized_structure(item["canonical_smiles"], args)
        atoms = Atoms(
            numbers=geometry["atomic_numbers"],
            positions=geometry["coordinates"],
        )
        atoms.info["smiles"] = item["canonical_smiles"]
        atoms.info["harmospec_record_index"] = item["record_index"]
        atoms.info["geometry_origin"] = "rdkit_etkdgv3_forcefield"
        atoms.info["force_field"] = geometry["force_field"]
        write(xyz_path, atoms, format="extxyz")
        np.savez_compressed(
            ref_path,
            frequency_cm1=grid,
            experimental_ir=item["target"].astype(np.float32),
            harmonic_dft_ir=item["dft_ir"].astype(np.float32),
            mask=item["mask"].astype(bool),
            record_index=np.asarray(item["record_index"], dtype=np.int64),
            canonical_smiles=np.asarray(item["canonical_smiles"]),
        )
        record = item["record"]
        elements = sorted({Chem.GetPeriodicTable().GetElementSymbol(int(z))
                           for z in geometry["atomic_numbers"]})
        rows.append({
            "panel_index": panel_index,
            "sample_id": sample_id,
            "record_index": item["record_index"],
            "canonical_smiles": item["canonical_smiles"],
            "heavy_atom_count": item["heavy_atoms"],
            "total_atom_count": len(geometry["atomic_numbers"]),
            "elements": ";".join(elements),
            "stratum": item["stratum"],
            "stratum_population": item["stratum_population"],
            "stratum_sampled": item["stratum_sampled"],
            "population_weight": item["population_weight"],
            "source": record.get("source", ""),
            "experimental_id": record.get("experimental_id", ""),
            "file_id": record.get("file_id", ""),
            "sample_phase": record.get("sample_phase", ""),
            "preparation": record.get("preparation", ""),
            "temperature_k": _finite_float(record.get("temperature_k")),
            "pressure_mmhg": _finite_float(record.get("pressure_mmhg")),
            "grid_coverage": item["coverage"],
            "dft_wasserstein_cm1": _finite_float(record.get("dft_wasserstein_cm1")),
            "geometry_origin": "smiles_etkdgv3_forcefield",
            "rdkit_force_field": geometry["force_field"],
            "rdkit_force_field_energy_kcal_mol": geometry[
                "force_field_energy_kcal_mol"
            ],
            "rdkit_force_field_converged": geometry["force_field_converged"],
            "rdkit_force_field_status": geometry["force_field_status"],
            "rdkit_generated_conformers": geometry["generated_conformers"],
            "structure_path": str(xyz_path.resolve()),
            "reference_path": str(ref_path.resolve()),
        })

    manifest_path = args.output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "version": "harmospec-gas-ir-mlmd-2d-panel-v3",
        "source_dataset": args.ds,
        "split": args.split,
        "selection": (
            "fixed paired 45-molecule DFT-timed cohort"
            if args.cohort_csv else
            "balanced heavy-atom strata + Morgan-MaxMin diversity"
        ),
        "cohort_csv": (
            str(args.cohort_csv.resolve()) if args.cohort_csv else None
        ),
        "seed": args.seed,
        "requested_samples": (
            len(selected) if args.cohort_csv else args.n_samples
        ),
        "selected_samples": len(rows),
        "eligible_unique_molecules": sum(stratum_sizes.values()),
        "heavy_atom_range": [args.min_heavy_atoms, args.max_heavy_atoms],
        "stratum_width": args.stratum_width,
        "stratum_population": stratum_sizes,
        "stratum_sampled": quotas,
        "rejected_records": dict(rejected),
        "notes": [
            "Only explicit gas-phase IR records are included.",
            "Charged, open-shell, multi-fragment, failed-QC, and incomplete records are excluded.",
            "DFT similarity is retained for analysis but is not used for selection.",
            "The default fixed cohort contains only the 45 samples with paired DFT timing.",
            "Every MD starting structure is regenerated from SMILES with ETKDGv3 and MMFF94/UFF; no DFT coordinate is used.",
            "Population weights correct only the deliberately balanced heavy-atom strata; MaxMin selection is a diversity-panel design, not a simple random sample.",
        ],
    }
    (args.output_dir / "sampling_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"manifest: {manifest_path}")


def main() -> None:
    args = parse_args()
    if args.n_samples <= 0 or args.stratum_width <= 0:
        raise ValueError("sample count and stratum width must be positive")
    if args.min_heavy_atoms > args.max_heavy_atoms:
        raise ValueError("min-heavy-atoms cannot exceed max-heavy-atoms")
    candidates, rejected = load_candidates(args)
    if args.num_conformers <= 0 or args.rdkit_max_iters <= 0:
        raise ValueError("RDKit conformer counts and iterations must be positive")
    if args.cohort_csv:
        selected = select_fixed_cohort(candidates, args)
        quotas = dict(Counter(item["stratum"] for item in selected))
        stratum_sizes = dict(Counter(
            stratum_label(item["heavy_atoms"], args) for item in candidates
        ))
    else:
        selected, quotas, stratum_sizes = select_panel(candidates, args)
    write_panel(selected, quotas, stratum_sizes, rejected, args)


if __name__ == "__main__":
    main()
