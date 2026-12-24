#!/usr/bin/env python3
"""Benchmark production EqV3 relaxation against DFT-optimized geometries.

The benchmark deliberately reuses the immutable outputs produced by
``build_full_ml_dataset.py``.  It therefore evaluates the exact geometries
used by the fully learned HarmoNet pipeline instead of running a second,
slightly different optimizer implementation.

For each unique molecule in a HarmoSpec split it compares

    ETKDG/MMFF(UFF) -> EqV3-relaxed geometry -> DFT-optimized geometry

and reports convergence, final force maximum, symmetry-aware heavy-atom RMSD,
heavy-atom bond-length MAE, and all-heavy-atom distance MAE.  The DFT geometry
comes from HarmoSpec's theory sidecar and is never used to select or optimize
the learned geometry.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import lmdb
import networkx as nx
import numpy as np
import pandas as pd
from ase.data import covalent_radii
from rdkit import Chem, RDLogger
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.harmospec.build_full_ml_dataset import (  # noqa: E402
    canonical_smiles,
    molecule_key,
    prepare_one,
)
from scripts.conformers.generate import aligned_rmsd  # noqa: E402


RDLogger.DisableLog("rdApp.*")
SIZE_BINS = (0, 5, 8, 11, 14, np.inf)
SIZE_LABELS = ("1-5", "6-8", "9-11", "12-14", ">14")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/harmospec-v3"),
        help="HarmoSpec dataset containing split LMDBs and theory_records.lmdb")
    parser.add_argument(
        "--fullml-cache-dir", type=Path,
        default=Path("datasets/harmospec-v3-eqv3-fullml-cache"),
        help="Production FullML per-molecule NPZ cache")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument(
        "--num-molecules", type=int, default=0,
        help="Random unique molecules to evaluate; zero evaluates the full split")
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument(
        "--max-isomorphisms", type=int, default=4096,
        help="Maximum symmetry-equivalent atom mappings tested per molecule")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/geometry_relaxation/harmospec-v3-test"))
    return parser.parse_args()


def open_lmdb(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return lmdb.open(
        str(path), subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False, max_readers=1)


def load_split_molecules(path: Path) -> list[dict]:
    """Return one deterministic record for every molecule in a split."""
    selected = {}
    env = open_lmdb(path)
    try:
        with env.begin() as transaction:
            length = int(pickle.loads(transaction.get(b"length")))
            for index in tqdm(range(length), desc=f"Index {path.stem}"):
                raw = transaction.get(str(index).encode("ascii"))
                if raw is None:
                    raise KeyError(f"Missing record {index} in {path}")
                record = pickle.loads(raw)
                canonical = canonical_smiles(record)
                key = molecule_key(canonical)
                item = {
                    "molecule_key": key,
                    "molecule_id": str(record.get("molecule_id", "")),
                    "canonical_smiles": canonical,
                    "theory_id": str(record["theory_id"]),
                    "record_index": index,
                }
                previous = selected.setdefault(key, item)
                if previous["theory_id"] != item["theory_id"]:
                    raise RuntimeError(
                        f"Molecule {canonical!r} has multiple fixed theories "
                        f"inside {path}: {previous['theory_id']} and "
                        f"{item['theory_id']}")
    finally:
        env.close()
    return [selected[key] for key in sorted(selected)]


def sample_molecules(
        molecules: list[dict], count: int, seed: int) -> list[dict]:
    if count == 0 or count >= len(molecules):
        return molecules
    if count < 0:
        raise ValueError("--num-molecules must be non-negative")
    random = np.random.default_rng(seed)
    indices = np.sort(random.choice(len(molecules), size=count, replace=False))
    return [molecules[int(index)] for index in indices]


def load_theory_index(path: Path, required_ids: set[str]) -> dict[str, dict]:
    theories = {}
    env = open_lmdb(path)
    try:
        with env.begin() as transaction:
            length = int(pickle.loads(transaction.get(b"length")))
            for index in tqdm(range(length), desc="Index DFT geometries"):
                raw = transaction.get(str(index).encode("ascii"))
                if raw is None:
                    raise KeyError(f"Missing theory record {index} in {path}")
                record = pickle.loads(raw)
                theory_id = str(record["theory_id"])
                if theory_id in required_ids:
                    theories[theory_id] = record
                    if len(theories) == len(required_ids):
                        break
    finally:
        env.close()
    missing = required_ids - set(theories)
    if missing:
        raise KeyError(
            f"Theory sidecar is missing {len(missing)} requested IDs; "
            f"first={sorted(missing)[0]}")
    return theories


def load_cache(path: Path, canonical: str) -> tuple[dict, dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        cached = {key: payload[key].copy() for key in payload.files}
    cached_smiles = str(cached["canonical_smiles"].item())
    if cached_smiles != canonical:
        raise ValueError(
            f"Cache identity mismatch: expected {canonical!r}, "
            f"found {cached_smiles!r}")
    signature = json.loads(str(cached["signature"].item()))
    return cached, signature


def initialization_args(signature: dict) -> SimpleNamespace:
    """Reconstruct only the CPU initialization portion of FullML policy."""
    return SimpleNamespace(
        seed=int(signature["seed"]),
        num_conformers=int(signature["num_conformers"]),
        max_opt_conformers=int(signature["max_opt_conformers"]),
        etkdg_prune_rms=float(signature["etkdg_prune_rms"]),
        ff_energy_window=float(signature["ff_energy_window_kcal_mol"]),
        rdkit_max_iters=int(signature["rdkit_max_iters"]),
        force_coordgen_fallback=False,
    )


def rdkit_heavy_graph(canonical: str) -> nx.Graph:
    molecule = Chem.MolFromSmiles(canonical)
    if molecule is None:
        raise ValueError(f"Cannot parse canonical SMILES {canonical!r}")
    graph = nx.Graph()
    for atom in molecule.GetAtoms():
        graph.add_node(
            atom.GetIdx(),
            atomic_number=atom.GetAtomicNum(),
            hydrogen_neighbors=int(atom.GetTotalNumHs(includeNeighbors=True)),
        )
    for bond in molecule.GetBonds():
        graph.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    return graph


def inferred_reference_graph(
        atomic_numbers: np.ndarray, coordinates: np.ndarray,
        radius_scale: float) -> nx.Graph:
    graph = nx.Graph()
    heavy_indices = np.flatnonzero(atomic_numbers > 1)
    hydrogen_indices = np.flatnonzero(atomic_numbers == 1)
    for index in heavy_indices:
        hydrogen_neighbors = sum(
            np.linalg.norm(coordinates[int(index)] - coordinates[int(hydrogen)])
            <= radius_scale * (
                covalent_radii[int(atomic_numbers[index])]
                + covalent_radii[1])
            for hydrogen in hydrogen_indices
        )
        graph.add_node(
            int(index),
            atomic_number=int(atomic_numbers[index]),
            hydrogen_neighbors=int(hydrogen_neighbors),
        )
    for offset, left in enumerate(heavy_indices):
        for right in heavy_indices[offset + 1:]:
            cutoff = radius_scale * (
                covalent_radii[int(atomic_numbers[left])]
                + covalent_radii[int(atomic_numbers[right])])
            distance = float(np.linalg.norm(
                coordinates[int(left)] - coordinates[int(right)]))
            if distance <= cutoff:
                graph.add_edge(int(left), int(right))
    return graph


def kabsch_rmsd(reference: np.ndarray, prediction: np.ndarray) -> float:
    mask = np.ones(len(reference), dtype=bool)
    return aligned_rmsd(reference, prediction, mask)


def geometry_metrics(
        canonical: str,
        reference_numbers: np.ndarray,
        reference_coordinates: np.ndarray,
        predicted_numbers: np.ndarray,
        predicted_coordinates: np.ndarray,
        max_isomorphisms: int,
) -> tuple[dict, np.ndarray, bool, float]:
    """Find the symmetry-aware heavy-atom mapping and score one geometry."""
    rdkit_graph = rdkit_heavy_graph(canonical)
    predicted_heavy = np.flatnonzero(predicted_numbers > 1)
    rdkit_numbers = np.asarray([
        rdkit_graph.nodes[index]["atomic_number"]
        for index in range(rdkit_graph.number_of_nodes())
    ])
    if not np.array_equal(predicted_numbers[predicted_heavy], rdkit_numbers):
        raise ValueError(
            "FullML atom order no longer matches canonical RDKit atom order")

    matcher = None
    radius_scale = math.nan
    for candidate_scale in (1.15, 1.10, 1.20, 1.25, 1.30):
        reference_graph = inferred_reference_graph(
            reference_numbers, reference_coordinates, candidate_scale)
        candidate = nx.algorithms.isomorphism.GraphMatcher(
            reference_graph,
            rdkit_graph,
            node_match=lambda left, right: (
                left["atomic_number"] == right["atomic_number"]
                and left["hydrogen_neighbors"]
                == right["hydrogen_neighbors"]),
        )
        if candidate.is_isomorphic():
            matcher = candidate
            radius_scale = candidate_scale
            break
    if matcher is None:
        raise ValueError("Could not recover DFT heavy-atom connectivity")

    reference_order = np.asarray(sorted(matcher.G1.nodes), dtype=np.int64)
    reference = reference_coordinates[reference_order]
    best_rmsd = float("inf")
    best_prediction = None
    best_order = None
    mappings_tested = 0
    truncated = False
    for mapping in matcher.isomorphisms_iter():
        if mappings_tested == max_isomorphisms:
            truncated = True
            break
        rdkit_order = np.asarray(
            [mapping[int(index)] for index in reference_order], dtype=np.int64)
        prediction = predicted_coordinates[rdkit_order]
        rmsd = kabsch_rmsd(reference, prediction)
        mappings_tested += 1
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_prediction = prediction
            best_order = rdkit_order
    if best_prediction is None:
        raise ValueError("No element-preserving heavy-atom mapping was found")

    reference_distances = []
    prediction_distances = []
    node_position = {
        int(atom_index): position
        for position, atom_index in enumerate(reference_order)
    }
    for left, right in matcher.G1.edges:
        i, j = node_position[int(left)], node_position[int(right)]
        reference_distances.append(float(np.linalg.norm(reference[i] - reference[j])))
        prediction_distances.append(float(
            np.linalg.norm(best_prediction[i] - best_prediction[j])))
    reference_distances = np.asarray(reference_distances)
    prediction_distances = np.asarray(prediction_distances)

    upper = np.triu_indices(len(reference), k=1)
    reference_pairs = np.linalg.norm(
        reference[:, None, :] - reference[None, :, :], axis=-1)[upper]
    prediction_pairs = np.linalg.norm(
        best_prediction[:, None, :] - best_prediction[None, :, :], axis=-1)[upper]
    mapping_context = {
        "reference_order": reference_order,
        "predicted_order": best_order,
        "bond_pairs": np.asarray([
            (node_position[int(left)], node_position[int(right)])
            for left, right in matcher.G1.edges
        ], dtype=np.int64),
    }
    return ({
        "heavy_atom_rmsd_A": best_rmsd,
        "heavy_bond_mae_A": float(np.mean(np.abs(
            reference_distances - prediction_distances))),
        "heavy_pair_distance_mae_A": float(np.mean(np.abs(
            reference_pairs - prediction_pairs))),
        "atom_mappings_tested": mappings_tested,
    }, mapping_context, truncated, radius_scale)


def fixed_mapping_metrics(
        reference_coordinates: np.ndarray,
        mapping_context: dict,
        candidate_coordinates: np.ndarray,
) -> dict:
    """Use the final geometry's best symmetry mapping for initial metrics."""
    reference = reference_coordinates[mapping_context["reference_order"]]
    initial = candidate_coordinates[mapping_context["predicted_order"]]
    upper = np.triu_indices(len(reference), k=1)
    reference_pairs = np.linalg.norm(
        reference[:, None, :] - reference[None, :, :], axis=-1)[upper]
    initial_pairs = np.linalg.norm(
        initial[:, None, :] - initial[None, :, :], axis=-1)[upper]
    bond_errors = []
    for left, right in mapping_context["bond_pairs"]:
        bond_errors.append(abs(
            np.linalg.norm(initial[left] - initial[right])
            - np.linalg.norm(reference[left] - reference[right])))
    return {
        "initial_heavy_atom_rmsd_A": kabsch_rmsd(reference, initial),
        "initial_heavy_bond_mae_A": float(np.mean(bond_errors)),
        "initial_heavy_pair_distance_mae_A": float(np.mean(np.abs(
            reference_pairs - initial_pairs))),
    }


def closest_initial_candidate(prepared: dict, final_coordinates: np.ndarray):
    candidates = prepared["candidates"] + prepared.get("rescue_candidates", [])
    heavy = prepared["numbers"] > 1
    distances = [
        aligned_rmsd(candidate.positions, final_coordinates, heavy)
        for candidate in candidates
    ]
    index = int(np.argmin(distances))
    return candidates[index], index, float(distances[index])


def finite_summary(values: pd.Series) -> dict:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"n": 0}
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
    }


def main() -> None:
    args = parse_args()
    if args.max_isomorphisms < 1:
        raise ValueError("--max-isomorphisms must be positive")

    molecules = load_split_molecules(args.dataset / f"{args.split}.lmdb")
    molecules = sample_molecules(molecules, args.num_molecules, args.seed)
    theories = load_theory_index(
        args.dataset / "theory_records.lmdb",
        {item["theory_id"] for item in molecules},
    )
    print(json.dumps({
        "split": args.split,
        "unique_molecules": len(molecules),
        "cache_dir": str(args.fullml_cache_dir),
    }, indent=2))

    rows = []
    signatures = Counter()
    for item in tqdm(molecules, desc="Geometry relaxation benchmark"):
        row = dict(item)
        row["error"] = ""
        try:
            theory = theories[item["theory_id"]]
            reference_numbers = np.asarray(
                theory["atomic_numbers"], dtype=np.int64).reshape(-1)
            reference_coordinates = np.asarray(
                theory["coordinates"], dtype=np.float64).reshape(-1, 3)
            cache_path = args.fullml_cache_dir / f"{item['molecule_key']}.npz"
            cached, signature = load_cache(
                cache_path, item["canonical_smiles"])
            signature_text = json.dumps(signature, sort_keys=True)
            signatures[signature_text] += 1

            predicted_numbers = np.asarray(
                cached["atomic_numbers"], dtype=np.int64).reshape(-1)
            final_coordinates = np.asarray(
                cached["coordinates"], dtype=np.float64).reshape(-1, 3)
            if sorted(reference_numbers.tolist()) != sorted(predicted_numbers.tolist()):
                raise ValueError("DFT and FullML atomic compositions differ")

            prepared = prepare_one(
                item["canonical_smiles"], initialization_args(signature))
            initial, initial_rank, initial_to_final = closest_initial_candidate(
                prepared, final_coordinates)

            final_metrics, mapping_context, truncated, radius_scale = geometry_metrics(
                item["canonical_smiles"], reference_numbers,
                reference_coordinates, predicted_numbers, final_coordinates,
                args.max_isomorphisms)
            initial_metrics = fixed_mapping_metrics(
                reference_coordinates, mapping_context, initial.positions)

            row.update({
                "n_atoms": int(len(predicted_numbers)),
                "heavy_atom_count": int(np.count_nonzero(predicted_numbers > 1)),
                "qme14s_heavy_atom_ood": bool(
                    cached["qme14s_heavy_atom_ood"].item()),
                "optimization_converged": bool(
                    cached["optimization_converged"].item()),
                "final_fmax_eV_A": float(
                    cached["optimization_final_fmax_eV_A"].item()),
                "fire_steps": int(cached["optimization_fire_steps"].item()),
                "lbfgs_steps": int(cached["optimization_lbfgs_steps"].item()),
                "optimization_method": str(cached["optimization_method"].item()),
                "initial_geometry_method": str(cached["force_field"].item()),
                "generated_conformers": int(cached["generated_conformers"].item()),
                "optimized_conformers": int(cached["optimized_conformers"].item()),
                "initial_candidate_rank": initial_rank,
                "initial_to_final_heavy_rmsd_A": initial_to_final,
                "reference_connectivity_radius_scale": radius_scale,
                "mapping_search_truncated": truncated,
                **initial_metrics,
                "final_heavy_atom_rmsd_A": final_metrics["heavy_atom_rmsd_A"],
                "final_heavy_bond_mae_A": final_metrics["heavy_bond_mae_A"],
                "final_heavy_pair_distance_mae_A": final_metrics[
                    "heavy_pair_distance_mae_A"],
                "atom_mappings_tested": final_metrics["atom_mappings_tested"],
            })
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        rows.append(row)

    table = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "per_molecule.csv", index=False)
    failures = table[table["error"].astype(bool)].copy()
    failures.to_csv(args.output_dir / "failures.csv", index=False)
    valid = table[~table["error"].astype(bool)].copy()
    valid["heavy_atom_range"] = pd.cut(
        valid["heavy_atom_count"], bins=SIZE_BINS, labels=SIZE_LABELS,
        include_lowest=True)

    metric_fields = (
        "initial_heavy_atom_rmsd_A", "final_heavy_atom_rmsd_A",
        "initial_heavy_bond_mae_A", "final_heavy_bond_mae_A",
        "initial_heavy_pair_distance_mae_A",
        "final_heavy_pair_distance_mae_A", "final_fmax_eV_A",
        "fire_steps", "lbfgs_steps",
    )
    summary = {
        "version": "harmospec-geometry-relaxation-v1",
        "dataset": str(args.dataset),
        "split": args.split,
        "fullml_cache_dir": str(args.fullml_cache_dir),
        "selection": (
            "all unique split molecules" if args.num_molecules == 0
            else f"seeded random sample of {args.num_molecules} unique molecules"),
        "seed": args.seed,
        "requested_molecules": len(molecules),
        "evaluated_molecules": len(valid),
        "failed_comparisons": len(failures),
        "optimization_converged": int(valid["optimization_converged"].sum()),
        "optimization_convergence_rate": float(
            valid["optimization_converged"].mean()) if len(valid) else math.nan,
        "rmsd_improved_fraction": float((
            valid["final_heavy_atom_rmsd_A"]
            < valid["initial_heavy_atom_rmsd_A"]).mean()) if len(valid) else math.nan,
        "bond_mae_improved_fraction": float((
            valid["final_heavy_bond_mae_A"]
            < valid["initial_heavy_bond_mae_A"]).mean()) if len(valid) else math.nan,
        "metrics": {
            field: finite_summary(valid[field]) for field in metric_fields
        },
        "cache_signatures": [
            {"count": count, "signature": json.loads(signature)}
            for signature, count in signatures.items()
        ],
        "metric_notes": {
            "heavy_atom_rmsd_A": (
                "Kabsch-aligned and minimized over topology- and "
                "element-preserving molecular automorphisms"),
            "heavy_bond_mae_A": (
                "MAE of bonded heavy-atom distances under the same mapping"),
            "heavy_pair_distance_mae_A": (
                "MAE over every pair of heavy atoms; sensitive to conformer changes"),
            "reference": (
                "fixed DFT geometry selected independently as the HarmoSpec "
                "theory medoid; never used during FullML optimization"),
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")

    grouped = valid.groupby(
        "heavy_atom_range", observed=False, dropna=False)
    size_rows = []
    for label, group in grouped:
        if group.empty:
            continue
        size_rows.append({
            "heavy_atom_range": str(label),
            "molecules": len(group),
            "convergence_rate": float(group["optimization_converged"].mean()),
            **{
                f"{field}_mean": finite_summary(group[field]).get("mean", math.nan)
                for field in metric_fields
            },
        })
    pd.DataFrame(size_rows).to_csv(
        args.output_dir / "by_heavy_atom_count.csv", index=False)

    print(json.dumps(summary, indent=2))
    print(f"Per-molecule metrics: {args.output_dir / 'per_molecule.csv'}")
    print(f"Size-stratified metrics: {args.output_dir / 'by_heavy_atom_count.csv'}")


if __name__ == "__main__":
    main()
