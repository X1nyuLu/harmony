#!/usr/bin/env python3
"""Audit projected Hessian stability at production EqV3-relaxed geometries.

The FullML cache already contains the final coordinates produced by the exact
deployment optimizer. This script does not repeat geometry optimization. It
loads one cached geometry per molecule, predicts only Hi/Hij, projects the
mass-weighted translation/rotation subspace, and reports imaginary-frequency
sensitivity at 0, -20, -50, and -100 cm^-1 without empirical scaling.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.constant import atom_masses  # noqa: E402
from physical_validation.hessian_utils import (  # noqa: E402
    Irreps2Cartesian,
    as_cartesian,
    assemble_hessian,
    internal_eigensystem,
)
from physical_validation.utils import load_model, redact_path  # noqa: E402
from scripts.harmospec.benchmark_geometry_relaxation import (  # noqa: E402
    load_cache,
    load_split_molecules,
    sample_molecules,
)
from utils.graph import radius_directed_edges  # noqa: E402


THRESHOLDS_CM1 = (0, 20, 50, 100)


class RelaxedGeometryDataset(Dataset):
    def __init__(self, items: list[dict]):
        super().__init__()
        self.items = items

    def len(self) -> int:
        return len(self.items)

    def get(self, index: int) -> Data:
        item = self.items[index]
        return Data(
            x=torch.as_tensor(item["atomic_numbers"], dtype=torch.long),
            pos=torch.as_tensor(item["coordinates"], dtype=torch.float32),
            natoms=torch.tensor([len(item["atomic_numbers"])], dtype=torch.long),
            molecule_index=torch.tensor([index], dtype=torch.long),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--Hi-ckpt", type=Path,
        default=Path("checkpoints/qme14s-opt/Hi/equiformer_v3_l6_c128_d6/"
                     "2026-07-31-08-11-5dfeca/epoch199.pth"),
    )
    parser.add_argument(
        "--Hij-ckpt", type=Path,
        default=Path("checkpoints/qme14s-opt/Hij/equiformer_v3_l6_c128_d6/"
                     "2026-07-31-08-12-8652e3/epoch198.pth"),
    )
    parser.add_argument("--dataset", type=Path, default=Path("datasets/harmospec-v3"))
    parser.add_argument(
        "--fullml-cache-dir", type=Path,
        default=Path("datasets/harmospec-v3-eqv3-fullml-cache"),
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument(
        "--num-molecules", type=int, default=0,
        help="Number of unique molecules; zero evaluates the complete split",
    )
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--stage-a-cutoff", type=float, default=5.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("physical_validation/results/harmospec_v3_relaxed_stability"),
    )
    args = parser.parse_args()
    if args.num_molecules < 0:
        parser.error("--num-molecules must be non-negative")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.stage_a_cutoff <= 0:
        parser.error("--stage-a-cutoff must be positive")
    return args


def load_items(args: argparse.Namespace) -> list[dict]:
    molecules = load_split_molecules(args.dataset / f"{args.split}.lmdb")
    molecules = sample_molecules(molecules, args.num_molecules, args.seed)
    items = []
    for molecule in tqdm(molecules, desc="Load FullML geometries"):
        cache_path = args.fullml_cache_dir / f"{molecule['molecule_key']}.npz"
        cached, signature = load_cache(cache_path, molecule["canonical_smiles"])
        numbers = np.asarray(cached["atomic_numbers"], dtype=np.int64).reshape(-1)
        coordinates = np.asarray(cached["coordinates"], dtype=np.float32).reshape(-1, 3)
        if coordinates.shape != (len(numbers), 3):
            raise ValueError(f"Invalid cached geometry: {cache_path}")
        if not bool(cached["optimization_converged"].item()):
            raise ValueError(f"Unconverged production geometry: {cache_path}")
        cache_cutoff = float(signature["stage_a_graph_cutoff_A"])
        if not math.isclose(cache_cutoff, args.stage_a_cutoff, abs_tol=1e-8):
            raise ValueError(
                f"Cache cutoff {cache_cutoff} disagrees with "
                f"--stage-a-cutoff {args.stage_a_cutoff}")
        items.append({
            **molecule,
            "atomic_numbers": numbers,
            "coordinates": coordinates,
            "heavy_atom_count": int(np.count_nonzero(numbers > 1)),
            "optimization_final_fmax_eV_A": float(
                cached["optimization_final_fmax_eV_A"].item()),
        })
    return items


def local_edges(
    edge_index: torch.Tensor,
    node_batch: torch.Tensor,
    molecule: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    node_mask = node_batch == molecule
    node_ids = node_mask.nonzero(as_tuple=True)[0]
    edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    remap = torch.full(
        (len(node_batch),), -1, dtype=torch.long, device=node_batch.device)
    remap[node_ids] = torch.arange(len(node_ids), device=node_batch.device)
    return node_mask, edge_mask, remap[edge_index[:, edge_mask]]


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "median": float(np.median(array)),
        "p5": float(np.percentile(array, 5)),
        "p95": float(np.percentile(array, 95)),
        "min": float(array.min()),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    items = load_items(args)
    dataset = RelaxedGeometryDataset(items)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )
    hi_model, hi_config = load_model(
        str(args.Hi_ckpt), task="Hi", device=device)
    hij_model, hij_config = load_model(
        str(args.Hij_ckpt), task="Hij", device=device)
    if hi_config["is_grad"] or hij_config["is_grad"]:
        raise ValueError("Relaxed stability requires direct Hi/Hij checkpoints")
    converter = Irreps2Cartesian().to(device)

    rows = []
    offset = 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Projected stability"):
            batch = batch.to(device)
            edge_index = radius_directed_edges(
                batch.pos, cutoff=args.stage_a_cutoff, batch=batch.batch)
            batch.edge_index = edge_index
            hi = as_cartesian(
                hi_model(batch, return_loss=False)["Hi"],
                converter, rank=2, symmetric=True)
            hij = as_cartesian(
                hij_model(batch, return_loss=False)["Hij"],
                converter, rank=2, symmetric=False)
            n_molecules = int(batch.batch.max().item()) + 1
            for molecule in range(n_molecules):
                item = items[offset + molecule]
                nodes, edges, local_edge_index = local_edges(
                    edge_index, batch.batch, molecule)
                numbers = batch.x[nodes].long().reshape(-1)
                masses = atom_masses.to(
                    device=device, dtype=torch.float64)[numbers]
                hessian = assemble_hessian(
                    hi[nodes], hij[edges], local_edge_index)
                _, frequencies, n_rigid, rigid_residual = internal_eigensystem(
                    hessian, batch.pos[nodes], masses)
                row = {
                    "sample_index": offset + molecule,
                    "molecule_key": item["molecule_key"],
                    "molecule_id": item["molecule_id"],
                    "canonical_smiles": item["canonical_smiles"],
                    "n_atoms": int(len(numbers)),
                    "heavy_atom_count": item["heavy_atom_count"],
                    "n_rigid_modes": n_rigid,
                    "n_internal_modes": int(len(frequencies)),
                    "min_projected_frequency_cm1": float(frequencies.min()),
                    "rigid_subspace_residual_rel": rigid_residual,
                    "optimization_final_fmax_eV_A": item[
                        "optimization_final_fmax_eV_A"],
                }
                for threshold in THRESHOLDS_CM1:
                    below = frequencies < -float(threshold)
                    suffix = f"below_{threshold}_cm1"
                    row[f"n_imaginary_{suffix}"] = int(below.sum())
                    row[f"no_imaginary_{suffix}"] = int(not bool(below.any()))
                rows.append(row)
            offset += n_molecules

    if len(rows) != len(items):
        raise RuntimeError(f"Evaluated {len(rows)} of {len(items)} molecules")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_molecule.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "schema_version": "physical-validation-relaxed-stability-v1",
        "dataset": str(args.dataset),
        "split": args.split,
        "fullml_cache_dir": str(args.fullml_cache_dir),
        "selection": (
            "all unique split molecules" if args.num_molecules == 0
            else f"seeded sample of {args.num_molecules} unique molecules"),
        "n_molecules": len(rows),
        "frequency_scale": 1.0,
        "protocol": (
            "Hi/Hij at cached production EqV3-relaxed coordinates; explicit "
            "mass-weighted geometric projection of translations/rotations"),
        "Hi_checkpoint": redact_path(str(args.Hi_ckpt.resolve())),
        "Hij_checkpoint": redact_path(str(args.Hij_ckpt.resolve())),
        "stage_a_cutoff_A": args.stage_a_cutoff,
        "minimum_projected_frequency_cm1": summarize([
            row["min_projected_frequency_cm1"] for row in rows]),
        "stability": {},
    }
    for threshold in THRESHOLDS_CM1:
        suffix = f"below_{threshold}_cm1"
        passed = sum(row[f"no_imaginary_{suffix}"] for row in rows)
        summary["stability"][suffix] = {
            "passing_molecules": passed,
            "failing_molecules": len(rows) - passed,
            "passing_percent": 100.0 * passed / len(rows),
        }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Per-molecule metrics: {csv_path}")
    print(f"Summary:              {summary_path}")


if __name__ == "__main__":
    main()
