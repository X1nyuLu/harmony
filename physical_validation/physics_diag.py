#!/usr/bin/env python3
"""Reproducible physical diagnostics for predicted Hessian blocks.

Direct and gradient-derived checkpoints share the same evaluation path. Two
protocols answer different questions: frequency MAE/VDOS follow the DetaNet
sorted 5/6-mode truncation convention without empirical scaling, while
minimum stability is assessed after geometric rigid-body projection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.constant import atom_masses
from physical_validation.hessian_utils import (
    Irreps2Cartesian,
    as_cartesian,
    assemble_hessian,
    detanet_truncated_frequencies,
    gaussian_vdos,
    internal_eigensystem,
)
from physical_validation.utils import load_model, redact_path
from utils.dataloader import QM9SDataset, QMe14SDataset, l2convert


def finite(value):
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(values, prefix: str) -> dict:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    keys = ("mean", "std", "median", "p5", "p95", "max")
    if not len(array):
        return {f"{prefix}_{key}": None for key in keys}
    return {
        f"{prefix}_mean": float(array.mean()),
        f"{prefix}_std": float(array.std()),
        f"{prefix}_median": float(np.median(array)),
        f"{prefix}_p5": float(np.percentile(array, 5)),
        f"{prefix}_p95": float(np.percentile(array, 95)),
        f"{prefix}_max": float(array.max()),
    }


def build_loader(dataset_name: str, split: str, batch_size: int, workers: int):
    dataset_class = QMe14SDataset if "qme14s" in dataset_name else QM9SDataset
    lmdb_path = ROOT / "datasets" / dataset_name / f"{split}.lmdb"
    dataset = dataset_class(str(lmdb_path))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    return dataset, loader, lmdb_path


def predict(model, config: dict, batch, task: str) -> torch.Tensor:
    context = torch.enable_grad() if config["is_grad"] else torch.inference_mode()
    with context:
        output = model(batch, return_loss=False)[task]
    return output.detach()


def local_edge_index(batch, molecule: int, node_indices: torch.Tensor):
    edge_mask = (
        (batch.batch[batch.edge_index[0]] == molecule)
        & (batch.batch[batch.edge_index[1]] == molecule)
    )
    remap = torch.full(
        (batch.x.shape[0],), -1, dtype=torch.long, device=batch.edge_index.device
    )
    remap[node_indices] = torch.arange(node_indices.numel(), device=batch.edge_index.device)
    return remap[batch.edge_index[:, edge_mask]], edge_mask


def reciprocal_hij_error(hij: torch.Tensor, edge_index: torch.Tensor):
    directed = {
        (int(src), int(dst)): index
        for index, (src, dst) in enumerate(edge_index.T.tolist())
    }
    errors = []
    unmatched = 0
    for (src, dst), index in directed.items():
        if src >= dst:
            continue
        reverse = directed.get((dst, src))
        if reverse is None:
            unmatched += 1
            continue
        reference = hij[index].norm().clamp_min(1e-12)
        errors.append(float((hij[index] - hij[reverse].T).norm() / reference))
    return float(np.mean(errors)) if errors else float("nan"), len(errors), unmatched


def sum_rule_error(hi: torch.Tensor, hij: torch.Tensor, edge_index: torch.Tensor):
    accumulation = torch.zeros_like(hi)
    accumulation.index_add_(0, edge_index[1], hij)
    relative = (hi + accumulation).norm(dim=(-2, -1)) / hi.norm(dim=(-2, -1)).clamp_min(1e-12)
    return float(relative.mean()), float(relative.max())


def evaluate(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    converter = Irreps2Cartesian().to(device)
    model_hi, config_hi = load_model(
        args.Hi_ckpt, task="Hi", model_name=args.Hi_model, device=device
    )
    model_hij, config_hij = load_model(
        args.Hij_ckpt, task="Hij", model_name=args.Hij_model, device=device
    )
    dataset, loader, dataset_path = build_loader(
        args.ds, args.split, args.batch_size, args.num_workers
    )
    frequency_grid = torch.linspace(
        args.vdos_min_cm1,
        args.vdos_max_cm1,
        args.vdos_points,
        dtype=torch.float64,
        device=device,
    )
    rows = []
    frequency_pairs = []
    sample_index = 0
    total_pairs = 0
    total_unmatched = 0

    for batch in tqdm(loader, desc="Physical diagnostics"):
        if args.max_mols is not None and sample_index >= args.max_mols:
            break
        batch = batch.to(device)
        hi_output = predict(model_hi, config_hi, batch, "Hi")
        hij_output = predict(model_hij, config_hij, batch, "Hij")
        hi_pred = as_cartesian(hi_output, converter, rank=2, symmetric=True)
        hij_pred = as_cartesian(hij_output, converter, rank=2, symmetric=False)
        hi_dft = l2convert(batch.Hi).to(device)
        hij_dft = l2convert(batch.Hij).to(device)
        n_molecules = int(batch.batch.max().item()) + 1

        for molecule in range(n_molecules):
            if args.max_mols is not None and sample_index >= args.max_mols:
                break
            node_mask = batch.batch == molecule
            node_indices = node_mask.nonzero(as_tuple=True)[0]
            n_atoms = int(node_indices.numel())
            if n_atoms < 2:
                continue
            edges, edge_mask = local_edge_index(batch, molecule, node_indices)
            positions = batch.pos[node_mask]
            atomic_numbers = batch.x[node_mask].long().reshape(-1)
            masses = atom_masses.to(device=device, dtype=torch.float64)[atomic_numbers]
            pred_hi = hi_pred[node_mask]
            pred_hij = hij_pred[edge_mask]
            ref_hi = hi_dft[node_mask]
            ref_hij = hij_dft[edge_mask]

            hi_symmetry = (
                (pred_hi - pred_hi.transpose(-1, -2)).norm(dim=(-2, -1))
                / pred_hi.norm(dim=(-2, -1)).clamp_min(1e-12)
            )
            hij_reciprocity, pair_count, unmatched = reciprocal_hij_error(pred_hij, edges)
            total_pairs += pair_count
            total_unmatched += unmatched
            sum_mean, sum_max = sum_rule_error(pred_hi, pred_hij, edges)

            pred_hessian = assemble_hessian(pred_hi, pred_hij, edges)
            ref_hessian = assemble_hessian(ref_hi, ref_hij, edges)
            _, projected_pred_frequency, n_rigid, rigid_residual = internal_eigensystem(
                pred_hessian, positions, masses
            )
            _, projected_ref_frequency, ref_n_rigid, ref_rigid_residual = internal_eigensystem(
                ref_hessian, positions, masses
            )
            pred_frequency, benchmark_n_rigid = detanet_truncated_frequencies(
                pred_hessian, positions, masses
            )
            ref_frequency, ref_benchmark_n_rigid = detanet_truncated_frequencies(
                ref_hessian, positions, masses
            )
            if projected_pred_frequency.numel() != projected_ref_frequency.numel():
                raise RuntimeError(
                    f"Internal-mode mismatch at sample {sample_index}: "
                    f"pred={projected_pred_frequency.numel()} "
                    f"ref={projected_ref_frequency.numel()}"
                )
            if pred_frequency.numel() != ref_frequency.numel():
                raise RuntimeError(
                    f"DetaNet frequency-vector mismatch at sample {sample_index}: "
                    f"pred={pred_frequency.numel()} ref={ref_frequency.numel()}"
                )

            # Frequency fidelity: DetaNet convention, explicitly unscaled.
            delta = pred_frequency - ref_frequency
            if getattr(args, "export_frequency_pairs", False):
                frequency_pairs.extend(
                    {"sample_index": sample_index, "mode_rank": rank,
                     "target_frequency_cm1": target, "pred_frequency_cm1": prediction}
                    for rank, (target, prediction) in enumerate(zip(
                        ref_frequency.detach().cpu().tolist(),
                        pred_frequency.detach().cpu().tolist()))
                )
            pred_vdos = gaussian_vdos(pred_frequency, frequency_grid, args.vdos_sigma_cm1)
            ref_vdos = gaussian_vdos(ref_frequency, frequency_grid, args.vdos_sigma_cm1)
            # These frequencies already live in the geometrically projected
            # vibrational subspace. Report both a strict sign test and fixed
            # sensitivity thresholds instead of hiding the result behind one
            # configurable cutoff.
            imaginary = projected_pred_frequency < -args.imag_threshold_cm1
            ref_imaginary = projected_ref_frequency < -args.imag_threshold_cm1
            row = {
                    "sample_index": sample_index,
                    "n_atoms": n_atoms,
                    "n_internal_modes": int(projected_pred_frequency.numel()),
                    "n_rigid_modes": n_rigid,
                    "reference_n_rigid_modes": ref_n_rigid,
                    "frequency_benchmark_n_rigid_modes": benchmark_n_rigid,
                    "reference_frequency_benchmark_n_rigid_modes": (
                        ref_benchmark_n_rigid),
                    "hi_symmetry_rel": float(hi_symmetry.mean()),
                    "hij_reciprocity_rel": hij_reciprocity,
                    "hij_reciprocal_pairs": pair_count,
                    "sum_rule_mean_rel": sum_mean,
                    "sum_rule_max_rel": sum_max,
                    "rigid_subspace_residual_rel": rigid_residual,
                    "reference_rigid_subspace_residual_rel": ref_rigid_residual,
                    "n_imaginary": int(imaginary.sum()),
                    "imaginary_fraction": float(imaginary.float().mean()),
                    "all_real": int(not bool(imaginary.any())),
                    "reference_n_imaginary": int(ref_imaginary.sum()),
                    "reference_imaginary_fraction": float(ref_imaginary.float().mean()),
                    "reference_all_real": int(not bool(ref_imaginary.any())),
                    "min_frequency_cm1": float(projected_pred_frequency.min()),
                    "reference_min_frequency_cm1": float(
                        projected_ref_frequency.min()),
                    "detanet_min_frequency_cm1": float(pred_frequency.min()),
                    "reference_detanet_min_frequency_cm1": float(
                        ref_frequency.min()),
                    "frequency_mae_cm1": float(delta.abs().mean()),
                    "frequency_rmse_cm1": float(delta.square().mean().sqrt()),
                    "frequency_vdos_cosine": float(torch.dot(pred_vdos, ref_vdos)),
            }
            for threshold in (0, 20, 50, 100):
                pred_below = projected_pred_frequency < -float(threshold)
                ref_below = projected_ref_frequency < -float(threshold)
                suffix = f"below_{threshold}_cm1"
                row[f"n_imaginary_{suffix}"] = int(pred_below.sum())
                row[f"imaginary_fraction_{suffix}"] = float(
                    pred_below.float().mean())
                row[f"no_imaginary_{suffix}"] = int(
                    not bool(pred_below.any()))
                row[f"reference_n_imaginary_{suffix}"] = int(
                    ref_below.sum())
                row[f"reference_imaginary_fraction_{suffix}"] = float(
                    ref_below.float().mean())
                row[f"reference_no_imaginary_{suffix}"] = int(
                    not bool(ref_below.any()))
            rows.append(row)
            sample_index += 1

    metrics = {}
    metric_names = (
        "hi_symmetry_rel",
        "hij_reciprocity_rel",
        "sum_rule_mean_rel",
        "rigid_subspace_residual_rel",
        "imaginary_fraction",
        "reference_imaginary_fraction",
        "frequency_mae_cm1",
        "frequency_rmse_cm1",
        "frequency_vdos_cosine",
    )
    for metric in metric_names:
        metrics.update(describe([row[metric] for row in rows], metric))
    for threshold in (0, 20, 50, 100):
        suffix = f"below_{threshold}_cm1"
        for prefix in ("imaginary_fraction", "reference_imaginary_fraction"):
            metric = f"{prefix}_{suffix}"
            metrics.update(describe([row[metric] for row in rows], metric))
    metrics["all_real_fraction"] = float(np.mean([row["all_real"] for row in rows]))
    metrics["all_real_percent"] = 100.0 * metrics["all_real_fraction"]
    metrics["reference_all_real_fraction"] = float(
        np.mean([row["reference_all_real"] for row in rows])
    )
    metrics["reference_all_real_percent"] = 100.0 * metrics["reference_all_real_fraction"]
    for threshold in (0, 20, 50, 100):
        suffix = f"below_{threshold}_cm1"
        pred_key = f"no_imaginary_{suffix}"
        ref_key = f"reference_no_imaginary_{suffix}"
        metrics[f"no_imaginary_{suffix}_fraction"] = float(
            np.mean([row[pred_key] for row in rows]))
        metrics[f"no_imaginary_{suffix}_percent"] = (
            100.0 * metrics[f"no_imaginary_{suffix}_fraction"])
        metrics[f"reference_no_imaginary_{suffix}_fraction"] = float(
            np.mean([row[ref_key] for row in rows]))
        metrics[f"reference_no_imaginary_{suffix}_percent"] = (
            100.0 * metrics[f"reference_no_imaginary_{suffix}_fraction"])
    summary = {
        "schema_version": "physical-validation-hessian-v3",
        "provenance": {
            "Hi_checkpoint": redact_path(os.path.abspath(args.Hi_ckpt)),
            "Hij_checkpoint": redact_path(os.path.abspath(args.Hij_ckpt)),
            "Hi_checkpoint_sha256": None if args.skip_checkpoint_hash else file_sha256(args.Hi_ckpt),
            "Hij_checkpoint_sha256": None if args.skip_checkpoint_hash else file_sha256(args.Hij_ckpt),
            "Hi_model": config_hi,
            "Hij_model": config_hij,
            "dataset": args.ds,
            "split": args.split,
            "dataset_path": redact_path(str(dataset_path)),
            "dataset_records": len(dataset),
            "dataset_file_size": dataset_path.stat().st_size,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "device": str(device),
            "arguments": vars(args),
        },
        "protocols": {
            "frequency_fidelity": (
                "sorted full mass-weighted Hessian; drop 5 modes for linear "
                "or 6 for non-linear molecules; signed conversion; scale=1.0"
            ),
            "minimum_stability": (
                "explicit mass-weighted geometric projection of translations "
                "and rotations; signed internal frequencies; scale=1.0"
            ),
            "stability_thresholds_cm1": [0, -20, -50, -100],
        },
        "n_molecules": len(rows),
        "n_reciprocal_pairs": total_pairs,
        "n_unmatched_edges": total_unmatched,
        "metrics": metrics,
    }
    if getattr(args, "export_frequency_pairs", False):
        pair_path = Path(args.output_dir) / "frequency_pairs.csv"
        pair_path.parent.mkdir(parents=True, exist_ok=True)
        with pair_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_index", "mode_rank",
                "target_frequency_cm1", "pred_frequency_cm1"])
            writer.writeheader()
            writer.writerows(frequency_pairs)
        summary["frequency_pairs"] = {
            "file": "frequency_pairs.csv", "count": len(frequency_pairs),
            "pairing": "sorted frequency rank after DetaNet 5/6-mode truncation",
            "scale": 1.0, "scope": "frequency benchmark; not mode-identity or stability validation"}
        print(f"Frequency pairs: {pair_path}")
    return rows, finite(summary)


def write_outputs(rows, summary, output_dir: Path, save: str | None):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "per_molecule.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]) if rows else ["sample_index"]
        )
        writer.writeheader()
        writer.writerows(rows)
    summary_path = Path(save) if save else output_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Per-molecule metrics: {csv_path}")
    print(f"Summary:              {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--Hi-ckpt", required=True)
    parser.add_argument("--Hij-ckpt", required=True)
    parser.add_argument("--Hi-model", default=None)
    parser.add_argument("--Hij-model", default=None)
    parser.add_argument("--ds", default="qm9s")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-mols", type=int, default=None)
    parser.add_argument(
        "--scale", type=float, default=1.0,
        help="Must be 1.0; empirical spectroscopy scaling is excluded here.",
    )
    parser.add_argument(
        "--imag-threshold-cm1", type=float, default=10.0,
        help=("Legacy/custom imaginary-frequency cutoff. The output always "
              "also reports strict, -20, -50, and -100 cm^-1 sensitivity."),
    )
    parser.add_argument("--vdos-min-cm1", type=float, default=0.0)
    parser.add_argument("--vdos-max-cm1", type=float, default=4000.0)
    parser.add_argument("--vdos-points", type=int, default=2048)
    parser.add_argument("--vdos-sigma-cm1", type=float, default=20.0)
    parser.add_argument("--output-dir", default="physical_validation/results/hessian")
    parser.add_argument("--save", default=None, help="Legacy override for summary JSON")
    parser.add_argument("--skip-checkpoint-hash", action="store_true")
    parser.add_argument("--export-frequency-pairs", action="store_true",
                        help="Save unscaled sorted frequency pairs for parity plots")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not math.isclose(args.scale, 1.0, rel_tol=0.0, abs_tol=1e-12):
        parser.error(
            "physical frequency/stability validation requires --scale 1.0; "
            "the 0.965 correction belongs only to spectrum generation"
        )

    rows, summary = evaluate(args)
    write_outputs(rows, summary, Path(args.output_dir), args.save)
    metrics = summary["metrics"]
    print(json.dumps({
        "n_molecules": summary["n_molecules"],
        "frequency_rmse_cm1": metrics["frequency_rmse_cm1_mean"],
        "frequency_mae_cm1": metrics["frequency_mae_cm1_mean"],
        "frequency_vdos_cosine": metrics["frequency_vdos_cosine_mean"],
        "no_imaginary_strict_percent": metrics[
            "no_imaginary_below_0_cm1_percent"],
        "no_imaginary_below_20_cm1_percent": metrics[
            "no_imaginary_below_20_cm1_percent"],
        "no_imaginary_below_50_cm1_percent": metrics[
            "no_imaginary_below_50_cm1_percent"],
        "no_imaginary_below_100_cm1_percent": metrics[
            "no_imaginary_below_100_cm1_percent"],
        "sum_rule_rel": metrics["sum_rule_mean_rel_mean"],
    }, indent=2))


if __name__ == "__main__":
    main()
