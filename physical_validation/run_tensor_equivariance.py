#!/usr/bin/env python3
"""Rotation-equivariance audit for Stage-A spectroscopy tensors.

The four direct spectroscopy heads can be tested independently.  For each
molecule, predictions on randomly rotated coordinates are rotated back and
compared with the unrotated prediction.  Gradient checkpoints are supported as
well and keep autograd enabled during inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from tqdm import tqdm

from physical_validation.hessian_utils import Irreps2Cartesian, as_cartesian
from physical_validation.utils import load_model, redact_path
from utils.dataloader import QM9SDataset, QMe14SDataset


TASKS = {
    "Hi": {"rank": 2, "symmetric": True},
    "Hij": {"rank": 2, "symmetric": False},
    "dedipole": {"rank": 2, "symmetric": False},
    "depolar": {"rank": 3, "symmetric": False},
}


def random_rotation(generator: torch.Generator, device: torch.device) -> torch.Tensor:
    matrix = torch.randn((3, 3), generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(matrix)
    if torch.det(q) < 0:
        q[:, 0] *= -1
    return q.to(device=device, dtype=torch.float32)


def rotate_back(tensor: torch.Tensor, rotation: torch.Tensor, rank: int) -> torch.Tensor:
    if rank == 2:
        return torch.einsum("ia,nij,jb->nab", rotation, tensor, rotation)
    if rank == 3:
        return torch.einsum(
            "ia,nijk,jb,kc->nabc", rotation, tensor, rotation, rotation
        )
    raise ValueError(rank)


def predict(model, config, data, task, converter, metadata):
    context = torch.enable_grad() if config["is_grad"] else torch.inference_mode()
    with context:
        output = model(data, return_loss=False)[task]
    return as_cartesian(
        output.detach(), converter, metadata["rank"], metadata["symmetric"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", action="append", required=True, metavar="TASK=PATH",
        help="Repeat for Hi, Hij, dedipole and/or depolar.",
    )
    parser.add_argument("--model", action="append", default=[], metavar="TASK=MODEL")
    parser.add_argument("--ds", default="qm9s")
    parser.add_argument("--split", default="test")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--rotations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output-dir", default="physical_validation/results/tensor_equivariance"
    )
    args = parser.parse_args()

    checkpoints = dict(item.split("=", 1) for item in args.checkpoint)
    model_names = dict(item.split("=", 1) for item in args.model)
    unknown = set(checkpoints) - set(TASKS)
    if unknown:
        parser.error(f"Unsupported tasks: {sorted(unknown)}")
    if args.samples < 1 or args.rotations < 1:
        parser.error("--samples and --rotations must be positive")

    root = Path(__file__).resolve().parents[1]
    lmdb_path = root / "datasets" / args.ds / f"{args.split}.lmdb"
    dataset_class = QMe14SDataset if "qme14s" in args.ds else QM9SDataset
    dataset = dataset_class(str(lmdb_path))
    sample_count = min(args.samples, len(dataset))
    sample_indices = np.random.default_rng(args.seed).choice(
        len(dataset), size=sample_count, replace=False
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    converter = Irreps2Cartesian().to(device)
    rows = []
    provenance = {}

    for task, checkpoint in checkpoints.items():
        metadata = TASKS[task]
        model, config = load_model(
            checkpoint, task=task, model_name=model_names.get(task), device=device
        )
        provenance[task] = {
            "checkpoint": redact_path(str(Path(checkpoint).resolve())),
            "model": config,
        }
        for sample_index in tqdm(sample_indices, desc=f"Equivariance {task}"):
            original = Batch.from_data_list([dataset[int(sample_index)].clone()]).to(device)
            baseline = predict(model, config, original, task, converter, metadata)
            for rotation_index in range(args.rotations):
                rotation = random_rotation(generator, device)
                rotated = Batch.from_data_list([dataset[int(sample_index)].clone()]).to(device)
                rotated.pos = rotated.pos @ rotation.T
                transformed = predict(model, config, rotated, task, converter, metadata)
                recovered = rotate_back(transformed, rotation, metadata["rank"])
                difference = recovered - baseline
                rows.append({
                    "task": task,
                    "sample_index": int(sample_index),
                    "rotation_index": rotation_index,
                    "n_atoms": int(original.x.numel()),
                    "mae": float(difference.abs().mean()),
                    "relative_frobenius": float(
                        difference.norm() / baseline.norm().clamp_min(1e-12)
                    ),
                })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "schema_version": "physical-validation-equivariance-v1",
        "dataset": args.ds,
        "split": args.split,
        "samples": sample_count,
        "rotations_per_sample": args.rotations,
        "seed": args.seed,
        "provenance": provenance,
        "tasks": {},
    }
    for task in checkpoints:
        task_rows = [row for row in rows if row["task"] == task]
        relative = np.asarray([row["relative_frobenius"] for row in task_rows])
        mae = np.asarray([row["mae"] for row in task_rows])
        summary["tasks"][task] = {
            "relative_frobenius_mean": float(relative.mean()),
            "relative_frobenius_p95": float(np.percentile(relative, 95)),
            "relative_frobenius_max": float(relative.max()),
            "mae_mean": float(mae.mean()),
            "mae_p95": float(np.percentile(mae, 95)),
        }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_rotation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["tasks"], indent=2))
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
