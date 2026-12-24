"""
Force Conservativity Test via Jacobian Asymmetry (λ metric).

For a conservative force field, F = -∇E, the Jacobian J = ∂F/∂x must be
**symmetric** (Schwarz theorem / curl-free condition). Any asymmetry
indicates non-conservative forces — the model's force head is not the
exact gradient of a scalar potential.

Metric:
    λ = ||J_anti||_F / ||J||_F
where J_anti = 0.5 (J - J^T) is the antisymmetric part.

For autograd forces (F = -∇E): λ ≈ 0 (machine precision).
For direct force heads: λ > 0 (non-conservative component).

Usage:
    python -m physical_validation.run_force_conservativity_jacobian \\
        --model equiformer_v3_l6_c128_d6_grad --ds qme14s-sp --task energy-forces \\
        --n-samples 16 --target-n 16 --max-atoms 20 --eps 1e-4 --seed 42

Dependencies: torch, numpy, ase, scipy
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physical_validation.utils import (
    DEVICE,
    resolve_checkpoint,
    resolve_structures,
    redact_path,
)
from physical_validation.harmony_calculator import HarmonyCalculator


def compute_force_jacobian_asymmetry(
    calc: HarmonyCalculator,
    atoms,
    eps: float = 1e-4,
    device: str = "cuda",
) -> dict:
    """
    Compute the Jacobian asymmetry metric λ for a single structure.

    Args:
        calc: HarmonyCalculator with a loaded model.
        atoms: ASE Atoms object.
        eps: Finite-difference step size in Å.
        device: Device string.

    Returns:
        dict with lambda_val, norm_J, norm_J_anti, n_atoms, dim, elapsed_s.
    """
    from ase import Atoms

    N = len(atoms)
    dim = 3 * N
    numbers = atoms.get_atomic_numbers()
    pos0 = atoms.get_positions().copy()  # (N, 3) numpy

    # We'll perturb one DOF at a time and predict forces via HarmonyCalculator.
    # HarmonyCalculator expects an ASE Atoms object; we clone and set positions.
    J = np.zeros((dim, dim), dtype=np.float64)

    t0 = time.time()

    for j in range(dim):
        atom_idx = j // 3
        coord_idx = j % 3

        # Forward perturbation
        pos_plus = pos0.copy()
        pos_plus[atom_idx, coord_idx] += eps
        at_plus = Atoms(numbers=numbers, positions=pos_plus, cell=atoms.cell, pbc=atoms.pbc)
        at_plus.calc = calc
        F_plus = at_plus.get_forces().reshape(-1)  # (dim,)

        # Backward perturbation
        pos_minus = pos0.copy()
        pos_minus[atom_idx, coord_idx] -= eps
        at_minus = Atoms(numbers=numbers, positions=pos_minus, cell=atoms.cell, pbc=atoms.pbc)
        at_minus.calc = calc
        F_minus = at_minus.get_forces().reshape(-1)  # (dim,)

        # Central difference column
        J[:, j] = (F_plus - F_minus) / (2.0 * eps)

    elapsed = time.time() - t0

    # Antisymmetric part
    J_anti = 0.5 * (J - J.T)

    # Frobenius norms
    norm_J = float(np.sqrt(np.sum(J ** 2)))
    norm_J_anti = float(np.sqrt(np.sum(J_anti ** 2)))

    # λ metric
    if norm_J < 1e-12:
        lambda_val = 0.0
    else:
        lambda_val = norm_J_anti / norm_J

    # Also report the symmetric part norm (sanity check)
    J_sym = 0.5 * (J + J.T)
    norm_J_sym = float(np.sqrt(np.sum(J_sym ** 2)))

    return {
        "lambda": lambda_val,
        "norm_J": norm_J,
        "norm_J_anti": norm_J_anti,
        "norm_J_sym": norm_J_sym,
        "n_atoms": N,
        "dim": dim,
        "eps": eps,
        "elapsed_s": elapsed,
    }


def run_variant(
    ckpt_path: str,
    model_name: str,
    task: str,
    structures: list,
    eps: float,
    device: str,
    out_path: Path,
    energy_ckpt: str | None = None,
    force_ckpt: str | None = None,
) -> list:
    """Run Jacobian asymmetry test for one model on all structures."""
    print(f"\n{'=' * 60}")
    print(f"Model: {model_name}  (task={task})")
    if energy_ckpt is not None:
        print(f"Energy checkpoint: {energy_ckpt}")
        print(f"Force checkpoint: {force_ckpt}")
    else:
        print(f"Checkpoint: {ckpt_path}")
    print(f"Device: {device}")

    calc = HarmonyCalculator(
        checkpoint=ckpt_path if energy_ckpt is None else None,
        energy_ckpt=energy_ckpt,
        force_ckpt=force_ckpt,
        task=task,
        model_name=model_name,
    )

    results = []
    for i, (sname, atoms) in enumerate(structures):
        name = f"{model_name}_s{i}_{sname}"
        print(f"\n  [{i + 1}/{len(structures)}] {name}")
        print(f"    N={len(atoms)}, dim={3 * len(atoms)}, eps={eps}")

        try:
            res = compute_force_jacobian_asymmetry(
                calc=calc,
                atoms=atoms,
                eps=eps,
                device=device,
            )
            res["variant"] = model_name
            res["structure_index"] = i
            res["structure_tag"] = name
            print(f"    λ = {res['lambda']:.6f}")
            print(f"    ||J||_F = {res['norm_J']:.6f}")
            print(f"    ||J_anti||_F = {res['norm_J_anti']:.6f}")
            print(f"    ||J_sym||_F = {res['norm_J_sym']:.6f}")
            print(f"    elapsed = {res['elapsed_s']:.1f}s")
            results.append(res)
        except Exception as e:
            print(f"    ERROR: {e}")
            results.append({
                "variant": model_name,
                "structure_index": i,
                "structure_tag": name,
                "error": str(e),
                "status": "failed",
            })

    # Save per-model results
    model_path = out_path / f"jacobian_asymmetry_{model_name}.json"
    payload = {
        "model": model_name,
        "task": task,
        "checkpoint": ckpt_path,
        "eps": eps,
        "results": results,
        "__summary__": _summarize(results),
    }
    with open(model_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n  Saved: {model_path}")

    return results


def _summarize(results: list) -> dict:
    """Compute aggregate statistics."""
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {"n_valid": 0}

    lambdas = [r["lambda"] for r in valid]
    norms = [r["norm_J"] for r in valid]
    norms_anti = [r["norm_J_anti"] for r in valid]

    return {
        "n_valid": len(valid),
        "lambda_mean": float(np.mean(lambdas)),
        "lambda_median": float(np.median(lambdas)),
        "lambda_max": float(np.max(lambdas)),
        "lambda_min": float(np.min(lambdas)),
        "lambda_std": float(np.std(lambdas)),
        "norm_J_mean": float(np.mean(norms)),
        "norm_J_anti_mean": float(np.mean(norms_anti)),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Force Conservativity via Jacobian Asymmetry (λ metric)"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Explicit checkpoint path",
    )
    parser.add_argument(
        "--energy-ckpt", type=str, default=None,
        help="Path to direct energy checkpoint (alternative to --checkpoint, use with --force-ckpt)",
    )
    parser.add_argument(
        "--force-ckpt", type=str, default=None,
        help="Path to direct forces checkpoint (alternative to --checkpoint, use with --energy-ckpt)",
    )
    parser.add_argument(
        "--model", type=str, default="equiformer_v3_l6_c128_d6_grad",
        help="Model registry name (default: equiformer_v3_l6_c128_d6_grad)",
    )
    parser.add_argument(
        "--ds", type=str, default="qme14s-sp",
        help="Dataset short code (default: qme14s-sp)",
    )
    parser.add_argument(
        "--task", type=str, default="energy-forces",
        help="Task string (default: energy-forces)",
    )
    parser.add_argument("--source", type=str, default="val")
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--target-n", type=int, default=16)
    parser.add_argument("--filter-min-dist", type=float, default=1.3)
    parser.add_argument("--max-atoms", type=int, default=20,
                        help="Max atoms (Jacobian is O(N²) evaluations, keep small)")
    parser.add_argument("--eps", type=float, default=1e-4,
                        help="Finite-difference step size in Å (default: 1e-4)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--structure-index", type=int, default=None,
                        help="Run only one structure by index")
    parser.add_argument("--output-dir", type=str,
                        default="physical_validation/results")
    args = parser.parse_args()

    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Resolve checkpoint
    if args.energy_ckpt is None:
        ckpt_path, model_name, ds, task = resolve_checkpoint(
            checkpoint=args.checkpoint,
            model_name=args.model,
            ds=args.ds,
            task=args.task,
        )
        args.checkpoint = ckpt_path
        args.ds = ds
        args.task = task
    else:
        ckpt_path = None
        model_name = args.model
        task = args.task

    # Sample structures
    if args.structure_index is not None:
        # Single structure mode: sample target_n, pick one
        structures, _ = resolve_structures(
            source=args.source,
            n_samples=args.target_n,
            min_atoms=2,
            max_atoms=args.max_atoms,
            min_bond_dist=args.filter_min_dist,
            target_n=args.target_n,
            seed=args.seed,
            ds=args.ds,
        )
        structures = [structures[args.structure_index]]
        print(f"Loaded {len(structures)} structure (index {args.structure_index})")
    else:
        structures, _ = resolve_structures(
            source=args.source,
            n_samples=args.n_samples,
            min_atoms=2,
            max_atoms=args.max_atoms,
            min_bond_dist=args.filter_min_dist,
            target_n=args.target_n,
            seed=args.seed,
            ds=args.ds,
        )
        print(f"Loaded {len(structures)} structures from {args.source}")

    print(f"Model: {model_name}")
    if args.energy_ckpt is not None:
        print(f"Energy checkpoint: {args.energy_ckpt}")
        print(f"Force checkpoint: {args.force_ckpt}")
    else:
        print(f"Checkpoint: {ckpt_path}")
    print(f"eps = {args.eps} Å")
    print(f"Max atoms = {args.max_atoms} (Jacobian cost: O(3N × 2) force evals per structure)")

    # Run
    results = run_variant(
        ckpt_path, model_name, task, structures, args.eps, str(DEVICE), out_path,
        energy_ckpt=args.energy_ckpt,
        force_ckpt=args.force_ckpt,
    )

    # Print summary
    print(f"\n{'=' * 60}")
    print("SUMMARY: Jacobian Asymmetry (λ = ||J_anti||_F / ||J||_F)")
    print(f"{'=' * 60}")
    print(f"{'Structure':40s} {'λ':>10s}")
    print("-" * 52)
    for r in results:
        tag = r.get("structure_tag", "?")
        if "error" in r:
            lam_str = "—"
        else:
            lam_str = f"{r['lambda']:.6f}"
        print(f"{tag:40s} {lam_str:>10s}")

    # Aggregate
    s = _summarize(results)
    if s.get("n_valid", 0) > 0:
        print(f"\n{model_name}: λ mean={s['lambda_mean']:.6f}  "
              f"median={s['lambda_median']:.6f}  "
              f"max={s['lambda_max']:.6f}  "
              f"std={s['lambda_std']:.6f}")

    # Save combined
    combined_path = out_path / "jacobian_asymmetry_combined.json"
    with open(combined_path, "w") as f:
        json.dump({
            "meta": {
                "model": model_name,
                "task": task,
                "checkpoint": ckpt_path,
                "energy_ckpt": args.energy_ckpt,
                "force_ckpt": args.force_ckpt,
                "source": args.source,
                "seed": args.seed,
                "eps": args.eps,
                "max_atoms": args.max_atoms,
                "filter_min_dist": args.filter_min_dist,
            },
            "results": {model_name: results},
            "summary": {model_name: _summarize(results)},
        }, f, indent=2)
    print(f"\nCombined results saved: {combined_path}")


if __name__ == "__main__":
    main()
