"""
Geometry Relaxation Stability Test

Uses the trained model to perform ASE-based structure relaxation (L-BFGS)
on sampled structures (with Gaussian perturbation) and reports:
- Convergence rate (fraction of successfully relaxed structures)
- Final force convergence
- Energy convergence curves

Usage:
    python -m physical_validation.run_relaxation \\
        --model equiformer_v3_l6_c128_d6_grad --ds qme14s-sp --task energy-forces \\
        --n-samples 16 --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore", category=FutureWarning)
logging.disable(logging.WARNING)

from ase.io import Trajectory
from ase.optimize import LBFGS

from physical_validation.utils import (
    DEVICE,
    resolve_checkpoint,
    resolve_structures,
)
from physical_validation.harmony_calculator import HarmonyCalculator


def perturb_structure(atoms, sigma=0.15, seed=0):
    """Apply Gaussian noise to atomic positions (Å)."""
    rng = np.random.default_rng(seed)
    atoms = atoms.copy()
    pos = atoms.get_positions()
    pos += rng.normal(0.0, sigma, size=pos.shape)
    atoms.set_positions(pos)
    return atoms


def relax_structure(
    calculator,
    atoms,
    fmax: float = 0.05,
    max_steps: int = 500,
    trajectory_file: str | None = None,
) -> dict:
    """Relax a structure using ASE L-BFGS."""
    atoms = atoms.copy()
    atoms.set_calculator(calculator)

    if trajectory_file:
        traj = Trajectory(trajectory_file, mode="w", atoms=atoms)
    else:
        traj = None

    energy_history = [atoms.get_potential_energy()]
    force_max_history = [np.sqrt((atoms.get_forces() ** 2).sum(axis=1)).max()]

    def track_step():
        energy_history.append(atoms.get_potential_energy())
        force_max_history.append(np.sqrt((atoms.get_forces() ** 2).sum(axis=1)).max())

    relax = LBFGS(atoms, trajectory=traj, logfile=None)
    relax.attach(track_step, interval=1)

    try:
        converged = relax.run(fmax=fmax, steps=max_steps)
        n_steps = relax.get_number_of_steps()
    except Exception as e:
        return {
            "converged": False,
            "error": str(e),
            "n_steps": 0,
            "n_atoms": len(atoms),
            "final_energy": energy_history[-1] if energy_history else None,
            "initial_energy": energy_history[0] if energy_history else None,
            "final_force_max": None,
            "energy_history": energy_history,
            "force_max_history": force_max_history,
        }

    initial_energy = energy_history[0]
    final_energy = atoms.get_potential_energy()
    final_force_max = np.sqrt((atoms.get_forces() ** 2).sum(axis=1)).max()

    if traj:
        traj.close()

    return {
        "converged": converged is None or converged,
        "error": None,
        "n_steps": n_steps,
        "n_atoms": len(atoms),
        "initial_energy": initial_energy,
        "final_energy": final_energy,
        "energy_change": final_energy - initial_energy,
        "final_force_max": final_force_max,
        "final_positions": atoms.get_positions(),
        "energy_history": energy_history,
        "force_max_history": force_max_history,
    }


def main():
    parser = argparse.ArgumentParser(description="Geometry Relaxation Stability Test (MPtrj val)")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--energy-ckpt", type=str, default=None,
        help="Path to direct energy checkpoint (alternative to --checkpoint, use with --force-ckpt)",
    )
    parser.add_argument(
        "--force-ckpt", type=str, default=None,
        help="Path to direct forces checkpoint (alternative to --checkpoint, use with --energy-ckpt)",
    )
    parser.add_argument("--model", type=str, default="equiformer_v3_l6_c128_d6_grad")
    parser.add_argument("--ds", type=str, default="qme14s-sp")
    parser.add_argument("--task", type=str, default="energy-forces")
    parser.add_argument("--fmax", type=float, default=0.05, help="Force convergence (eV/Å)")
    parser.add_argument("--max-steps", type=int, default=500, help="Max relaxation steps")
    parser.add_argument(
        "--source",
        type=str,
        default="val",
        choices=["val", "synthetic"],
        help="Structure source: MPtrj val (default) or synthetic debug cells",
    )
    parser.add_argument("--n-samples", type=int, default=16, help="Number of val structures to sample")
    parser.add_argument("--target-n", type=int, default=16, help="Structures to keep after filtering")
    parser.add_argument("--seed", type=int, default=42, help="Sampling RNG seed")
    parser.add_argument("--min-atoms", type=int, default=2)
    parser.add_argument("--max-atoms", type=int, default=32)
    parser.add_argument(
        "--filter-min-dist",
        type=float,
        default=1.3,
        help="Reject structures with min pairwise distance below this (Å)",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.15,
        help="Gaussian perturbation σ (Å) applied to initial positions",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="physics_validation/results/relax_mptrj",
        help="Directory to save JSON results and trajectories",
    )
    parser.add_argument(
        "--structure-index",
        type=int,
        default=None,
        help="Only run a single sampled structure (by index). "
        "Requires same --seed/--n-samples/--filter-min-dist as the full batch.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Experiment 4: Geometry Relaxation Stability (MPtrj val)")
    print("=" * 60)

    if args.energy_ckpt is None:
        ckpt_path, model_name, ds, task_str = resolve_checkpoint(
            checkpoint=args.checkpoint, model_name=args.model, ds=args.ds, task=args.task,
        )
        args.checkpoint = ckpt_path
        args.ds = ds
        args.task = task_str
    else:
        model_name = args.model
        task_str = args.task
    print(f"\nLoading model from: {args.checkpoint if args.energy_ckpt is None else 'dual checkpoints'}")
    print(f"Model: {model_name}  task={task_str}")
    calc = HarmonyCalculator(
        checkpoint=args.checkpoint if args.energy_ckpt is None else None,
        energy_ckpt=args.energy_ckpt,
        force_ckpt=args.force_ckpt,
        task=args.task,
        model_name=model_name,
    )
    print(f"Convergence criterion: fmax = {args.fmax} eV/Å")
    print(f"Max steps: {args.max_steps}")
    print(f"Perturbation σ: {args.sigma} Å")
    print()

    # Sample structures
    structures, meta = resolve_structures(
        source=args.source,
        n_samples=args.n_samples,
        seed=args.seed,
        min_atoms=args.min_atoms,
        max_atoms=args.max_atoms,
        min_bond_dist=args.filter_min_dist,
        target_n=args.target_n,
    )
    if args.structure_index is not None:
        if args.structure_index >= len(structures):
            print(f"structure-index {args.structure_index} out of range (have {len(structures)})")
            return
        structures = [structures[args.structure_index]]

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Structures to relax ({len(structures)}):")
    for i, (name, atoms) in enumerate(structures):
        print(f"  S{i}: {name}  ({len(atoms)} atoms)")

    all_results = []
    for idx, (name, atoms) in enumerate(structures):
        label = f"S{idx}_{name}"
        print(f"\n{'=' * 50}")
        print(f"Relaxing: {label}")
        print(f"{'=' * 50}")

        # Reproducible per-structure perturbation seed
        perturb_seed = args.seed * 1000 + idx
        perturbed = perturb_structure(atoms, sigma=args.sigma, seed=perturb_seed)

        traj_file = os.path.join(args.output_dir, f"relax_{model_name}_{label}.traj")
        result = relax_structure(
            calc,
            perturbed,
            fmax=args.fmax,
            max_steps=args.max_steps,
            trajectory_file=traj_file,
        )
        result["structure_index"] = idx
        result["structure_name"] = name
        result["perturb_seed"] = perturb_seed
        result["sigma"] = args.sigma
        all_results.append(result)

        if result["error"]:
            print(f"  ✗ Error: {result['error']}")
        else:
            print(f"  Converged:     {result['converged']}")
            print(f"  Steps:         {result['n_steps']}")
            print(f"  E_initial:     {result['initial_energy']:.6f} eV")
            print(f"  E_final:       {result['final_energy']:.6f} eV")
            print(f"  ΔE:            {result['energy_change']:.6f} eV")
            print(f"  |F|_max final: {result['final_force_max']:.6f} eV/Å")

    # Save JSON results
    out_json = os.path.join(args.output_dir, f"relax_{model_name}_n{len(all_results)}.json")
    # Strip non-serializable fields
    serializable = []
    for r in all_results:
        sr = {}
        for k in (
            "converged", "error", "n_steps", "n_atoms",
            "initial_energy", "final_energy", "energy_change",
            "final_force_max", "structure_index", "structure_name",
            "perturb_seed", "sigma",
        ):
            v = r.get(k)
            if isinstance(v, (np.bool_, np.integer, np.floating)):
                v = v.item()
            sr[k] = v
        serializable.append(sr)
    with open(out_json, "w") as f:
        json.dump({
            "model_name": model_name,
            "task": task_str,
            "checkpoint": args.checkpoint if args.energy_ckpt is None else None,
            "energy_ckpt": args.energy_ckpt,
            "force_ckpt": args.force_ckpt,
            "fmax": args.fmax,
            "max_steps": args.max_steps,
            "sigma": args.sigma,
            "source": args.source,
            "n_samples": args.n_samples,
            "target_n": args.target_n,
            "seed": args.seed,
            "filter_min_dist": args.filter_min_dist,
            "sampling_meta": meta,
            "results": serializable,
        }, f, indent=2)
    print(f"\nJSON saved to: {out_json}")

    # Summary
    print()
    print("=" * 80)
    print(f"{'Label':24s} {'Atoms':6s} {'Conv':6s} {'Steps':6s} {'E_init(eV)':12s} {'E_final(eV)':12s} {'Fmax':10s}")
    print("-" * 80)
    n_converged = 0
    for r in all_results:
        label = f"S{r['structure_index']}_{r['structure_name']}"
        conv = "✓" if r["converged"] else "✗"
        if r["error"]:
            print(f"{label:24s} {r['n_atoms']:6d} {'ERR':6s}")
        else:
            print(
                f"{label:24s} {r['n_atoms']:6d} {conv:6s} {r['n_steps']:6d} "
                f"{r['initial_energy']:12.4f} {r['final_energy']:12.4f} "
                f"{r['final_force_max']:10.6f}"
            )
            if r["converged"]:
                n_converged += 1

    print()
    print(f"Convergence rate: {n_converged}/{len(all_results)}")
    if n_converged == len(all_results):
        print("  ✓ All structures converged successfully")
    elif n_converged > len(all_results) / 2:
        print("  ~ Most structures converged")
    else:
        print("  ⚠ Many structures failed to converge")


if __name__ == "__main__":
    main()
