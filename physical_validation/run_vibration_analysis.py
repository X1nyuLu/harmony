"""
Vibrational Frequency Analysis

Uses ASE's finite-difference Vibrations module to compute the Hessian
of the learned potential energy surface at (or near) equilibrium,
then extracts vibrational frequencies.

Key checks:
  - 6 near-zero modes (translation + rotation) for a nonlinear molecule
  - No significant imaginary frequencies (< -10 cm^-1) after relaxation
  - Highest frequency in a physically reasonable range

Usage:
    python -m physical_validation.run_vibration_analysis \\
        --model equiformer_v3_l6_c128_d6_grad --ds qme14s-sp --task energy-forces \\
        --n-structures 4 --seed 42

Dependencies: torch, ase, numpy, scipy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase.optimize import BFGS
from ase.vibrations import Vibrations

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from physical_validation.utils import (
    DEVICE,
    resolve_checkpoint,
    resolve_structures,
)
from physical_validation.harmony_calculator import HarmonyCalculator
from physical_validation.hessian_utils import (
    internal_eigensystem,
    mass_weight_hessian,
    rigid_body_basis,
    signed_frequencies,
)


def _rigid_mode_count(atoms) -> int:
    positions = torch.as_tensor(atoms.positions, dtype=torch.float64)
    masses = torch.as_tensor(atoms.get_masses(), dtype=torch.float64)
    _, _, rank = rigid_body_basis(positions, masses)
    return rank


def run_vibration_analysis(
    calc,
    atoms,
    output_csv: str,
    vib_dir: str,
    relax: bool = True,
    fmax_relax: float = 0.01,
    max_steps: int = 500,
    delta: float = 0.01,
    nfree: int = 2,
    allow_unconverged: bool = False,
) -> dict:
    """
    Run vibrational frequency analysis via finite-difference Hessian.

    Args:
        calc: ASE calculator (OCPCalculator wrapping our model)
        atoms: ASE Atoms with (near-)equilibrium positions
        output_csv: Path to save the full frequency table CSV
        vib_dir: Directory for ASE Vibrations pickle cache files
        relax: If True, BFGS-relax the structure to fmax before analysis
        fmax_relax: Force convergence threshold for pre-relaxation (eV/A)
        max_steps: Max optimization steps before giving up
        delta: Finite-displacement step size (Angstrom)
        nfree: 2=two-point or 4=four-point central difference

    Returns:
        dict with summary metrics
    """
    atoms.calc = calc
    num_atoms = len(atoms)

    # ---- Optional pre-relaxation ----
    if relax:
        print(f"  Pre-relaxing to fmax={fmax_relax} eV/Å ...")
        e_before = atoms.get_potential_energy()
        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=fmax_relax, steps=max_steps)
        converged = bool(opt.converged())
        e_after = atoms.get_potential_energy()
        print(f"    Steps={opt.get_number_of_steps()}  "
              f"E {e_before:.6f} → {e_after:.6f} eV  "
              f"ΔE={e_after - e_before:.6f} eV  "
              f"Converged: {converged}")
        if not converged and not allow_unconverged:
            raise RuntimeError(
                "Geometry relaxation did not converge; pass --allow-unconverged "
                "only for an explicitly labelled diagnostic."
            )
    else:
        print("  Skipping pre-relaxation (using structure as-is).")
        converged = None

    n_rigid = _rigid_mode_count(atoms)
    expected_vib = 3 * num_atoms - n_rigid

    # ---- Finite-difference Hessian via ASE Vibrations ----
    os.makedirs(vib_dir, exist_ok=True)
    vib_prefix = os.path.join(vib_dir, "vib")
    n_evals = 3 * num_atoms * nfree
    print(f"  Running Vibrations (delta={delta} Å, nfree={nfree}, "
          f"{n_evals} energy evals) ...")
    start_time = time.time()

    vib = Vibrations(atoms, name=vib_prefix, delta=delta, nfree=nfree)
    vib.run()
    elapsed = time.time() - start_time
    print(f"  Completed in {elapsed:.1f}s")

    # ASE provides the finite-difference Cartesian Hessian. Project the
    # mass-weighted translation/rotation subspace explicitly: deleting the
    # smallest sorted eigenvalues would hide genuine negative internal modes.
    vib.read(method="standard", direction="central")
    hessian = torch.as_tensor(vib.H, dtype=torch.float64)
    positions = torch.as_tensor(atoms.positions, dtype=torch.float64)
    masses = torch.as_tensor(atoms.get_masses(), dtype=torch.float64)
    _, internal_freqs, projected_rigid, rigid_residual = internal_eigensystem(
        hessian, positions, masses
    )
    rigid, _, _ = rigid_body_basis(positions, masses)
    weighted = mass_weight_hessian(0.5 * (hessian + hessian.T), masses)
    rigid_eigenvalues = torch.linalg.eigvalsh(rigid.T @ weighted @ rigid)
    rigid_freqs = signed_frequencies(rigid_eigenvalues).cpu().numpy()
    freqs = internal_freqs.cpu().numpy()
    if projected_rigid != n_rigid:
        raise RuntimeError(
            f"Rigid-mode rank changed during analysis: {n_rigid} -> {projected_rigid}"
        )

    imag_threshold = -10.0  # cm^-1; below this = imaginary

    num_imag = int(np.sum(freqs < imag_threshold))
    real_freqs = freqs[freqs >= imag_threshold]
    num_real = len(real_freqs)
    highest_freq = float(np.max(real_freqs)) if num_real > 0 else float("nan")
    lowest_real_abs = (
        float(np.min(np.abs(real_freqs))) if num_real > 0 else float("nan")
    )
    max_zero = float(np.max(np.abs(rigid_freqs)))

    # ---- Print summary ----
    print(f"  {'─' * 50}")
    print(f"  Atoms: {num_atoms}  |  Rigid modes: {n_rigid}  |  Expected vib modes: {expected_vib}")
    print(f"  Zero-modes (translation + rotation):")
    for i, f in enumerate(sorted(rigid_freqs)):
        print(f"    {i + 1}: {f:+10.2f} cm⁻¹")
    print(f"    Max |zero-mode|:  {max_zero:.2f} cm⁻¹")
    print(f"  Imaginary freqs (< {imag_threshold} cm⁻¹): {num_imag}")
    if num_imag > 0:
        for f in sorted(freqs[freqs < imag_threshold]):
            print(f"    {f:.2f} cm⁻¹")
    print(f"  Real vibrational modes: {num_real} (expected {expected_vib})")
    print(f"    Lowest  |vib|: {lowest_real_abs:.2f} cm⁻¹")
    print(f"    Highest vib:   {highest_freq:.2f} cm⁻¹")

    # ---- Save full frequency table ----
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "frequency_cm_inv", "abs_cm_inv", "type"])
        for rank, freq in enumerate(np.sort(freqs)):
            if freq < imag_threshold:
                mtype = "imaginary"
            else:
                mtype = "real"
            writer.writerow([rank, f"{freq:.4f}", f"{abs(freq):.4f}", mtype])
    print(f"  Frequency table saved to: {output_csv}")

    results = {
        "status": "ok",
        "num_atoms": num_atoms,
        "expected_vib_modes": expected_vib,
        "num_zero_modes": n_rigid,
        "n_rigid_modes": n_rigid,
        "max_zero_mode_cm": round(max_zero, 2),
        "rigid_subspace_residual_rel": rigid_residual,
        "num_imaginary": num_imag,
        "num_real": num_real,
        "highest_freq_cm": round(highest_freq, 2),
        "lowest_real_abs_cm": round(lowest_real_abs, 2),
        "relaxed": relax,
        "relax_converged": converged,
        "fmax_relax": fmax_relax if relax else None,
        "delta": delta,
        "nfree": nfree,
        "elapsed_s": round(elapsed, 1),
    }

    return results


def _json_safe(obj):
    """Convert numpy / non-JSON types for serialization."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if not np.isfinite(x) else x
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vibrational Frequency Analysis"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Checkpoint path (overrides auto-resolve)",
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
        help="Model name (default: equiformer_v3_l6_c128_d6_grad)",
    )
    parser.add_argument(
        "--ds", type=str, default="qme14s-sp",
        help="Dataset short code (default: qme14s-sp)",
    )
    parser.add_argument(
        "--task", type=str, default="energy-forces",
        help="Task name (default: energy-forces)",
    )
    parser.add_argument(
        "--source", type=str, default="val",
        choices=["val", "synthetic"],
        help="Structure source: val (MPtrj, default) or synthetic (debug)",
    )
    parser.add_argument(
        "--n-structures", type=int, default=4,
        help="Number of structures to sample (before filter, default: 4)",
    )
    parser.add_argument(
        "--target-n", type=int, default=None,
        help="Structures to keep after filtering (default: = --n-structures)",
    )
    parser.add_argument(
        "--structure-index", type=int, default=None,
        help="Run only this structure index (0-based). Enables parallel jobs.",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--max-atoms", type=int, default=10,
        help="Max atoms per structure (vibration is O(N²) in atoms, default: 10)",
    )
    parser.add_argument("--min-atoms", type=int, default=2)
    parser.add_argument(
        "--filter-min-dist", type=float, default=1.3,
        help="Reject structures with PBC min pairwise dist below this (Å)",
    )
    parser.add_argument(
        "--relax", dest="relax", action="store_true", default=True,
        help="Pre-relax structure before analysis (default: True)",
    )
    parser.add_argument(
        "--no-relax", dest="relax", action="store_false",
        help="Skip pre-relaxation",
    )
    parser.add_argument(
        "--fmax-relax", type=float, default=0.01,
        help="Relaxation force threshold in eV/Å (default: 0.01)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=500,
        help="Max relaxation steps (default: 500)",
    )
    parser.add_argument(
        "--delta", type=float, default=0.01,
        help="Finite-displacement step in Å (default: 0.01)",
    )
    parser.add_argument(
        "--nfree", type=int, default=2, choices=[2, 4],
        help="2=two-point, 4=four-point central difference (default: 2)",
    )
    parser.add_argument(
        "--allow-unconverged", action="store_true",
        help="Continue vibration analysis after a failed relaxation (diagnostic only)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="physics_validation/results",
        help="Output directory for results",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Vibrational Frequency Analysis")
    print("=" * 60)

    # ---- Resolve structures ----
    structures, sampling_meta = resolve_structures(
        source=args.source,
        n_samples=args.n_structures,
        seed=args.seed,
        min_atoms=args.min_atoms,
        max_atoms=args.max_atoms,
        min_bond_dist=args.filter_min_dist,
        target_n=args.target_n if args.target_n is not None else args.n_structures,
        ds=args.ds,
    )
    print(f"\nLoaded {len(structures)} structures from {args.source}")
    if sampling_meta:
        n_rej = sampling_meta.get("n_rejected", 0)
        if n_rej > 0:
            print(f"  Filtered out {n_rej} structures (min_dist < {args.filter_min_dist} Å)")

    # Select single structure if requested
    if args.structure_index is not None:
        idx = args.structure_index
        if idx >= len(structures):
            print(f"ERROR: structure-index {idx} >= {len(structures)} available")
            sys.exit(1)
        structures = [structures[idx]]
        print(f"  Running only structure index {idx}")

    # ---- Resolve checkpoint and model ----
    if args.energy_ckpt is None:
        ckpt_path, model_name, ds, task_str = resolve_checkpoint(
            checkpoint=args.checkpoint, model_name=args.model, ds=args.ds, task=args.task,
        )
        args.ds = ds
        args.task = task_str
    else:
        ckpt_path = None
        model_name = args.model
        task_str = args.task

    # ---- Set up calculator ----
    print(f"\n{'=' * 60}")
    print(f"Model: {model_name}  task={task_str}")
    if args.energy_ckpt is not None:
        print(f"Energy checkpoint: {args.energy_ckpt}")
        print(f"Force checkpoint: {args.force_ckpt}")
    else:
        print(f"Checkpoint: {ckpt_path}")
    print(f"Device: {DEVICE}")

    calc = HarmonyCalculator(
        checkpoint=ckpt_path if args.energy_ckpt is None else None,
        energy_ckpt=args.energy_ckpt,
        force_ckpt=args.force_ckpt,
        task=task_str,
        model_name=model_name,
    )

    # ---- Run analysis ----
    all_results = {}

    for struct_idx, (name, atoms) in enumerate(structures):
        print(f"\n  [{struct_idx + 1}/{len(structures)}] {name} ({len(atoms)} atoms)")

        vib_dir = os.path.join(args.output_dir, f"vib_cache_{model_name}_{name}")
        csv_path = os.path.join(
            args.output_dir, f"vib_{model_name}_{name}.csv"
        )

        try:
            result = run_vibration_analysis(
                calc=calc,
                atoms=atoms.copy(),  # copy to avoid modifying original
                output_csv=csv_path,
                vib_dir=vib_dir,
                relax=args.relax,
                fmax_relax=args.fmax_relax,
                max_steps=args.max_steps,
                delta=args.delta,
                nfree=args.nfree,
                allow_unconverged=args.allow_unconverged,
            )
        except Exception as e:
            print(f"  FAILED: {e}")
            result = {"status": "failed", "error": str(e)}

        key = f"{model_name}_{name}"
        all_results[key] = result

    # ---- Save combined JSON ----
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    suffix = ""
    if args.structure_index is not None:
        suffix = f"_s{args.structure_index}"

    json_path = out_path / f"vibration_results{suffix}.json"
    payload = {
        "meta": _json_safe({
            "model_name": model_name,
            "task": task_str,
            "checkpoint": ckpt_path,
            "energy_ckpt": args.energy_ckpt,
            "force_ckpt": args.force_ckpt,
            "source": args.source,
            "seed": args.seed,
            "max_atoms": args.max_atoms,
            "filter_min_dist": args.filter_min_dist,
            "relax": args.relax,
            "fmax_relax": args.fmax_relax,
            "delta": args.delta,
            "nfree": args.nfree,
            "allow_unconverged": args.allow_unconverged,
        }),
        "structures": _json_safe(all_results),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to: {json_path}")

    # ---- Print summary table ----
    print(f"\n{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
    header = f"{'Structure':<25} {'N':<5} {'N_imag':<8} {'N_real':<8} {'Max|zero|':<12} {'Max_freq':<10} {'Status':<8}"
    print(header)
    print("-" * len(header))
    for key, r in all_results.items():
        if r.get("status") == "ok":
            print(
                f"{key.split('_', 1)[1]:<25} "
                f"{r['num_atoms']:<5} "
                f"{r['num_imaginary']:<8} "
                f"{r['num_real']:<8} "
                f"{r['max_zero_mode_cm']:<12.2f} "
                f"{r['highest_freq_cm']:<10.2f} "
                f"{'ok':<8}"
            )
        else:
            print(f"{key:<25} {'FAILED':<25} {r.get('error', '?')}")


if __name__ == "__main__":
    main()
