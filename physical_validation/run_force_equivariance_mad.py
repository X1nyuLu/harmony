"""
Force-Level Equivariance Test (MAD + %Error)

For each structure, apply K random SO(3) rotations, predict forces on
original and rotated structures, rotate forces back, and compute:
  - MAD = mean(|F_original - F_rotated_back|)
  - %Error = MAD / mean(|F_original|) × 100

Usage:
    python -m physical_validation.run_force_equivariance_mad \\
        --model equiformer_v3_l6_c128_d6_grad --ds qme14s-sp --task energy-forces \\
        --n-samples 16 --n-rotations 3 --seed 42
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
from torch_geometric.data import Batch, Data

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

warnings.filterwarnings("ignore", category=FutureWarning)
logging.disable(logging.WARNING)

from physical_validation.utils import (  # noqa: E402
    DEVICE,
    load_model,
    resolve_checkpoint,
    resolve_structures,
)


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def random_rotation_matrix(rng: np.random.RandomState) -> torch.Tensor:
    """Generate a random SO(3) rotation matrix."""
    # Uniform rotation via QR decomposition of a random matrix
    A = rng.randn(3, 3)
    Q, R = np.linalg.qr(A)
    # Ensure proper rotation (det = +1)
    D = np.diag(np.sign(np.diag(R)))
    Q = Q @ D
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return torch.tensor(Q, dtype=torch.float32)


def atoms_to_data(atoms) -> Data:
    """Convert an ASE Atoms object to a PyG Data object."""
    numbers = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)
    positions = torch.tensor(atoms.get_positions(), dtype=torch.float32)
    n = len(atoms)
    return Data(
        x=numbers,
        pos=positions,
        natoms=torch.tensor([n]),
        batch=torch.zeros(n, dtype=torch.long),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Core computation
# ══════════════════════════════════════════════════════════════════════════════

def compute_force_equivariance_mad(
    model: torch.nn.Module,
    data_list: list,
    data_names: list[str],
    n_rotations: int = 3,
    seed: int = 42,
) -> list[dict]:
    """
    Compute force equivariance MAD and %Error per structure.

    For each structure:
      1. Predict F_original on the original structure
      2. Apply a random SO(3) rotation R → structure_rot
      3. Predict F_rotated on structure_rot
      4. Rotate back: F_back = F_rotated @ R  (inverse rotation)
      5. MAD = mean(|F_original - F_back|) over all atoms & components
      6. %Error = MAD / mean(|F_original|) × 100

    Returns:
        List of per-structure result dicts.
    """
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    results = []

    for data, name in zip(data_list, data_names):
        energy_errors = []
        force_mads = []          # MAD per rotation
        force_magnitudes = []    # mean |F| per rotation
        force_cosines = []

        for _ in range(n_rotations):
            # Generate random rotation matrix
            R = random_rotation_matrix(rng)

            # Create rotated copy
            data_rot = data.clone()
            data_rot.pos = data.pos @ R.T

            # Batch original + rotated, forward
            batch = Batch.from_data_list([data, data_rot])
            batch = batch.to(DEVICE)

            with torch.enable_grad():
                out = model(batch)

            energies = out["energy"].cpu()
            forces = out["forces"].cpu()

            # Energy invariance
            e0, e1 = energies[0].item(), energies[1].item()
            energy_errors.append(abs(e0 - e1))

            # Force covariance
            n_atoms = forces.shape[0] // 2
            f0 = forces[:n_atoms]            # (N, 3) original
            f1_rot = forces[n_atoms:]        # (N, 3) rotated frame
            # Rotate back: F_back = F_rot @ R  (R is the rotation matrix)
            f1_back = torch.matmul(f1_rot, R.to(torch.float32))

            # MAD: mean absolute difference over all atoms & components
            mad = (f0 - f1_back).abs().mean().item()
            force_mads.append(mad)

            # Mean force magnitude (reference for relative error)
            f_mag = f0.abs().mean().item()
            force_magnitudes.append(f_mag)

            # Cosine similarity (global, flattened)
            f0_norm = f0.norm(dim=1)
            f1_back_norm = f1_back.norm(dim=1)
            valid = (f0_norm > 1e-6) & (f1_back_norm > 1e-6)
            if valid.any():
                cos_sim = torch.nn.functional.cosine_similarity(
                    f0[valid].flatten(), f1_back[valid].flatten(), dim=0
                ).item()
            else:
                cos_sim = 1.0
            force_cosines.append(cos_sim)

        avg_mad = float(np.mean(force_mads))
        avg_mag = float(np.mean(force_magnitudes))
        # Skip structures with near-zero forces (equilibrium → %Error blows up)
        # Threshold: 0.01 eV/Å = 10 meV/Å
        if avg_mag < 0.01:
            results.append({
                "name": name,
                "n_atoms": data.pos.shape[0],
                "n_rotations": n_rotations,
                "energy_mae": float(np.mean(energy_errors)),
                "force_mad": avg_mad,
                "force_mad_mev": avg_mad * 1000.0,        # meV/Å
                "force_magnitude": avg_mag,
                "force_magnitude_mev": avg_mag * 1000.0,    # meV/Å
                "pct_error": None,                          # excluded
                "force_cosine": float(np.mean(force_cosines)),
                "excluded": True,
            })
            continue

        pct_error = (avg_mad / avg_mag * 100.0) if avg_mag > 1e-10 else 0.0

        results.append({
            "name": name,
            "n_atoms": data.pos.shape[0],
            "n_rotations": n_rotations,
            "energy_mae": float(np.mean(energy_errors)),
            "force_mad": avg_mad,
            "force_mad_mev": avg_mad * 1000.0,            # meV/Å
            "force_magnitude": avg_mag,
            "force_magnitude_mev": avg_mag * 1000.0,        # meV/Å
            "pct_error": pct_error,                        # %
            "force_cosine": float(np.mean(force_cosines)),
            "excluded": False,
        })

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Force Equivariance MAD Test (HARMONY)"
    )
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
    parser.add_argument("--source", type=str, default="val")
    parser.add_argument("--n-samples", type=int, default=1200)
    parser.add_argument("--target-n", type=int, default=1200)
    parser.add_argument(
        "--target-valid", type=int, default=1000,
        help="Number of valid (non-excluded) structures to keep (default: 1000)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-atoms", type=int, default=2)
    parser.add_argument("--max-atoms", type=int, default=32)
    parser.add_argument("--filter-min-dist", type=float, default=1.3)
    parser.add_argument(
        "--n-rotations", type=int, default=1,
        help="Random SO(3) rotations per structure (default: 1)",
    )
    parser.add_argument(
        "--structure-index", type=int, default=None,
        help="Run only this structure index (0-based, enables parallel jobs)",
    )
    parser.add_argument(
        "--output-dir", type=str,
        default="physical_validation/results",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Force Equivariance MAD Test")
    print("=" * 60)

    # ---- Resolve structures ----
    structures, sampling_meta = resolve_structures(
        source=args.source,
        n_samples=args.n_samples,
        seed=args.seed,
        min_atoms=args.min_atoms,
        max_atoms=args.max_atoms,
        min_bond_dist=args.filter_min_dist,
        target_n=args.target_n,
        ds=args.ds,
    )
    if args.structure_index is not None:
        if args.structure_index >= len(structures):
            print(f"ERROR: structure-index {args.structure_index} >= {len(structures)}")
            sys.exit(1)
        structures = [structures[args.structure_index]]
        print(f"  Running only structure index {args.structure_index}")

    print(f"\nLoaded {len(structures)} structures from {args.source}")
    if sampling_meta.get("n_rejected", 0) > 0:
        print(f"  Filtered out {sampling_meta['n_rejected']} structures "
              f"(min_dist < {args.filter_min_dist} Å)")

    # Convert to PyG Data
    all_data = []
    all_names = []
    for name, atoms in structures:
        data = atoms_to_data(atoms)
        all_data.append(data)
        all_names.append(name)
        print(f"  {name}: {len(atoms)} atoms")

    # ---- Resolve checkpoint and load model ----
    if args.energy_ckpt is None:
        ckpt_path, model_name, ds, task = resolve_checkpoint(
            checkpoint=args.checkpoint,
            model_name=args.model,
            ds=args.ds,
            task=args.task,
        )
        args.ds = ds
        args.task = task

        print(f"\n{'=' * 60}")
        print(f"Model: {model_name}")
        print(f"Checkpoint: {ckpt_path}")
        print(f"Device: {DEVICE}")

        model, config = load_model(ckpt_path, task=task, model_name=model_name)
    else:
        ckpt_path = None
        model_name = args.model
        task = args.task

        print(f"\n{'=' * 60}")
        print(f"Model: {model_name}")
        print(f"Energy checkpoint: {args.energy_ckpt}")
        print(f"Force checkpoint: {args.force_ckpt}")
        print(f"Device: {DEVICE}")

        energy_model, _ = load_model(args.energy_ckpt, task="energy", model_name=model_name)
        force_model, _ = load_model(args.force_ckpt, task="forces", model_name=model_name)

        class _DualModel(torch.nn.Module):
            """Lightweight wrapper merging energy + forces models into one."""
            def __init__(self, e_model, f_model):
                super().__init__()
                self._e = e_model
                self._f = f_model
            def forward(self, batch):
                e_out = self._e(batch)
                f_out = self._f(batch)
                out = dict(e_out)
                out["forces"] = f_out["forces"]
                return out

        model = _DualModel(energy_model, force_model)
    print(f"Model parameters: {model.num_params:,}")

    results = compute_force_equivariance_mad(
        model=model,
        data_list=all_data,
        data_names=all_names,
        n_rotations=args.n_rotations,
        seed=args.seed,
    )

    # Trim to target_valid (keep first N valid structures)
    valid = [r for r in results if not r.get("excluded", False)]
    excluded = [r for r in results if r.get("excluded", False)]
    n_valid = len(valid)
    n_keep = min(args.target_valid, n_valid)
    # Mark excess valid structures as trimmed
    for i, r in enumerate(valid):
        if i >= n_keep:
            r["excluded"] = True
            r["excluded_reason"] = "trimmed (excess)"

    print()
    print(f"Valid structures: {n_valid}  |  Kept: {n_keep}  |  "
          f"Excluded: |F|<{0.01*1000:.0f} meV/Å: {len(excluded)}  |  "
          f"Trimmed: {max(0, n_valid - n_keep)}")
    print()
    print(f"{'Structure':28s} {'N':5s} {'Rot':4s} "
          f"{'E_MAE(eV)':12s} {'F_MAD(meV/Å)':14s} {'|F|(meV/Å)':12s} "
          f"{'%Error':10s} {'Cosine':8s}")
    print("-" * 97)
    kept = [r for r in valid if not r.get("excluded", False)][:n_keep]
    for r in kept:
        print(
            f"{r['name']:28s} {r['n_atoms']:5d} {r['n_rotations']:4d} "
            f"{r['energy_mae']:12.2e} {r['force_mad_mev']:14.4f} "
            f"{r['force_magnitude_mev']:12.4f} {r['pct_error']:10.4f} "
            f"{r['force_cosine']:8.6f}"
        )

    # Aggregate (only kept valid structures)
    # MAE = mean across structures, MAD = median across structures
    all_results = {}
    if kept:
        e_errs = [r["energy_mae"] for r in kept]            # eV (per-structure |ΔE|)
        f_errs = [r["force_mad_mev"] for r in kept]          # meV/Å (per-structure mean|ΔF|)
        pcts = [r["pct_error"] for r in kept]
        coss = [r["force_cosine"] for r in kept]

        energy_mae = float(np.mean(e_errs))                  # Mean Absolute Error
        energy_mad = float(np.median(e_errs))                # Median Absolute Deviation
        force_mae = float(np.mean(f_errs))
        force_mad = float(np.median(f_errs))
        pct_mae = float(np.mean(pcts))
        pct_mad = float(np.median(pcts))
        cos_mean = float(np.mean(coss))
        cos_min = float(min(coss))

        print(f"\n  === Aggregate ({n_keep} valid structures) ===")
        print(f"  Energy:  MAE = {energy_mae:.4e} eV   "
              f"MAD = {energy_mad:.4e} eV")
        print(f"  Force:   MAE = {force_mae:.4f} meV/Å   "
              f"MAD = {force_mad:.4f} meV/Å")
        print(f"  %Error:  MAE = {pct_mae:.4f}%        "
              f"MAD = {pct_mad:.4f}%")
        print(f"  Cosine:  mean = {cos_mean:.6f}      "
              f"min = {cos_min:.6f}")

        # Store aggregate in a summary dict for JSON
        all_results["__summary__"] = {
            "n_valid": n_keep,
            "energy_mae_eV": energy_mae,
            "energy_mad_eV": energy_mad,
            "force_mae_mev": force_mae,
            "force_mad_mev": force_mad,
            "pct_error_mae": pct_mae,
            "pct_error_mad": pct_mad,
            "cosine_mean": cos_mean,
            "cosine_min": cos_min,
        }

    for r in results:
        all_results[r["name"]] = r

    # ---- Save JSON ----
    os.makedirs(args.output_dir, exist_ok=True)
    suffix = f"_s{args.structure_index}" if args.structure_index is not None else ""
    json_path = os.path.join(args.output_dir, f"equivariance_mad{suffix}.json")
    payload = {
        "meta": {
            "model": model_name,
            "task": task,
            "ds": args.ds,
            "checkpoint": ckpt_path,
            "energy_ckpt": args.energy_ckpt,
            "force_ckpt": args.force_ckpt,
            "source": args.source,
            "seed": args.seed,
            "n_samples": args.n_samples,
            "target_n": args.target_n,
            "filter_min_dist": args.filter_min_dist,
            "max_atoms": args.max_atoms,
            "n_rotations": args.n_rotations,
            "sampling_meta": sampling_meta,
        },
        "results": all_results,
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to: {json_path}")


if __name__ == "__main__":
    main()
