"""Predict a DFT-level harmonic IR spectrum from only a SMILES string.

Pipeline:
SMILES -> RDKit ETKDG 3D -> MMFF/UFF optimization -> HARMONY energy/force
optimization -> HARMONY Hi/Hij/dedipole -> harmonic IR + virtual-frequency
diagnostics.

Example:
    python -m physical_validation.predict_ir_from_smiles \
        --smiles 'OC1(CC1)C#N' --device cuda:0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from ase import Atoms
from ase.io import Trajectory, write
from ase.optimize import LBFGS
from rdkit import Chem
from rdkit.Chem import AllChem

from models.equiformerV3 import Irreps2Cartesian
from physical_validation.harmony_calculator import HarmonyCalculator
from physical_validation.run_cross_dataset_ir import (
    DEFAULT_DD_CKPT,
    DEFAULT_EF_CKPT,
    DEFAULT_HESS_CKPT,
    predict_ir,
)
from physical_validation.utils import load_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="SMILES -> RDKit conformer -> HARMONY optimization -> harmonic IR"
    )
    parser.add_argument("--smiles", default="OC1(CC1)C#N")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument("--fmax", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--scale", type=float, default=0.965)
    parser.add_argument("--ir-sigma", type=float, default=20.0)
    parser.add_argument("--energy-forces-ckpt", default=DEFAULT_EF_CKPT)
    parser.add_argument("--hessian-ckpt", default=DEFAULT_HESS_CKPT)
    parser.add_argument("--dedipole-ckpt", default=DEFAULT_DD_CKPT)
    parser.add_argument("--output-dir", default="results/ir_from_smiles")
    return parser.parse_args()


def require_file(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)


def rdkit_conformer(smiles, seed, max_iters):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = False
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        raise RuntimeError("RDKit ETKDG embedding failed")

    if AllChem.MMFFHasAllMoleculeParams(mol):
        force_field = "MMFF94"
        opt_status = AllChem.MMFFOptimizeMolecule(
            mol, maxIters=max_iters, mmffVariant="MMFF94"
        )
    elif AllChem.UFFHasAllMoleculeParams(mol):
        force_field = "UFF"
        opt_status = AllChem.UFFOptimizeMolecule(mol, maxIters=max_iters)
    else:
        raise RuntimeError("Neither MMFF94 nor UFF supports all atoms in this molecule")

    conf = mol.GetConformer()
    positions = np.asarray(conf.GetPositions(), dtype=np.float64)
    numbers = np.asarray([atom.GetAtomicNum() for atom in mol.GetAtoms()])
    atoms = Atoms(numbers=numbers, positions=positions)
    meta = {
        "canonical_smiles": Chem.MolToSmiles(
            Chem.RemoveHs(mol), canonical=True, isomericSmiles=True
        ),
        "n_atoms_with_hydrogen": int(mol.GetNumAtoms()),
        "force_field": force_field,
        "force_field_converged": opt_status == 0,
        "force_field_status": int(opt_status),
    }
    return atoms, meta


def main():
    args = parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select a valid --device")
    device = torch.device(args.device)
    for path in (
        args.energy_forces_ckpt,
        args.hessian_ckpt,
        args.dedipole_ckpt,
    ):
        require_file(path)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building RDKit conformer for {args.smiles!r}...")
    rdkit_atoms, rdkit_meta = rdkit_conformer(
        args.smiles, args.seed, args.rdkit_max_iters
    )
    write(output_dir / "rdkit_optimized.xyz", rdkit_atoms)

    print("Optimizing with QMe14S-SP energy/forces model...")
    calculator = HarmonyCalculator(
        checkpoint=args.energy_forces_ckpt,
        task="energy-forces",
        model_name="equiformer_v3_l6_c128_d6_grad",
        device=device,
    )
    optimized_atoms = rdkit_atoms.copy()
    optimized_atoms.calc = calculator
    initial_energy = float(optimized_atoms.get_potential_energy())
    initial_fmax = float(np.linalg.norm(optimized_atoms.get_forces(), axis=1).max())
    trajectory = Trajectory(
        output_dir / "model_optimization.traj", "w", optimized_atoms
    )
    optimizer = LBFGS(
        optimized_atoms,
        trajectory=trajectory,
        logfile=str(output_dir / "model_optimization.log"),
    )
    try:
        converged = bool(optimizer.run(fmax=args.fmax, steps=args.max_steps))
    finally:
        trajectory.close()
    final_energy = float(optimized_atoms.get_potential_energy())
    final_fmax = float(np.linalg.norm(optimized_atoms.get_forces(), axis=1).max())
    write(output_dir / "model_optimized.xyz", optimized_atoms)

    print("Predicting QM9S Hi/Hij, dedipole, and harmonic IR...")
    hessian_model, _ = load_model(
        args.hessian_ckpt,
        task="Hi-Hij",
        model_name="equiformer_v3_l6_c128_d6",
        device=device,
    )
    dedipole_model, _ = load_model(
        args.dedipole_ckpt,
        task="dedipole",
        model_name="equiformer_v3_l6_c128_d6",
        device=device,
    )
    ir2cart = Irreps2Cartesian().to(device)
    x_axis = torch.linspace(400.0, 4000.0, 1024)
    result = predict_ir(
        optimized_atoms,
        hessian_model,
        dedipole_model,
        ir2cart,
        device,
        x_axis,
        args.scale,
        args.ir_sigma,
    )

    spectrum = result["ir_spectrum"].numpy()
    frequencies = result["freq"].numpy()
    np.savez(
        output_dir / "harmonic_ir.npz",
        x_axis_cm_1=x_axis.numpy(),
        ir_spectrum=spectrum,
        frequencies_cm_1=frequencies,
        atomic_numbers=optimized_atoms.numbers,
        positions=optimized_atoms.positions,
    )

    diagnostics = result["hessian_diagnostics"]
    summary = {
        "input_smiles": args.smiles,
        "rdkit": rdkit_meta,
        "model_optimization": {
            "converged": converged,
            "steps": int(optimizer.get_number_of_steps()),
            "fmax_target_eV_A": args.fmax,
            "initial_energy_eV": initial_energy,
            "final_energy_eV": final_energy,
            "energy_change_eV": final_energy - initial_energy,
            "initial_force_max_eV_A": initial_fmax,
            "final_force_max_eV_A": final_fmax,
            "rms_displacement_from_rdkit_A": float(
                np.sqrt(np.mean((optimized_atoms.positions - rdkit_atoms.positions) ** 2))
            ),
        },
        "hessian_diagnostics": diagnostics,
        "checkpoints": {
            "energy_forces": args.energy_forces_ckpt,
            "hessian": args.hessian_ckpt,
            "dedipole": args.dedipole_ckpt,
        },
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    normalized = spectrum / max(float(np.max(np.abs(spectrum))), 1e-12)
    plt.figure(figsize=(10, 4.5))
    plt.plot(x_axis.numpy(), normalized, lw=1.6)
    plt.xlabel("Wavenumber (cm$^{-1}$)")
    plt.ylabel("Normalized IR intensity")
    plt.xlim(400, 4000)
    plt.tight_layout()
    plt.savefig(output_dir / "harmonic_ir.png", dpi=220)
    plt.close()

    print(json.dumps(summary["rdkit"], indent=2))
    print(json.dumps(summary["model_optimization"], indent=2))
    print(json.dumps(summary["hessian_diagnostics"], indent=2))
    if diagnostics["n_imaginary"]:
        print("WARNING: optimized structure has predicted imaginary frequencies")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
