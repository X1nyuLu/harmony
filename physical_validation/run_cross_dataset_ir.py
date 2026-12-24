"""Cross-dataset geometry-optimization → harmonic-IR test.

The default experiment is intentionally narrow:

1. Load ``OC1(CC1)C#N`` from QM9S (train index 3).
2. Optimize its geometry with a QMe14S-SP energy/forces model.
3. Predict Hi/Hij and dedipole with QM9S direct models.
4. Convert the tensors to a broadened harmonic IR spectrum.
5. Compare predictions before/after optimization with the QM9S tensor-label
   spectrum at the original QM9S geometry.

Example
-------
python -m physical_validation.run_cross_dataset_ir --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from ase import Atoms
from ase.io import Trajectory, write
from ase.optimize import LBFGS
from torch_geometric.data import Data
from utils.graph import radius_directed_edges

from models.constant import atom_masses, cm_hz, hess_t
from models.equiformerV3 import Irreps2Cartesian
from physical_validation.harmony_calculator import HarmonyCalculator
from physical_validation.utils import load_model
from pred_spectrum import (
    compute_spectrum_from_tensors,
    spectrum_similarity_metrics,
)
from utils.dataloader import QM9SDataset


DEFAULT_EF_CKPT = (
    "checkpoints/qme14s-sp/energy-forces/"
    "equiformer_v3_l6_c128_d6_grad/"
    "2026-07-29-09-36-799055/latest.pth"
)
DEFAULT_HESS_CKPT = (
    "checkpoints/qm9s/Hi-Hij/equiformer_v3_l6_c128_d6/"
    "2026-06-30-11-12-9eeb82/epoch280.pth"
)
DEFAULT_DD_CKPT = (
    "checkpoints/qm9s/dedipole/equiformer_v3_l6_c128_d6/"
    "2026-06-26-14-17-77110d/epoch260.pth"
)
TARGET_SMILES = "OC1(CC1)C#N"


def parse_args():
    parser = argparse.ArgumentParser(
        description="QMe14S-SP optimization followed by QM9S harmonic-IR prediction"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--qm9-split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--qm9-index", type=int, default=3)
    parser.add_argument("--smiles", default=TARGET_SMILES)
    parser.add_argument("--energy-forces-ckpt", default=DEFAULT_EF_CKPT)
    parser.add_argument("--hessian-ckpt", default=DEFAULT_HESS_CKPT)
    parser.add_argument("--dedipole-ckpt", default=DEFAULT_DD_CKPT)
    parser.add_argument("--fmax", type=float, default=0.05, help="ASE convergence in eV/Å")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument(
        "--perturb-sigma",
        type=float,
        default=0.10,
        help="Gaussian coordinate perturbation applied before optimization (Å)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale", type=float, default=0.965)
    parser.add_argument("--ir-sigma", type=float, default=20.0)
    parser.add_argument("--output-dir", default="results/cross_dataset_ir_OC1_CC1_C_N_perturbed")
    return parser.parse_args()


def require_file(path: str):
    if not Path(path).is_file():
        raise FileNotFoundError(path)


def sample_smiles(raw) -> str | None:
    if hasattr(raw, "get"):
        return raw.get("smile", raw.get("smiles"))
    return getattr(raw, "smile", getattr(raw, "smiles", None))


def load_qm9_sample(split: str, index: int, expected_smiles: str):
    dataset = QM9SDataset(f"datasets/qm9s/{split}.lmdb")
    data = dataset[index]

    # Confirm identity from the raw LMDB object. QM9SDataset intentionally
    # does not expose SMILES on the returned PyG Data.
    import lmdb
    import pickle

    env = lmdb.open(
        f"datasets/qm9s/{split}.lmdb",
        readonly=True,
        lock=False,
        readahead=False,
        subdir=False,
    )
    with env.begin() as txn:
        raw = pickle.loads(txn.get(str(index).encode("ascii")))
    env.close()
    actual_smiles = sample_smiles(raw)
    if actual_smiles != expected_smiles:
        raise ValueError(
            f"QM9S {split}[{index}] is {actual_smiles!r}, expected "
            f"{expected_smiles!r}. Pass the correct --qm9-index."
        )
    return data, actual_smiles


def pyg_to_atoms(data: Data) -> Atoms:
    return Atoms(
        numbers=data.x.detach().cpu().numpy().reshape(-1),
        positions=data.pos.detach().cpu().numpy().reshape(-1, 3),
    )


def perturb_atoms(atoms: Atoms, sigma: float, seed: int) -> Atoms:
    perturbed = atoms.copy()
    rng = np.random.default_rng(seed)
    perturbed.positions += rng.normal(0.0, sigma, size=perturbed.positions.shape)
    return perturbed


def complete_directed_edges(n_atoms: int, device: torch.device) -> torch.Tensor:
    """Match QM9S all-pairs edges, sorted by destination for segment_coo."""
    idx = torch.arange(n_atoms, device=device)
    # EquiformerV3 reduces messages over edge_index[1]. torch_scatter's CUDA
    # segment_coo kernel requires that index to be monotonically sorted.
    dst = idx.repeat_interleave(n_atoms)
    src = idx.repeat(n_atoms)
    keep = src != dst
    edge_index = torch.stack((src[keep], dst[keep]), dim=0)
    if not bool(torch.all(edge_index[1, 1:] >= edge_index[1, :-1]).item()):
        raise RuntimeError("edge_index destinations must be monotonically sorted")
    return edge_index


def atoms_to_pyg(
    atoms: Atoms,
    device: torch.device,
    graph_cutoff: float | None = None,
) -> Data:
    n_atoms = len(atoms)
    data = Data(
        x=torch.as_tensor(atoms.numbers, dtype=torch.long, device=device),
        pos=torch.as_tensor(atoms.positions, dtype=torch.float32, device=device),
        natoms=torch.tensor([n_atoms], dtype=torch.long, device=device),
        batch=torch.zeros(n_atoms, dtype=torch.long, device=device),
    )
    if graph_cutoff is None:
        # Preserve the QM9S validation path, whose source graph is all-pairs.
        data.edge_index = complete_directed_edges(n_atoms, device)
    else:
        data.edge_index = radius_directed_edges(
            data.pos, cutoff=graph_cutoff, batch=data.batch)
    return data


def hessian_diagnostics(hi, hij, edge_index, masses, scale, positions=None):
    """Report signed vibrational frequencies after six zero modes."""
    n_atoms = len(masses)
    wmasses = masses.pow(-0.5).repeat_interleave(3)
    src, dst = edge_index
    diag = torch.arange(n_atoms, device=hi.device)
    hessian = torch.zeros(n_atoms, 3, n_atoms, 3, device=hi.device)
    hessian[dst, :, src, :] = hij
    hessian[diag, :, diag, :] = hi
    hessian = hessian.reshape(3 * n_atoms, 3 * n_atoms)
    hessian = 0.5 * (hessian + hessian.T)
    mass_matrix = wmasses[:, None] * wmasses[None, :]
    eigenvalues = torch.linalg.eigvalsh(hessian * mass_matrix) * hess_t
    centered = positions - positions.mean(dim=0) if positions is not None else None
    is_linear = centered is not None and int(torch.linalg.matrix_rank(centered).item()) <= 1
    n_remove = 5 if is_linear else 6
    zero_mode_indices = torch.topk(
        eigenvalues.abs(), k=n_remove, largest=False
    ).indices
    keep = torch.ones_like(eigenvalues, dtype=torch.bool)
    keep[zero_mode_indices] = False
    vibrational = eigenvalues[keep].sort().values
    signed = torch.sign(vibrational) * vibrational.abs().sqrt()
    signed = signed / (2 * math.pi) / cm_hz
    if scale is not None:
        signed = signed * scale
    imaginary = signed[signed < 0]
    return {
        "is_linear": bool(is_linear),
        "zero_modes_removed": n_remove,
        "n_vibrational_modes": int(len(vibrational)),
        "n_imaginary": int(len(imaginary)),
        "imaginary_frequencies_cm-1": imaginary.detach().cpu().tolist(),
        "min_signed_frequency_cm-1": float(signed.min().detach().cpu()),
    }


def predict_ir(
    atoms: Atoms,
    hessian_model,
    dedipole_model,
    ir2cart,
    device: torch.device,
    x_axis: torch.Tensor,
    scale: float,
    ir_sigma: float,
):
    data = atoms_to_pyg(atoms, device)
    with torch.no_grad():
        hess_out = hessian_model(data, return_loss=False)
        dd_out = dedipole_model(data, return_loss=False)

    hi = ir2cart(hess_out["Hi"], l=2, symmetric=True)
    hij = ir2cart(hess_out["Hij"], l=2, symmetric=False)
    dedipole = ir2cart(dd_out["dedipole"], l=2, symmetric=False)
    masses = atom_masses.to(device)[data.x.long()]
    result = compute_spectrum_from_tensors(
        hi,
        hij,
        dedipole,
        None,
        data.edge_index,
        masses,
        x_axis,
        scale=scale,
        ir_sigma=ir_sigma,
        positions=data.pos,
    )
    if result is None:
        raise RuntimeError("IR physics pipeline failed")
    result["hessian_diagnostics"] = hessian_diagnostics(
        hi, hij, data.edge_index, masses, scale, data.pos
    )
    return result


def reference_ir(
    qm9_data: Data,
    device: torch.device,
    x_axis: torch.Tensor,
    scale: float,
    ir_sigma: float,
):
    data = qm9_data.to(device)
    masses = atom_masses.to(device)[data.x.long().reshape(-1)]
    result = compute_spectrum_from_tensors(
        data.Hi,
        data.Hij,
        data.dedipole,
        None,
        data.edge_index,
        masses,
        x_axis,
        scale=scale,
        ir_sigma=ir_sigma,
        positions=data.pos,
    )
    if result is None:
        raise RuntimeError("QM9S reference IR physics pipeline failed")
    result["hessian_diagnostics"] = hessian_diagnostics(
        data.Hi, data.Hij, data.edge_index, masses, scale, data.pos
    )
    return result


def peak_table(result, top_k=12):
    freq = result["freq"].numpy()
    # Report mode intensities through the broadened spectrum sampled at the
    # nearest grid point. This keeps the table consistent with the saved curve.
    spectrum = result["ir_spectrum"].numpy()
    x_axis = np.linspace(400.0, 4000.0, len(spectrum))
    valid = (freq >= x_axis[0]) & (freq <= x_axis[-1])
    freq = freq[valid]
    values = np.array([spectrum[np.abs(x_axis - f).argmin()] for f in freq])
    order = np.argsort(values)[::-1][:top_k]
    return [
        {"frequency_cm-1": float(freq[i]), "broadened_intensity": float(values[i])}
        for i in order
    ]


def main():
    args = parse_args()
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA is not available; pass --device cpu only for debugging.")
    device = torch.device(args.device)
    for path in (
        args.energy_forces_ckpt,
        args.hessian_ckpt,
        args.dedipole_ckpt,
    ):
        require_file(path)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading QM9S {args.qm9_split}[{args.qm9_index}]...")
    qm9_data, smiles = load_qm9_sample(args.qm9_split, args.qm9_index, args.smiles)
    reference_atoms = pyg_to_atoms(qm9_data)
    initial_atoms = perturb_atoms(reference_atoms, args.perturb_sigma, args.seed)
    write(output_dir / "reference_qm9s.xyz", reference_atoms)
    write(output_dir / "initial_perturbed.xyz", initial_atoms)

    print("Loading QMe14S-SP energy/forces model...")
    calculator = HarmonyCalculator(
        checkpoint=args.energy_forces_ckpt,
        task="energy-forces",
        model_name="equiformer_v3_l6_c128_d6_grad",
        device=device,
    )
    optimized_atoms = initial_atoms.copy()
    optimized_atoms.calc = calculator
    initial_energy = float(optimized_atoms.get_potential_energy())
    initial_force_max = float(np.linalg.norm(optimized_atoms.get_forces(), axis=1).max())

    trajectory_path = output_dir / "optimization.traj"
    optimizer = LBFGS(
        optimized_atoms,
        trajectory=Trajectory(trajectory_path, "w", optimized_atoms),
        logfile=str(output_dir / "optimization.log"),
    )
    converged = bool(optimizer.run(fmax=args.fmax, steps=args.max_steps))
    n_steps = int(optimizer.get_number_of_steps())
    final_energy = float(optimized_atoms.get_potential_energy())
    final_force_max = float(np.linalg.norm(optimized_atoms.get_forces(), axis=1).max())
    write(output_dir / "optimized_qme14s_sp.xyz", optimized_atoms)

    print("Loading QM9S Hi/Hij and dedipole models...")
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

    print("Predicting reference, pre-opt, and post-opt IR spectra...")
    ref = reference_ir(qm9_data, device, x_axis, args.scale, args.ir_sigma)
    pre = predict_ir(
        initial_atoms,
        hessian_model,
        dedipole_model,
        ir2cart,
        device,
        x_axis,
        args.scale,
        args.ir_sigma,
    )
    post = predict_ir(
        optimized_atoms,
        hessian_model,
        dedipole_model,
        ir2cart,
        device,
        x_axis,
        args.scale,
        args.ir_sigma,
    )

    x_np = x_axis.numpy()
    ref_spec = ref["ir_spectrum"].numpy()
    pre_spec = pre["ir_spectrum"].numpy()
    post_spec = post["ir_spectrum"].numpy()
    np.savez(
        output_dir / "ir_spectra.npz",
        x_axis_cm_1=x_np,
        qm9s_label_reference=ref_spec,
        qm9s_model_preopt=pre_spec,
        qm9s_model_postopt=post_spec,
        reference_frequencies_cm_1=ref["freq"].numpy(),
        preopt_frequencies_cm_1=pre["freq"].numpy(),
        postopt_frequencies_cm_1=post["freq"].numpy(),
        initial_positions=initial_atoms.positions,
        optimized_positions=optimized_atoms.positions,
        reference_positions=reference_atoms.positions,
        atomic_numbers=initial_atoms.numbers,
    )

    metrics = {
        "smiles": smiles,
        "qm9_source": f"{args.qm9_split}[{args.qm9_index}]",
        "optimization": {
            "converged": converged,
            "steps": n_steps,
            "fmax_target_eV_A": args.fmax,
            "initial_energy_eV": initial_energy,
            "final_energy_eV": final_energy,
            "energy_change_eV": final_energy - initial_energy,
            "initial_force_max_eV_A": initial_force_max,
            "final_force_max_eV_A": final_force_max,
            "optimization_rms_displacement_A": float(
                np.sqrt(np.mean((optimized_atoms.positions - initial_atoms.positions) ** 2))
            ),
            "perturb_sigma_A": args.perturb_sigma,
            "perturb_seed": args.seed,
            "actual_perturbation_rms_A": float(
                np.sqrt(np.mean((initial_atoms.positions - reference_atoms.positions) ** 2))
            ),
            "optimized_vs_qm9s_reference_rms_A": float(
                np.sqrt(np.mean((optimized_atoms.positions - reference_atoms.positions) ** 2))
            ),
        },
        "similarity_to_qm9s_label_reference": {
            "preopt": spectrum_similarity_metrics(pre_spec, ref_spec),
            "postopt": spectrum_similarity_metrics(post_spec, ref_spec),
        },
        "preopt_vs_postopt": spectrum_similarity_metrics(pre_spec, post_spec),
        "hessian_diagnostics": {
            "qm9s_label_reference": ref["hessian_diagnostics"],
            "qm9s_model_preopt": pre["hessian_diagnostics"],
            "qm9s_model_postopt": post["hessian_diagnostics"],
        },
        "top_peaks": {
            "qm9s_label_reference": peak_table(ref),
            "qm9s_model_preopt": peak_table(pre),
            "qm9s_model_postopt": peak_table(post),
        },
        "checkpoints": {
            "energy_forces": args.energy_forces_ckpt,
            "hessian": args.hessian_ckpt,
            "dedipole": args.dedipole_ckpt,
        },
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)

    def normalized(y):
        maximum = np.max(np.abs(y))
        return y / maximum if maximum > 0 else y

    plt.figure(figsize=(11, 5))
    plt.plot(x_np, normalized(ref_spec), label="QM9S tensor-label reference", lw=2)
    plt.plot(x_np, normalized(pre_spec), label="QM9S model @ perturbed geometry", alpha=0.85)
    plt.plot(x_np, normalized(post_spec), label="QM9S model @ QMe14S-SP optimized geometry", alpha=0.85)
    plt.xlabel("Wavenumber (cm$^{-1}$)")
    plt.ylabel("Normalized IR intensity")
    plt.xlim(400, 4000)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(output_dir / "ir_comparison.png", dpi=220)
    plt.close()

    print(json.dumps(metrics["optimization"], indent=2))
    print(json.dumps(metrics["similarity_to_qm9s_label_reference"], indent=2))
    print(json.dumps(metrics["hessian_diagnostics"], indent=2))
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
