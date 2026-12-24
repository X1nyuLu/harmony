"""Paired, force-driven FIRE audit: independent E/F versus energy-gradient F.

No production caches or defaults are modified. Energy is monitored separately,
never used by FIRE or a line search. This is a controlled FIRE-only comparison,
not a reproduction of the production batched-FIRE/LBFGS/rescue timings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write
from ase.optimize import FIRE

from physical_validation.harmony_calculator import HarmonyCalculator
from physical_validation.utils import load_model
from physical_validation.hessian_utils import (
    Irreps2Cartesian, as_cartesian, assemble_hessian, internal_eigensystem,
)
from models.constant import atom_masses
from scripts.harmospec.benchmark_geometry_relaxation import (
    load_split_molecules, sample_molecules, load_theory_index, load_cache,
    initialization_args, prepare_one, geometry_metrics,
)

BASE = "checkpoints/qme14s-sp/"
DIRECT_E = BASE + "energy/equiformer_v3_l6_c128_d6/2026-07-05-06-56-ad9bf7/epoch151.pth"
DIRECT_F = BASE + "forces/equiformer_v3_l6_c128_d6/2026-06-30-11-02-cbe253/epoch185.pth"
GRAD_EF = BASE + "energy-forces/equiformer_v3_l6_c128_d6_grad/2026-07-29-09-36-799055/epoch197.pth"
HI = "checkpoints/qme14s-opt/Hi/equiformer_v3_l6_c128_d6/2026-07-31-08-11-5dfeca/epoch199.pth"
HIJ = "checkpoints/qme14s-opt/Hij/equiformer_v3_l6_c128_d6/2026-07-31-08-12-8652e3/epoch198.pth"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PairedCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, device, cutoff, force_model, energy_model=None, gradient=False):
        super().__init__()
        self.device, self.cutoff = device, cutoff
        self.force_model, self.energy_model = force_model, energy_model
        self.gradient = gradient

    def calculate(self, atoms=None, properties=("forces",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        data = HarmonyCalculator._atoms_to_data(atoms, self.cutoff).to(self.device)
        if self.gradient:
            with torch.enable_grad():
                out = self.force_model(data, return_loss=False)
            self.results["energy"] = float(out["energy"].detach().cpu().squeeze())
            self.results["forces"] = out["forces"].detach().cpu().numpy().reshape(-1, 3)
        else:
            with torch.no_grad():
                if "forces" in properties:
                    out = self.force_model(data, return_loss=False)
                    self.results["forces"] = out["forces"].cpu().numpy().reshape(-1, 3)
                if "energy" in properties:
                    self.results["energy"] = float(
                        self.energy_model(data, return_loss=False)["energy"].cpu().squeeze())
        for prop in properties:
            if not np.isfinite(self.results[prop]).all():
                raise FloatingPointError(f"Nonfinite predicted {prop}")


class ForceOnlyFIRE(FIRE):
    """ASE's default log requests energy even when logfile=None."""
    def log(self, gradient):
        pass


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def relax(initial, calc, args):
    atoms = initial.copy()
    atoms.calc = calc
    # Warm-up is excluded; reset avoids giving one arm a free initial force.
    atoms.get_forces()
    calc.reset()
    history = []
    opt = ForceOnlyFIRE(atoms, logfile=None, dt=args.dt, maxstep=args.maxstep,
                        downhill_check=False)

    def record():
        forces = atoms.get_forces()
        if not np.isfinite(atoms.positions).all() or not np.isfinite(forces).all():
            raise FloatingPointError("Nonfinite relaxation state")
        history.append({"step": opt.nsteps,
                        "fmax_eV_A": float(np.linalg.norm(forces, axis=1).max())})

    opt.attach(record)
    sync(args.device)
    start = time.perf_counter()
    error = ""
    try:
        opt.run(fmax=args.fmax, steps=args.max_steps)
        fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    except Exception as exc:
        error, fmax = repr(exc), None
    sync(args.device)
    seconds = time.perf_counter() - start
    return atoms, {"converged": not error and fmax < args.fmax,
                   "fmax_eV_A": fmax, "steps": opt.nsteps,
                   "relax_seconds": seconds, "error": error}, history


def force_checks(atoms, calc):
    probe = atoms.copy()
    probe.calc = calc
    forces = probe.get_forces()
    centered = probe.positions - probe.get_center_of_mass()
    rotation, _ = np.linalg.qr(np.random.default_rng(624).normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    rotated = atoms.copy()
    rotated.positions = atoms.positions @ rotation.T + np.array([1.3, -.7, .2])
    rotated.calc = calc
    error = rotated.get_forces() - forces @ rotation.T
    return {"net_force_eV_A": float(np.linalg.norm(forces.sum(axis=0))),
            "net_torque_eV": float(np.linalg.norm(np.cross(centered, forces).sum(axis=0))),
            "rotation_translation_force_error_eV_A": float(np.sqrt(np.mean(error**2)))}


def finite_difference_checks(atoms, calc, eps):
    """Local conservativity and E/F consistency, not a direct-Hessian test."""
    probe = atoms.copy()
    probe.calc = calc
    pos = atoms.positions.copy()
    dimension = pos.size
    jac = np.zeros((dimension, dimension))
    energy_gradient = np.zeros(dimension)
    for j in range(dimension):
        offset = np.zeros_like(pos)
        offset.flat[j] = eps
        probe.positions = pos + offset
        plus_f, plus_e = probe.get_forces().copy(), probe.get_potential_energy()
        probe.positions = pos - offset
        minus_f, minus_e = probe.get_forces().copy(), probe.get_potential_energy()
        jac[:, j] = ((plus_f - minus_f) / (2 * eps)).ravel()
        energy_gradient[j] = (plus_e - minus_e) / (2 * eps)
    probe.positions = pos
    forces = probe.get_forces().ravel()
    norm = np.linalg.norm(jac)
    return {"eps_A": eps, "jacobian_norm_eV_A2": float(norm),
            "jacobian_antisymmetry_rel": float(np.linalg.norm((jac-jac.T)/2)/norm)
            if norm > 1e-12 else None,
            "force_minus_negative_energy_gradient_rmse_eV_A":
                float(np.sqrt(np.mean((forces + energy_gradient)**2)))}


def hessian_check(atoms, hi_model, hij_model, converter, args):
    with torch.no_grad():
        data = HarmonyCalculator._atoms_to_data(atoms, args.cutoff).to(args.device)
        hi = as_cartesian(hi_model(data, return_loss=False)["Hi"], converter,
                          rank=2, symmetric=True)
        hij = as_cartesian(hij_model(data, return_loss=False)["Hij"], converter,
                           rank=2, symmetric=False)
        hessian = assemble_hessian(hi, hij, data.edge_index)
        masses = atom_masses.to(device=args.device, dtype=torch.float64)[data.x]
        _, freq, rigid, residual = internal_eigensystem(hessian, data.pos, masses)
    return {"minimum_projected_frequency_cm1": float(freq.min()),
            "rigid_modes": rigid, "rigid_projection_residual": float(residual),
            **{f"imaginary_below_minus_{t}_cm1": int((freq < -t).sum())
               for t in (0, 20, 50, 100)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/harmospec-v3"))
    parser.add_argument("--cache-dir", type=Path, default=Path("datasets/harmospec-v3-eqv3-fullml-cache"))
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--num-molecules", type=int, default=16, help="0 = all split molecules")
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--energy-ckpt", default=DIRECT_E)
    parser.add_argument("--force-ckpt", default=DIRECT_F)
    parser.add_argument("--gradient-ckpt", default=GRAD_EF)
    parser.add_argument("--Hi-ckpt", default=HI)
    parser.add_argument("--Hij-ckpt", default=HIJ)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cutoff", type=float, default=5.)
    parser.add_argument("--fmax", type=float, default=.02)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=.1)
    parser.add_argument("--maxstep", type=float, default=.2)
    parser.add_argument("--jacobian-molecules", type=int, default=3,
                        help="Expensive checks at shared initial coordinates for the first N selected molecules")
    parser.add_argument("--jacobian-eps", nargs="+", type=float, default=[.001, .003])
    parser.add_argument("--skip-hessian", action="store_true", help="Smoke test only")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if min(args.fmax, args.dt, args.maxstep, args.cutoff, *args.jacobian_eps) <= 0:
        parser.error("Thresholds, cutoffs and step sizes must be positive")
    if min(args.num_molecules, args.jacobian_molecules, args.max_steps) < 0:
        parser.error("Counts must be nonnegative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use a new/empty output directory; existing audits are not overwritten")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = sample_molecules(load_split_molecules(args.dataset / f"{args.split}.lmdb"),
                             args.num_molecules, args.seed)
    manifest = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "protocol": "paired FIRE only; identical primary RDKit conformer; no energy-driven step, no rescue; energy monitoring outside timing",
                "scope": "Hi/Hij stability is a separate model diagnostic, not curvature of the force field; FD checks have step-size error",
                "molecules": items, "torch_version": torch.__version__}
    initial_atoms, failures = {}, []
    manifest["initialization_signatures"] = {}
    for item in items:
        key = item["molecule_key"]
        try:
            _, signature = load_cache(args.cache_dir / f"{key}.npz", item["canonical_smiles"])
            manifest["initialization_signatures"][key] = signature
            prepared = prepare_one(item["canonical_smiles"], initialization_args(signature))
            atoms = Atoms(numbers=prepared["numbers"], positions=prepared["candidates"][0].positions)
            initial_atoms[key] = atoms
            write(args.output_dir / f"{key}_initial.xyz", atoms)
        except Exception as exc:
            failures.append({"molecule_key": key, "error": repr(exc)})
    manifest["initialization_failures"] = failures
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.prepare_only:
        print(f"Prepared {len(initial_atoms)}/{len(items)}; {args.output_dir}")
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    e, _ = load_model(args.energy_ckpt, task="energy", device=args.device, strict=True)
    f, fc = load_model(args.force_ckpt, task="forces", device=args.device, strict=True)
    ef, gc = load_model(args.gradient_ckpt, task="energy-forces", device=args.device, strict=True)
    if fc["is_grad"] or not gc["is_grad"]:
        raise ValueError("Checkpoint modes do not match the two comparison arms")
    calcs = {"direct": PairedCalculator(args.device, args.cutoff, f, e),
             "gradient": PairedCalculator(args.device, args.cutoff, ef, gradient=True)}
    paths = [args.energy_ckpt, args.force_ckpt, args.gradient_ckpt]
    if not args.skip_hessian:
        hi, hc = load_model(args.Hi_ckpt, task="Hi", device=args.device, strict=True)
        hij, hjc = load_model(args.Hij_ckpt, task="Hij", device=args.device, strict=True)
        if hc["is_grad"] or hjc["is_grad"]:
            raise ValueError("Use direct Hi/Hij models")
        converter = Irreps2Cartesian().to(args.device)
        paths += [args.Hi_ckpt, args.Hij_ckpt]
    manifest["checkpoint_sha256"] = {p: sha256(p) for p in paths}
    manifest["dataset_sha256"] = {p.name: sha256(p) for p in
                                  [args.dataset / f"{args.split}.lmdb", args.dataset / "theory_records.lmdb"]}
    manifest["hardware"] = torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU"
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    theories = load_theory_index(args.dataset / "theory_records.lmdb", {i["theory_id"] for i in items})
    rows, fd_rows = [], []
    for index, item in enumerate(items):
        key = item["molecule_key"]
        if key not in initial_atoms:
            continue
        initial = initial_atoms[key]
        for name in (["direct", "gradient"] if index % 2 == 0 else ["gradient", "direct"]):
            calc = calcs[name]
            print(f"[{index+1}/{len(items)}] {name}: {item['canonical_smiles']}", flush=True)
            row = {**item, "arm": name, "n_atoms": len(initial), "converged": False}
            try:
                final, result, history = relax(initial, calc, args)
                row.update(result)
                write(args.output_dir / f"{key}_{name}.xyz", final)
                pd.DataFrame(history).to_csv(args.output_dir / f"{key}_{name}_forces.csv", index=False)
                for label, atoms in [("initial", initial), ("final", final)]:
                    # Both force models see both endpoints, so convergence is not
                    # evaluated only using the model that performed relaxation.
                    for evaluator, other in calcs.items():
                        probe = atoms.copy()
                        probe.calc = other
                        row[f"{label}_{evaluator}_fmax_eV_A"] = float(np.linalg.norm(probe.get_forces(), axis=1).max())
                        row[f"{label}_{evaluator}_energy_eV"] = float(probe.get_potential_energy())
                    metrics, _, truncated, _ = geometry_metrics(item["canonical_smiles"],
                        np.asarray(theories[item["theory_id"]]["atomic_numbers"]),
                        np.asarray(theories[item["theory_id"]]["coordinates"]),
                        atoms.numbers, atoms.positions, 4096)
                    row.update({f"{label}_{k}": v for k, v in metrics.items()})
                    row[f"{label}_mapping_truncated"] = truncated
                row.update(force_checks(final, calc))
                for evaluator in calcs:
                    row[f"{evaluator}_energy_change_eV"] = (
                        row[f"final_{evaluator}_energy_eV"] - row[f"initial_{evaluator}_energy_eV"])
                if not args.skip_hessian:
                    row.update(hessian_check(final, hi, hij, converter, args))
                if index < args.jacobian_molecules:
                    for eps in args.jacobian_eps:
                        fd_rows.append({"molecule_key": key, "arm": name,
                                        **finite_difference_checks(initial, calc, eps)})
            except Exception as exc:
                row["diagnostic_error"] = repr(exc)
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.output_dir / "per_molecule.csv", index=False)
            pd.DataFrame(fd_rows).to_csv(args.output_dir / "force_consistency.csv", index=False)
            print(json.dumps(row), flush=True)
    frame = pd.DataFrame(rows)
    summary = {"requested_molecules": len(items), "initialization_failures": failures, "arms": {}}
    for name in calcs:
        group = frame[frame.arm == name] if len(frame) else pd.DataFrame()
        summary["arms"][name] = {"evaluated": len(group),
            "converged": int(group.get("converged", pd.Series(dtype=bool)).fillna(False).sum()),
            "diagnostic_failures": int(group.get("diagnostic_error", pd.Series(dtype=str)).notna().sum()),
            "numeric_counts": group.select_dtypes(include="number").count().to_dict(),
            "numeric_means": group.select_dtypes(include="number").mean().to_dict()}
        summary["arms"][name]["convergence_fraction_of_requested"] = (
            summary["arms"][name]["converged"] / len(items) if items else None)
        summary["arms"][name]["projected_stability"] = {}
        for threshold in (0, 20, 50, 100):
            col = f"imaginary_below_minus_{threshold}_cm1"
            if col in group:
                valid = group[col].dropna()
                summary["arms"][name]["projected_stability"][str(threshold)] = {
                    "evaluated": len(valid), "passing": int((valid == 0).sum()),
                    "passing_fraction_of_requested": float((valid == 0).sum()/len(items)),
                }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
