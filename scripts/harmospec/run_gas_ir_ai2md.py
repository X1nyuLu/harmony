#!/usr/bin/env python3
"""Run and collect the gas-phase AI2MD IR benchmark.

This is intentionally a thin orchestrator around the maintained ``md.run_md``
and ``md.run_spectrum`` interfaces.  One invocation can run selected manifest
rows serially on one GPU; scheduler arrays should invoke one ``--index`` per
GPU.  Every sample writes independent logs, spectra, timing, and metrics, so a
partially completed benchmark is resumable.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MACE_BACKEND = "mace-off23-qme14s-dipole"


def _requested_backend(argv: list[str]) -> str | None:
    """Read only --backend before importing either e3nn environment."""
    for index, value in enumerate(argv):
        if value == "--backend" and index + 1 < len(argv):
            return argv[index + 1]
        if value.startswith("--backend="):
            return value.split("=", 1)[1]
    return None


def _reexec_in_mace_environment() -> None:
    """Isolate MACE/e3nn 0.4.4 from HARMONY/e3nn 0.5.7."""
    if _requested_backend(sys.argv[1:]) != MACE_BACKEND:
        return
    mace_prefix = PROJECT_ROOT / ".venv-mace"
    mace_python = mace_prefix / "bin" / "python"
    if Path(sys.prefix).resolve() == mace_prefix.resolve():
        return
    if not mace_python.is_file():
        raise RuntimeError(
            "MACE backend requires the isolated .venv-mace environment. "
            "Run `bash scripts/harmospec/install_mace_md_env.sh` once."
        )
    environment = os.environ.copy()
    environment["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    environment.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))
    os.execve(
        str(mace_python),
        [str(mace_python), str(Path(__file__).resolve()), *sys.argv[1:]],
        environment,
    )


_reexec_in_mace_environment()

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.io import read as read_atoms
from ase.io import write as write_atoms
from scipy.spatial.distance import cosine as cosine_distance

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.harmospec.prepare_gas_ir_ai2md import rdkit_optimized_structure

DEFAULT_ENERGY_FORCES_CKPT = (
    "checkpoints/qme14s-sp/energy-forces/equiformer_v3_l6_c128_d6_grad/"
    "2026-07-29-09-36-799055/epoch197.pth"
)
DEFAULT_DIPOLE_CKPT = (
    "checkpoints/qme14s-sp/dipole/equiformer_v3_l6_c128_d6/"
    "2026-07-03-09-41-f8f65c/epoch195.pth"
)
DEFAULT_UPSTREAM_EF_CKPT = (
    "checkpoints/external/detanet_md/qme14s/ef7.pth"
)
DEFAULT_UPSTREAM_DIPOLE_CKPT = (
    "checkpoints/external/detanet_md/qme14s/dipole7.pth"
)
DEFAULT_MACE_OFF23_MODEL = (
    "checkpoints/external/mace/MACE-OFF23_medium.model"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run gas-phase MLMD IR panel")
    parser.add_argument(
        "--backend",
        choices=(
            "harmony-eqv3", "detanet-md-qme14s", "detanet-selftrained",
            "mace-off23-qme14s-dipole",
        ),
        default="harmony-eqv3",
        help="Potential/property checkpoint family",
    )
    parser.add_argument(
        "--benchmark-dir", type=Path,
        default=None,
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--index", type=int, action="append")
    selection.add_argument(
        "--ordinal", type=int, action="append",
        help="Zero-based row ordinal in the 45-sample manifest (0--44)",
    )
    selection.add_argument(
        "--shard-index", type=int,
        help=(
            "Zero-based round-robin worker index. With --num-shards 15 each "
            "worker receives three size-balanced molecules from the 45 panel."
        ),
    )
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument(
        "--collect-only", action="store_true",
        help="Do not run dynamics; rebuild summary.csv from completed samples",
    )
    parser.add_argument(
        "--defer-collect", action="store_true",
        help=(
            "Write per-sample outputs only. Use for scheduler arrays, then run "
            "one --collect-only command after every worker finishes."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--energy-forces-ckpt", default=None,
        help="One gradient checkpoint supplying energy and forces in one forward",
    )
    parser.add_argument("--dipole-ckpt", default=None)
    parser.add_argument(
        "--mace-model", default=None,
        help=(
            "MACE-OFF23 model path. The MACE backend defaults to the shared "
            "repo checkpoint, avoiding machine-local caches and downloads."
        ),
    )
    parser.add_argument(
        "--mace-default-dtype", choices=("float32", "float64"),
        default="float32",
    )
    parser.add_argument("--n-steps", type=int, default=50000)
    parser.add_argument("--skip-initial", type=int, default=10000)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--time-step", type=float, default=0.5)
    parser.add_argument("--resolution", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--num-conformers", type=int, default=8)
    parser.add_argument("--etkdg-prune-rms", type=float, default=0.25)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument("--qc-max-temperature", type=float, default=2000.0)
    parser.add_argument("--qc-max-bond-stretch", type=float, default=2.0)
    parser.add_argument("--allow-qc-failure", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}; first run scripts/harmospec/prepare_gas_ir_ai2md.py"
        )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["panel_index"] = int(row["panel_index"])
        row["record_index"] = int(row["record_index"])
        row["heavy_atom_count"] = int(row["heavy_atom_count"])
        row["total_atom_count"] = int(row["total_atom_count"])
        row["population_weight"] = float(row["population_weight"])
    return rows


def validate_checkpoints(args: argparse.Namespace) -> None:
    names = (
        ("dipole_ckpt",)
        if args.backend == "mace-off23-qme14s-dipole"
        else ("energy_forces_ckpt", "dipole_ckpt")
    )
    for name in names:
        path = Path(getattr(args, name))
        if not path.is_file():
            raise FileNotFoundError(f"--{name.replace('_', '-')} not found: {path}")
    if args.backend == "mace-off23-qme14s-dipole":
        mace_path = Path(args.mace_model)
        if not mace_path.is_file():
            raise FileNotFoundError(
                f"--mace-model not found: {mace_path}. Copy the pretrained "
                "MACE-OFF23 checkpoint into the shared repository path."
            )
    if args.backend in {"detanet-md-qme14s", "mace-off23-qme14s-dipole"}:
        from md.upstream_detanet import verify_official_checkpoint

        digests = {
            "dipole": verify_official_checkpoint(args.dipole_ckpt, "dipole"),
        }
        if args.backend == "detanet-md-qme14s":
            digests["energy_forces"] = verify_official_checkpoint(
                args.energy_forces_ckpt, "energy_forces"
            )
        print(f"[preflight] official QMe14S checkpoints verified: {digests}")


def resolve_backend_defaults(args: argparse.Namespace) -> None:
    """Resolve method-specific paths without changing explicit CLI values."""
    if args.backend == "detanet-selftrained":
        args.benchmark_dir = args.benchmark_dir or Path('md_runs/gas_ir_detanet_selftrained_benchmark')
        if not args.energy_forces_ckpt or not args.dipole_ckpt:
            raise ValueError('detanet-selftrained requires explicit energy-forces and dipole checkpoints')
    elif args.backend == "detanet-md-qme14s":
        args.benchmark_dir = args.benchmark_dir or Path(
            "md_runs/gas_ir_detanet_md_qme14s_benchmark"
        )
        args.energy_forces_ckpt = (
            args.energy_forces_ckpt or DEFAULT_UPSTREAM_EF_CKPT
        )
        args.dipole_ckpt = args.dipole_ckpt or DEFAULT_UPSTREAM_DIPOLE_CKPT
    elif args.backend == "mace-off23-qme14s-dipole":
        args.benchmark_dir = args.benchmark_dir or Path(
            "md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark"
        )
        args.dipole_ckpt = args.dipole_ckpt or DEFAULT_UPSTREAM_DIPOLE_CKPT
        args.mace_model = args.mace_model or DEFAULT_MACE_OFF23_MODEL
    else:
        args.benchmark_dir = args.benchmark_dir or Path(
            "md_runs/gas_ir_ai2md_2d_benchmark"
        )
        args.energy_forces_ckpt = (
            args.energy_forces_ckpt or DEFAULT_ENERGY_FORCES_CKPT
        )
        args.dipole_ckpt = args.dipole_ckpt or DEFAULT_DIPOLE_CKPT


def command_text(command: list[str]) -> str:
    import shlex

    return " ".join(shlex.quote(value) for value in command)


def run_logged(command: list[str], log_path: Path, dry_run: bool) -> float:
    print(command_text(command))
    if dry_run:
        return 0.0
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"command: {command_text(command)}\n")
        log.flush()
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return time.perf_counter() - start


def normalized_cosine(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray):
    valid = mask & np.isfinite(prediction) & np.isfinite(target)
    prediction = np.clip(prediction[valid], 0.0, None)
    target = np.clip(target[valid], 0.0, None)
    if (
        prediction.size < 2 or prediction.std() <= 1e-12
        or target.std() <= 1e-12
    ):
        return float("nan")
    prediction = (prediction - prediction.min()) / max(
        prediction.max() - prediction.min(), 1e-12
    )
    target = (target - target.min()) / max(target.max() - target.min(), 1e-12)
    return float(1.0 - cosine_distance(prediction, target))


def interpolate_ai2md(npz_path: Path, grid: np.ndarray) -> np.ndarray:
    payload = np.load(npz_path)
    frequency = np.asarray(payload["frequencies_cm"], dtype=np.float64).reshape(-1)
    intensity = np.asarray(payload["intensities"], dtype=np.float64).squeeze()
    if intensity.ndim != 1:
        intensity = intensity.reshape(intensity.shape[0], -1).sum(axis=-1)
    if len(frequency) != len(intensity):
        raise ValueError(
            f"frequency/intensity mismatch: {frequency.shape} vs {intensity.shape}"
        )
    valid = np.isfinite(frequency) & np.isfinite(intensity)
    frequency, intensity = frequency[valid], np.clip(intensity[valid], 0.0, None)
    order = np.argsort(frequency)
    frequency, intensity = frequency[order], intensity[order]
    frequency, unique = np.unique(frequency, return_index=True)
    intensity = intensity[unique]
    if len(frequency) < 2:
        raise ValueError("AI2MD spectrum contains fewer than two finite frequencies")
    return np.interp(grid, frequency, intensity, left=0.0, right=0.0)


def _initial_bonds(atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(atoms.positions, dtype=np.float64)
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    pairs, lengths = [], []
    for left in range(len(atoms)):
        for right in range(left + 1, len(atoms)):
            distance = float(np.linalg.norm(positions[left] - positions[right]))
            cutoff = 1.25 * (
                covalent_radii[numbers[left]] + covalent_radii[numbers[right]]
            )
            if 0.35 < distance <= cutoff:
                pairs.append((left, right))
                lengths.append(distance)
    return np.asarray(pairs, dtype=np.int64), np.asarray(lengths, dtype=np.float64)


def _aligned_rmsd(reference: np.ndarray, coordinates: np.ndarray) -> float:
    reference = reference - reference.mean(axis=0, keepdims=True)
    coordinates = coordinates - coordinates.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(coordinates.T @ reference)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    delta = coordinates @ rotation - reference
    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=-1))))


def trajectory_qc(
    hdf5_path: Path,
    initial_xyz: Path,
    expected_frames: int,
    max_temperature: float,
    max_bond_stretch: float,
) -> dict:
    """Check that an MD trajectory is complete, finite, and non-dissociative."""
    from schnetpack.md.data import HDF5Loader

    loader = HDF5Loader(
        str(hdf5_path), skip_initial=0, load_properties=True
    )
    try:
        positions = np.asarray(loader.get_positions(mol_idx=0), dtype=np.float64)
        forces = np.asarray(
            loader.get_property("forces", atomistic=True, mol_idx=0),
            dtype=np.float64,
        )
        dipole = np.asarray(
            loader.get_property("dipole_moment", atomistic=False, mol_idx=0),
            dtype=np.float64,
        )
        temperature = np.asarray(
            loader.get_temperature(mol_idx=0), dtype=np.float64
        ).reshape(-1)
    finally:
        loader.database.close()

    # SchNetPack HDF5 positions use nm; benchmark XYZ coordinates use Å.
    positions_angstrom = positions * 10.0
    atoms = read_atoms(initial_xyz)
    reference = np.asarray(atoms.positions, dtype=np.float64)
    pairs, initial_lengths = _initial_bonds(atoms)
    reasons = []
    frame_count = int(positions_angstrom.shape[0])
    finite_positions = bool(np.isfinite(positions_angstrom).all())
    finite_forces = bool(np.isfinite(forces).all())
    finite_dipole = bool(np.isfinite(dipole).all())
    finite_temperature = bool(np.isfinite(temperature).all())
    if frame_count != expected_frames:
        reasons.append(f"frames={frame_count}, expected={expected_frames}")
    if not finite_positions:
        reasons.append("non-finite positions")
    if not finite_forces:
        reasons.append("non-finite forces")
    if not finite_dipole:
        reasons.append("non-finite dipole")
    if not finite_temperature:
        reasons.append("non-finite temperature")

    maximum_temperature = (
        float(np.nanmax(temperature)) if temperature.size else float("nan")
    )
    if not math.isfinite(maximum_temperature) or maximum_temperature > max_temperature:
        reasons.append(
            f"maximum temperature {maximum_temperature:.3f} K exceeds "
            f"{max_temperature:.3f} K"
        )

    maximum_stretch = 1.0
    if pairs.size and finite_positions:
        bond_vectors = (
            positions_angstrom[:, pairs[:, 0], :]
            - positions_angstrom[:, pairs[:, 1], :]
        )
        lengths = np.linalg.norm(bond_vectors, axis=-1)
        maximum_stretch = float(np.max(lengths / initial_lengths[None, :]))
        if maximum_stretch > max_bond_stretch:
            reasons.append(
                f"maximum bond stretch ratio {maximum_stretch:.3f} exceeds "
                f"{max_bond_stretch:.3f}"
            )

    final_rmsd = (
        _aligned_rmsd(reference, positions_angstrom[-1])
        if frame_count and positions_angstrom.shape[1:] == reference.shape
        and finite_positions else float("nan")
    )
    force_norm = np.linalg.norm(forces.reshape(frame_count, -1, 3), axis=-1)
    report = {
        "qc_pass": not reasons,
        "failure_reasons": reasons,
        "frames": frame_count,
        "expected_frames": expected_frames,
        "finite_positions": finite_positions,
        "finite_forces": finite_forces,
        "finite_dipole": finite_dipole,
        "finite_temperature": finite_temperature,
        "temperature_median_k": float(np.nanmedian(temperature)),
        "temperature_p99_k": float(np.nanquantile(temperature, 0.99)),
        "temperature_max_k": maximum_temperature,
        "force_norm_max_eV_A": float(np.nanmax(force_norm)),
        "initial_bond_count": int(len(initial_lengths)),
        "maximum_bond_stretch_ratio": maximum_stretch,
        "final_aligned_rmsd_A": final_rmsd,
    }
    return report


def evaluate_sample(row: dict, run_dir: Path, timings: dict) -> dict:
    reference = np.load(row["reference_path"])
    grid = np.asarray(reference["frequency_cm1"], dtype=np.float64)
    target = np.asarray(reference["experimental_ir"], dtype=np.float64)
    dft = np.asarray(reference["harmonic_dft_ir"], dtype=np.float64)
    mask = np.asarray(reference["mask"], dtype=bool)
    ai2md = interpolate_ai2md(run_dir / "ir.npz", grid)
    np.savez_compressed(
        run_dir / "ir_1024.npz",
        frequency_cm1=grid.astype(np.float32),
        ai2md_ir=ai2md.astype(np.float32),
        experimental_ir=target.astype(np.float32),
        harmonic_dft_ir=dft.astype(np.float32),
        mask=mask,
    )
    result = {
        "panel_index": row["panel_index"],
        "sample_id": row["sample_id"],
        "record_index": row["record_index"],
        "canonical_smiles": row["canonical_smiles"],
        "heavy_atom_count": row["heavy_atom_count"],
        "total_atom_count": row["total_atom_count"],
        "population_weight": row["population_weight"],
        "ai2md_exp_cosine": normalized_cosine(ai2md, target, mask),
        "dft_exp_cosine": normalized_cosine(dft, target, mask),
        **timings,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def requested_run_contract(row: dict, args: argparse.Namespace) -> dict:
    """Parameters that must match before a completed sample may be reused."""
    return {
        "backend": args.backend,
        "n_steps": args.n_steps,
        "skip_initial": args.skip_initial,
        "temperature_k": args.temperature,
        "time_step_fs": args.time_step,
        "spectrum_resolution": args.resolution,
        "seed": args.seed + row["panel_index"],
        "num_conformers": args.num_conformers,
        "etkdg_prune_rms_A": args.etkdg_prune_rms,
        "rdkit_max_iters": args.rdkit_max_iters,
        "energy_forces_checkpoint": args.energy_forces_ckpt,
        "dipole_checkpoint": args.dipole_ckpt,
        "mace_model": (
            args.mace_model
            if args.backend == "mace-off23-qme14s-dipole" else None
        ),
        "mace_default_dtype": (
            args.mace_default_dtype
            if args.backend == "mace-off23-qme14s-dipole" else None
        ),
    }


def run_sample(row: dict, args: argparse.Namespace) -> dict | None:
    run_dir = args.benchmark_dir / "runs" / row["sample_id"]
    if run_dir.exists() and args.overwrite and not args.restart and not args.dry_run:
        shutil.rmtree(run_dir)
    if not args.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file() and not args.overwrite:
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        requested = requested_run_contract(row, args)
        if existing.get("run_contract") != requested:
            raise RuntimeError(
                f"completed output has a different run contract: {metrics_path}; "
                "pass --overwrite to replace smoke/stale outputs"
            )
        (run_dir / "FAILED.txt").unlink(missing_ok=True)
        print(f"[{row['sample_id']}] complete; reusing {metrics_path}")
        return existing

    rdkit_args = SimpleNamespace(
        seed=args.seed,
        num_conformers=args.num_conformers,
        etkdg_prune_rms=args.etkdg_prune_rms,
        rdkit_max_iters=args.rdkit_max_iters,
    )
    conformer_started = time.perf_counter()
    geometry = rdkit_optimized_structure(row["canonical_smiles"], rdkit_args)
    rdkit_conformer_seconds = time.perf_counter() - conformer_started
    start_xyz = run_dir / "rdkit_optimized.xyz"
    if not args.dry_run:
        atoms = Atoms(
            numbers=geometry["atomic_numbers"],
            positions=geometry["coordinates"],
        )
        atoms.info["canonical_smiles"] = row["canonical_smiles"]
        atoms.info["geometry_origin"] = "smiles_etkdgv3_forcefield"
        atoms.info["force_field"] = geometry["force_field"]
        write_atoms(start_xyz, atoms, format="extxyz")

    python = sys.executable
    md_command = [
        python, "-u", "-m", "md.run_md",
        "--atoms", str(start_xyz),
        "--dipole-ckpt", args.dipole_ckpt,
        "--workdir", str(run_dir),
        "--n-steps", str(args.n_steps),
        "--temperature", str(args.temperature),
        "--time-step", str(args.time_step),
        "--seed", str(args.seed + row["panel_index"]),
        "--device", args.device,
    ]
    if args.backend in {"harmony-eqv3", "detanet-selftrained"}:
        md_command.extend(["--energy-forces-ckpt", args.energy_forces_ckpt])
    elif args.backend == "detanet-md-qme14s":
        md_command.extend(["--energy-forces-ckpt", args.energy_forces_ckpt])
        md_command.extend(["--checkpoint-family", "detanet-md-qme14s"])
    else:
        md_command.extend([
            "--checkpoint-family", "mace-off23-qme14s-dipole",
            "--mace-model", args.mace_model,
            "--mace-default-dtype", args.mace_default_dtype,
        ])
    if args.restart:
        md_command.append("--restart")
    spectrum_command = [
        python, "-u", "-m", "md.run_spectrum",
        "--hdf5", str(run_dir / "simulation.hdf5"),
        "--mode", "ir",
        "--resolution", str(args.resolution),
        "--skip-initial", str(args.skip_initial),
        "--molecule-idx", "1",
        "--out", str(run_dir / "ir.npz"),
        "--timing-json", str(run_dir / "spectrum_timing.json"),
        "--plot", str(run_dir / "ir.png"),
        "--xlim", "400", "4000",
    ]
    print(
        f"[{row['sample_id']}] heavy={row['heavy_atom_count']} "
        f"atoms={row['total_atom_count']} smiles={row['canonical_smiles']}"
    )
    md_seconds = run_logged(md_command, run_dir / "md.log", args.dry_run)
    if not args.dry_run:
        qc = trajectory_qc(
            run_dir / "simulation.hdf5",
            start_xyz,
            expected_frames=args.n_steps,
            max_temperature=args.qc_max_temperature,
            max_bond_stretch=args.qc_max_bond_stretch,
        )
        (run_dir / "trajectory_qc.json").write_text(
            json.dumps(qc, indent=2, sort_keys=True), encoding="utf-8"
        )
        if not qc["qc_pass"] and not args.allow_qc_failure:
            raise RuntimeError(
                "trajectory QC failed: " + "; ".join(qc["failure_reasons"])
            )
    spectrum_seconds = run_logged(
        spectrum_command, run_dir / "spectrum.log", args.dry_run
    )
    if args.dry_run:
        return None
    internal_timing_path = run_dir / "md_timing.json"
    if not internal_timing_path.is_file():
        raise FileNotFoundError(f"MD timing output was not written: {internal_timing_path}")
    internal_timing = json.loads(internal_timing_path.read_text(encoding="utf-8"))
    spectrum_timing_path = run_dir / "spectrum_timing.json"
    if not spectrum_timing_path.is_file():
        raise FileNotFoundError(
            f"spectrum timing output was not written: {spectrum_timing_path}"
        )
    spectrum_timing = json.loads(
        spectrum_timing_path.read_text(encoding="utf-8")
    )
    spectrum_analysis_seconds = spectrum_timing["spectrum_analysis_seconds"]
    result = evaluate_sample(
        row,
        run_dir,
        {
            "md_wall_seconds": md_seconds,
            "model_and_simulator_setup_seconds": internal_timing[
                "model_and_simulator_setup_seconds"
            ],
            "model_warmup_seconds": internal_timing["model_warmup_seconds"],
            "simulation_seconds": internal_timing["simulation_seconds"],
            "seconds_per_md_step": internal_timing["seconds_per_step"],
            "spectrum_wall_seconds": spectrum_seconds,
            "spectrum_analysis_seconds": spectrum_analysis_seconds,
            "total_wall_seconds": md_seconds + spectrum_seconds,
            "rdkit_conformer_seconds": rdkit_conformer_seconds,
            "from_2d_model_warm_seconds": (
                rdkit_conformer_seconds
                + internal_timing["simulation_seconds"]
                + spectrum_analysis_seconds
            ),
            "trajectory_qc_pass": qc["qc_pass"],
            "trajectory_temperature_median_k": qc["temperature_median_k"],
            "trajectory_temperature_max_k": qc["temperature_max_k"],
            "trajectory_max_bond_stretch_ratio": qc[
                "maximum_bond_stretch_ratio"
            ],
            "trajectory_final_aligned_rmsd_A": qc["final_aligned_rmsd_A"],
            "rdkit_force_field": geometry["force_field"],
            "rdkit_force_field_converged": geometry["force_field_converged"],
            "energy_forces_checkpoint": args.energy_forces_ckpt,
            "dipole_checkpoint": args.dipole_ckpt,
            "mace_model": (
                args.mace_model
                if args.backend == "mace-off23-qme14s-dipole" else None
            ),
            "mace_default_dtype": (
                args.mace_default_dtype
                if args.backend == "mace-off23-qme14s-dipole" else None
            ),
            "md_engine": "SchNetPack VelocityVerlet + NHC",
            "spectrum_engine": "SchNetPack IRSpectrum autocorrelation + FFT",
            "n_steps": args.n_steps,
            "skip_initial": args.skip_initial,
            "temperature_k": args.temperature,
            "time_step_fs": args.time_step,
            "device": args.device,
            "mlmd_backend": args.backend,
            "run_contract": requested_run_contract(row, args),
        },
    )
    (run_dir / "FAILED.txt").unlink(missing_ok=True)
    return result


def pending_run_state(run_dir: Path, active_age_seconds: float = 300.0) -> dict:
    """Classify an unfinished sample from bounded log/artifact inspection.

    Scheduler workers may run on another host, so process-table inspection is
    neither portable nor reliable.  Tqdm writes the current MD step to
    ``md.log`` and updates its mtime continuously; reading only its tail gives
    a cheap shared-filesystem heartbeat without touching an open HDF5 file.
    """
    md_log = run_dir / "md.log"
    spectrum_log = run_dir / "spectrum.log"
    artifacts = [
        md_log,
        run_dir / "simulation.hdf5",
        run_dir / "md_timing.json",
        spectrum_log,
        run_dir / "ir.npz",
    ]
    existing = [path for path in artifacts if path.exists()]
    if not existing:
        return {
            "status": "not_started",
            "md_step": None,
            "md_total_steps": None,
            "md_progress_fraction": None,
            "heartbeat_age_seconds": None,
        }

    newest_mtime = max(path.stat().st_mtime for path in existing)
    heartbeat_age = max(0.0, time.time() - newest_mtime)
    md_step = None
    md_total = None
    if md_log.is_file():
        tail_bytes = 262_144
        with md_log.open("rb") as handle:
            handle.seek(max(0, md_log.stat().st_size - tail_bytes))
            tail = handle.read().decode("utf-8", errors="ignore")
        for line in reversed(tail.replace("\r", "\n").splitlines()):
            match = re.search(r"\|\s*(\d+)\s*/\s*(\d+)\s*\[", line)
            if match:
                md_step, md_total = map(int, match.groups())
                break

    active = heartbeat_age <= active_age_seconds
    return {
        "status": "active" if active else "incomplete",
        "md_step": md_step,
        "md_total_steps": md_total,
        "md_progress_fraction": (
            md_step / md_total if md_step is not None and md_total else None
        ),
        "heartbeat_age_seconds": heartbeat_age,
    }


def collect(
    rows: list[dict], benchmark_dir: Path, expected_backend: str | None = None,
) -> list[dict]:
    completed = []
    failures = []
    pending = []
    for row in rows:
        run_dir = benchmark_dir / "runs" / row["sample_id"]
        path = run_dir / "metrics.json"
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            actual_backend = result.get("mlmd_backend")
            if (
                expected_backend is not None
                and actual_backend is not None
                and actual_backend != expected_backend
            ):
                raise ValueError(
                    f"{path} belongs to backend={actual_backend!r}, expected "
                    f"{expected_backend!r}; use a backend-specific directory"
                )
            completed.append(result)
            continue
        failed_path = run_dir / "FAILED.txt"
        if failed_path.is_file():
            failures.append({
                "panel_index": row["panel_index"],
                "sample_id": row["sample_id"],
                "error": failed_path.read_text(encoding="utf-8").strip(),
            })
        else:
            pending.append({
                "panel_index": row["panel_index"],
                "sample_id": row["sample_id"],
                **pending_run_state(run_dir),
            })
    if completed:
        fields = list(completed[0])
        with (benchmark_dir / "summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(completed)
    ai2md = np.asarray([row["ai2md_exp_cosine"] for row in completed], dtype=float)
    dft = np.asarray([row["dft_exp_cosine"] for row in completed], dtype=float)
    report = {
        "completed": len(completed),
        "failed": len(failures),
        "pending": len(pending),
        "active": sum(row["status"] == "active" for row in pending),
        "incomplete": sum(row["status"] == "incomplete" for row in pending),
        "not_started": sum(row["status"] == "not_started" for row in pending),
        "requested": len(rows),
        "expected_backend": expected_backend,
        "observed_backends": sorted({
            str(row.get("mlmd_backend", "unknown")) for row in completed
        }),
        "trajectory_qc_passed": int(sum(
            bool(row.get("trajectory_qc_pass", False)) for row in completed
        )),
        "ai2md_exp_cosine_mean": (
            float(np.nanmean(ai2md)) if len(ai2md) else None
        ),
        "dft_exp_cosine_mean": float(np.nanmean(dft)) if len(dft) else None,
        "mean_total_wall_seconds": (
            float(np.mean([row["total_wall_seconds"] for row in completed]))
            if completed else None
        ),
        "mean_model_warm_simulation_seconds": (
            float(np.mean([row["simulation_seconds"] for row in completed]))
            if completed else None
        ),
        "mean_from_2d_model_warm_seconds": (
            float(np.mean([
                row["from_2d_model_warm_seconds"] for row in completed
            ])) if completed else None
        ),
        "timing_scope": (
            "from_2d_model_warm_seconds = RDKit ETKDG/MMFF + model-warm "
            "SchNetPack MD + internal spectrum analysis; total_wall_seconds additionally "
            "includes checkpoint and Python startup but excludes RDKit"
        ),
        "failures": failures,
        "pending_samples": pending,
    }
    (benchmark_dir / "run_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return completed


def main() -> None:
    args = parse_args()
    resolve_backend_defaults(args)
    if args.backend == "mace-off23-qme14s-dipole":
        # e3nn 0.4.4 and the official MACE-OFF23 serialized model predate
        # PyTorch 2.6's weights_only=True default. Both artifacts are pinned,
        # trusted dependencies of this benchmark. Scope the compatibility
        # switch to this process; the spawned MD worker inherits it.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    rows = read_manifest(args.benchmark_dir / "manifest.csv")
    if args.collect_only:
        collect(rows, args.benchmark_dir, args.backend)
        return
    validate_checkpoints(args)
    if args.n_steps <= 0 or not 0 <= args.skip_initial < args.n_steps:
        raise ValueError("require 0 <= skip-initial < n-steps")
    if args.resolution > args.n_steps - args.skip_initial:
        raise ValueError("resolution cannot exceed the analysed trajectory length")
    if args.num_conformers < 1 or args.rdkit_max_iters < 1:
        raise ValueError("RDKit conformer counts and iterations must be positive")
    if args.num_shards is not None and args.shard_index is None:
        raise ValueError("--num-shards requires --shard-index")
    if args.shard_index is not None:
        if args.num_shards is None or args.num_shards <= 0:
            raise ValueError("--shard-index requires positive --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            raise ValueError("require 0 <= shard-index < num-shards")
        selected = rows[args.shard_index::args.num_shards]
        if not selected:
            raise ValueError(
                f"shard {args.shard_index}/{args.num_shards} is empty"
            )
        print(
            f"[shard {args.shard_index}/{args.num_shards}] panel indices="
            f"{[row['panel_index'] for row in selected]}"
        )
    elif args.all:
        selected = rows
    elif args.ordinal:
        invalid = sorted({value for value in args.ordinal
                          if value < 0 or value >= len(rows)})
        if invalid:
            raise IndexError(f"manifest ordinals not found: {invalid}")
        selected = [rows[ordinal] for ordinal in args.ordinal]
    elif args.index:
        lookup = {row["panel_index"]: row for row in rows}
        missing = sorted(set(args.index) - set(lookup))
        if missing:
            raise IndexError(f"panel indices not found: {missing}")
        selected = [lookup[index] for index in args.index]
    else:
        raise ValueError("select --all, --ordinal, or one or more --index values")
    failed_samples = []
    for row in selected:
        try:
            run_sample(row, args)
        except Exception as error:
            failed = args.benchmark_dir / "runs" / row["sample_id"] / "FAILED.txt"
            failed.parent.mkdir(parents=True, exist_ok=True)
            failed.write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            print(f"[{row['sample_id']}] FAILED: {type(error).__name__}: {error}")
            failed_samples.append(row["sample_id"])
            if len(selected) == 1:
                raise
    if not args.dry_run and not args.defer_collect:
        collect(rows, args.benchmark_dir, args.backend)
    if failed_samples:
        raise RuntimeError(
            f"{len(failed_samples)} selected sample(s) failed after the other "
            f"samples were allowed to finish: {failed_samples}"
        )


if __name__ == "__main__":
    main()
