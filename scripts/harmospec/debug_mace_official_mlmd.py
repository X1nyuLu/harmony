#!/usr/bin/env python3
"""Debug gas-phase MLMD IR with official MACE-family ASE interfaces.

This deliberately bypasses HARMONY's SchNetPack/DetaNet compatibility layer.
It follows the public MACE examples as closely as possible while remaining a
non-Hessian spectroscopy calculation:

1. construct the same deterministic RDKit conformer used by the benchmark;
2. attach either MACE-OFF23 or the released MACE4IR energy/force model;
3. relax with ASE BFGS (the MACE-MDP tutorial uses fmax=0.002 eV/A);
4. initialize Maxwell-Boltzmann velocities and equilibrate with ASE Langevin;
5. propagate either the historical NVE diagnostic or the published MACE4IR
   Langevin production trajectory;
6. evaluate the saved trajectory in batches with the paired response model and
   verify one frame against the official ``MACECalculator`` interface;
7. Fourier transform the dipole-velocity autocorrelation with SchNetPack's
   maintained ``IRSpectrum`` analysis.

No Hessian, normal modes, DetaNet model, custom SchNetPack calculator, or
HARMONY model participates in this diagnostic.  It is intentionally a
separate output path so historical trajectories are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MACE_PREFIX = PROJECT_ROOT / ".venv-mace"
MACE_PYTHON = MACE_PREFIX / "bin" / "python"


def _reexec_in_mace_environment() -> None:
    if Path(sys.prefix).resolve() == MACE_PREFIX.resolve():
        return
    if not MACE_PYTHON.is_file():
        raise RuntimeError(
            "Official MACE debug requires .venv-mace. Run "
            "`bash scripts/harmospec/install_mace_md_env.sh` first."
        )
    environment = os.environ.copy()
    environment["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    environment.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))
    os.execve(
        str(MACE_PYTHON),
        [str(MACE_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
        environment,
    )


_reexec_in_mace_environment()

import numpy as np
import torch
import matplotlib.pyplot as plt
from ase import Atoms, units
from ase.constraints import FixCom
from ase.data import covalent_radii
from ase.io import Trajectory, write
from ase.md import Langevin
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, force_temperature
from ase.optimize import BFGS
from scipy.spatial.distance import cosine as cosine_distance

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.harmospec.prepare_gas_ir_ai2md import rdkit_optimized_structure

DEFAULT_BENCHMARK = PROJECT_ROOT / "md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark"
DEFAULT_OUTPUT = PROJECT_ROOT / "md_runs/gas_ir_mace_official_ase_debug"
DEFAULT_MACE4IR_OUTPUT = PROJECT_ROOT / "md_runs/gas_ir_mace4ir_ase_debug"
DEFAULT_MACE_OFF = PROJECT_ROOT / "checkpoints/external/mace/MACE-OFF23_medium.model"
DEFAULT_MACE_MDP = PROJECT_ROOT / "checkpoints/external/mace/MACE-MDP.model"
DEFAULT_MACE4IR_EF = (
    PROJECT_ROOT / "checkpoints/external/mace4ir/model_1_stagetwo_MLIP.model"
)
DEFAULT_MACE4IR_DIPOLE = (
    PROJECT_ROOT / "checkpoints/external/mace4ir/model_1_dipole.model"
)
MACE4IR_EF_SHA256 = (
    "49eafe17ffac3ffe1ee1656909692699d8d684088a178725e1e07dcd8f322695"
)
MACE4IR_DIPOLE_SHA256 = (
    "886b841c93d3b6d74e3a9fd20b82b39855a30ceda71939a8e63f62a754be371f"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Official-interface, non-Hessian MACE MLMD IR diagnostic"
    )
    parser.add_argument(
        "--model-family",
        choices=("mace-off23-mdp", "mace4ir"),
        default="mace-off23-mdp",
        help=(
            "Paired potential/response contract. mace4ir uses the official "
            "QCML-trained MACE4IR energy-force and dipole checkpoints."
        ),
    )
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--ordinal", type=int, default=0)
    parser.add_argument(
        "--ef-model", "--mace-off-model", dest="ef_model", type=Path,
        default=None,
        help="Energy/force checkpoint (legacy alias: --mace-off-model)",
    )
    parser.add_argument(
        "--dipole-model", "--mace-mdp-model", dest="dipole_model", type=Path,
        default=None,
        help="Dipole checkpoint (legacy alias: --mace-mdp-model)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--optimization-dtype", choices=("float32", "float64"),
        default="float64",
        help="Official MACE recommendation for geometry optimization",
    )
    parser.add_argument(
        "--md-dtype", choices=("float32", "float64"), default=None,
        help="Potential precision; family-specific checkpoint default if omitted",
    )
    parser.add_argument(
        "--response-dtype", choices=("float32", "float64"), default=None,
        help="Dipole precision; family-specific checkpoint default if omitted",
    )
    parser.add_argument(
        "--opt-fmax", type=float, default=None,
        help="BFGS force threshold; defaults to 0.001 for MACE4IR",
    )
    parser.add_argument("--opt-steps", type=int, default=5000)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--time-step", type=float, default=0.5, help="fs")
    parser.add_argument(
        "--friction", type=float, default=None,
        help="Langevin friction; defaults to 0.01 for MACE4IR and 0.001 otherwise",
    )
    parser.add_argument(
        "--equilibration-steps", type=int, default=2000,
        help="Langevin thermalization steps before production",
    )
    parser.add_argument(
        "--n-steps", type=int, default=8000,
        help="Production steps used for the spectrum",
    )
    parser.add_argument(
        "--production-ensemble", choices=("nve", "langevin"), default=None,
        help=(
            "Production dynamics. Defaults to nve for the historical "
            "OFF23+MDP diagnostic and langevin for the published MACE4IR path."
        ),
    )
    parser.add_argument(
        "--skip-initial", type=int, default=0,
        help="Optional additional frames discarded from the production trajectory",
    )
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--response-batch-size", type=int, default=256)
    parser.add_argument("--response-graph-chunk-size", type=int, default=2048)
    parser.add_argument(
        "--response-parity-tol", type=float, default=5e-4,
        help="Maximum e Angstrom error for interface and E(3) response checks",
    )
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--num-conformers", type=int, default=8)
    parser.add_argument("--etkdg-prune-rms", type=float, default=0.25)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--timing-only", action="store_true",
                        help="Measure the unchanged pipeline; record response QC failures without aborting timing.")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest_row(path: Path, ordinal: int) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not 0 <= ordinal < len(rows):
        raise IndexError(f"ordinal {ordinal} outside [0, {len(rows)})")
    row = rows[ordinal]
    for key in ("panel_index", "record_index", "heavy_atom_count", "total_atom_count"):
        row[key] = int(row[key])
    row["population_weight"] = float(row.get("population_weight", 1.0))
    return row


def initial_bonds(atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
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


def normalized_cosine(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    valid = mask & np.isfinite(prediction) & np.isfinite(target)
    prediction = np.clip(prediction[valid], 0.0, None)
    target = np.clip(target[valid], 0.0, None)
    if prediction.size < 2 or prediction.std() <= 1e-12 or target.std() <= 1e-12:
        return float("nan")
    prediction = (prediction - prediction.min()) / max(
        prediction.max() - prediction.min(), 1e-12
    )
    target = (target - target.min()) / max(target.max() - target.min(), 1e-12)
    return float(1.0 - cosine_distance(prediction, target))


class DipoleTrajectory:
    """Minimal input contract for SchNetPack IRSpectrum."""

    def __init__(self, dipoles: np.ndarray, time_step_fs: float):
        from schnetpack import units as spk_units

        self.dipoles = dipoles
        self.time_step = time_step_fs * spk_units.fs

    def get_property(self, _name, _atomistic, mol_idx=0):
        del mol_idx
        return self.dipoles


def compute_ir(
    dipoles: np.ndarray,
    time_step_fs: float,
    skip_initial: int,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    from schnetpack.md.data import IRSpectrum

    if not 0 <= skip_initial < len(dipoles) - 4:
        raise ValueError("skip-initial leaves too few dipole frames")
    available = len(dipoles) - skip_initial - 2
    if resolution > available:
        raise ValueError(
            f"resolution={resolution} exceeds usable post-skip lags={available}"
        )
    data = DipoleTrajectory(dipoles[skip_initial:], time_step_fs)
    spectrum = IRSpectrum(data, resolution=resolution)
    spectrum.compute_spectrum(molecule_idx=0)
    frequency, intensity = spectrum.get_spectrum()
    return np.asarray(frequency, dtype=np.float64), np.asarray(intensity, dtype=np.float64)


def interpolate_spectrum(
    frequency: np.ndarray, intensity: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    frequency = frequency.reshape(-1)
    intensity = intensity.squeeze()
    if intensity.ndim != 1:
        intensity = intensity.reshape(intensity.shape[0], -1).sum(axis=-1)
    valid = np.isfinite(frequency) & np.isfinite(intensity)
    frequency = frequency[valid]
    intensity = np.clip(intensity[valid], 0.0, None)
    order = np.argsort(frequency)
    frequency, intensity = frequency[order], intensity[order]
    frequency, unique = np.unique(frequency, return_index=True)
    intensity = intensity[unique]
    return np.interp(grid, frequency, intensity, left=0.0, right=0.0)


def main() -> None:
    args = parse_args()
    if args.model_family == "mace4ir":
        args.output_dir = args.output_dir or DEFAULT_MACE4IR_OUTPUT
        args.ef_model = args.ef_model or DEFAULT_MACE4IR_EF
        args.dipole_model = args.dipole_model or DEFAULT_MACE4IR_DIPOLE
        args.production_ensemble = args.production_ensemble or "langevin"
        args.md_dtype = args.md_dtype or "float64"
        args.response_dtype = args.response_dtype or "float32"
        args.friction = 0.01 if args.friction is None else args.friction
        args.opt_fmax = 0.001 if args.opt_fmax is None else args.opt_fmax
    else:
        args.output_dir = args.output_dir or DEFAULT_OUTPUT
        args.ef_model = args.ef_model or DEFAULT_MACE_OFF
        args.dipole_model = args.dipole_model or DEFAULT_MACE_MDP
        args.production_ensemble = args.production_ensemble or "nve"
        args.md_dtype = args.md_dtype or "float32"
        args.response_dtype = args.response_dtype or "float64"
        args.friction = 0.001 if args.friction is None else args.friction
        args.opt_fmax = 0.002 if args.opt_fmax is None else args.opt_fmax
    args.benchmark_dir = args.benchmark_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.ef_model = args.ef_model.resolve()
    args.dipole_model = args.dipole_model.resolve()
    for path in (args.ef_model, args.dipole_model):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.model_family == "mace4ir":
        observed = {
            "energy_force": sha256(args.ef_model),
            "dipole": sha256(args.dipole_model),
        }
        expected = {
            "energy_force": MACE4IR_EF_SHA256,
            "dipole": MACE4IR_DIPOLE_SHA256,
        }
        if observed != expected:
            raise RuntimeError(
                f"MACE4IR checkpoint integrity failure: {observed}; "
                f"expected {expected}"
            )
        print(f"[preflight] official MACE4IR checkpoints verified: {observed}")
    if args.equilibration_steps < 0:
        raise ValueError("equilibration-steps must be non-negative")
    if args.n_steps <= 4 or not 0 <= args.skip_initial < args.n_steps - 4:
        raise ValueError("require n-steps > 4 and 0 <= skip-initial < n-steps-4")
    if args.response_batch_size <= 0 or args.response_graph_chunk_size <= 0:
        raise ValueError("response batch and graph chunk sizes must be positive")
    if args.response_parity_tol <= 0:
        raise ValueError("response-parity-tol must be positive")

    row = read_manifest_row(args.benchmark_dir / "manifest.csv", args.ordinal)
    sample_dir = args.output_dir / row["sample_id"]
    if sample_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{sample_dir} exists; pass --overwrite")
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True)

    np.random.seed(args.seed + row["panel_index"])
    torch.manual_seed(args.seed + row["panel_index"])
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed + row["panel_index"])

    from mace.calculators import mace_off
    from mace.calculators.mace import MACECalculator

    def make_ef_calculator(dtype: str):
        if args.model_family == "mace4ir":
            return MACECalculator(
                model_paths=str(args.ef_model),
                model_type="MACE",
                device=args.device,
                default_dtype=dtype,
            )
        return mace_off(
            model=str(args.ef_model),
            default_dtype=dtype,
            device=args.device,
        )

    geometry_args = SimpleNamespace(
        seed=args.seed,
        num_conformers=args.num_conformers,
        etkdg_prune_rms=args.etkdg_prune_rms,
        rdkit_max_iters=args.rdkit_max_iters,
    )
    geometry_started = time.perf_counter()
    geometry = rdkit_optimized_structure(row["canonical_smiles"], geometry_args)
    atoms = Atoms(
        numbers=geometry["atomic_numbers"],
        positions=geometry["coordinates"],
        pbc=False,
    )
    rdkit_seconds = time.perf_counter() - geometry_started
    stage_times = {"rdkit_conformer": rdkit_seconds}

    def save_stage_time(name, seconds):
        stage_times[name] = seconds
        destination = sample_dir / "stage_timing.json"
        temporary = sample_dir / "stage_timing.json.tmp"
        temporary.write_text(json.dumps({"sample_id": row["sample_id"],
                                        "timing_only": args.timing_only,
                                        "timing_seconds": stage_times}, indent=2))
        temporary.replace(destination)

    save_stage_time("rdkit_conformer", rdkit_seconds)
    write(sample_dir / "rdkit_optimized.xyz", atoms)

    setup_started = time.perf_counter()
    optimization_calc = make_ef_calculator(args.optimization_dtype)
    setup_seconds = time.perf_counter() - setup_started
    save_stage_time("model_setup", setup_seconds)

    atoms.calc = optimization_calc
    initial_energy = float(atoms.get_potential_energy())
    initial_fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(args.device))

    optimization_started = time.perf_counter()
    optimizer = BFGS(
        atoms,
        logfile=str(sample_dir / "optimization.log"),
        trajectory=str(sample_dir / "optimization.traj"),
    )
    converged = bool(optimizer.run(fmax=args.opt_fmax, steps=args.opt_steps))
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(args.device))
    optimization_seconds = time.perf_counter() - optimization_started
    save_stage_time("mace_bfgs", optimization_seconds)
    final_energy = float(atoms.get_potential_energy())
    final_fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    write(sample_dir / "mace_optimized.xyz", atoms)
    if not converged or final_fmax > args.opt_fmax * 1.01:
        raise RuntimeError(
            f"MACE BFGS did not reach fmax={args.opt_fmax}: final={final_fmax}"
        )

    # Rebuild the ASE calculator after relaxation so optimization and MD may
    # follow their model-family precision contracts independently. MACE4IR's
    # released EF checkpoint is float64; OFF23 is normally propagated in
    # float32.
    atoms.calc = None
    del optimization_calc
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    md_calc = make_ef_calculator(args.md_dtype)
    atoms.calc = md_calc

    pairs, optimized_bond_lengths = initial_bonds(atoms)
    seed = args.seed + row["panel_index"]
    rng = np.random.default_rng(seed)
    # ASE 3.28 deprecates Langevin(fixcm=True) for small systems because its
    # stochastic rescaling does not exactly sample NVT.  Its documented
    # replacement is a normal FixCom constraint with fixcm=False.
    atoms.set_constraint(FixCom())
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature, rng=rng)

    equilibration_started = time.perf_counter()
    if args.equilibration_steps:
        equilibration = Langevin(
            atoms,
            args.time_step * units.fs,
            temperature_K=args.temperature,
            friction=args.friction,
            fixcm=False,
            rng=rng,
            logfile=str(sample_dir / "nvt_equilibration.log"),
            loginterval=100,
        )
        equilibration.run(args.equilibration_steps)
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(args.device))
    equilibration_seconds = time.perf_counter() - equilibration_started
    save_stage_time("ase_langevin_equilibration", equilibration_seconds)
    nvt_endpoint_temperature = float(atoms.get_temperature())
    write(sample_dir / "mace_equilibrated.xyz", atoms)
    if args.production_ensemble == "nve":
        # Starting NVE from an arbitrary small-system NVT fluctuation changes
        # the conserved total energy substantially. Preserve coordinates but
        # normalize kinetic energy once at the ensemble transition.
        force_temperature(atoms, args.temperature, unit="K")
        production_initial_temperature = float(atoms.get_temperature())
        write(sample_dir / "mace_nve_initialized.xyz", atoms)
        trajectory_name = "ase_nve_production.traj"
        production_log = "nve_production.log"
    else:
        # Published MACE4IR ML-MD keeps a Langevin thermostat during the
        # production trajectory; no one-off temperature rescaling is applied.
        production_initial_temperature = nvt_endpoint_temperature
        trajectory_name = "ase_langevin_production.traj"
        production_log = "langevin_production.log"

    positions, velocities = [], []
    potential_energies, kinetic_energies, temperatures = [], [], []
    trajectory = Trajectory(str(sample_dir / trajectory_name), "w", atoms)
    if args.production_ensemble == "nve":
        dynamics = VelocityVerlet(
            atoms,
            args.time_step * units.fs,
            logfile=str(sample_dir / production_log),
            loginterval=100,
        )
    else:
        dynamics = Langevin(
            atoms,
            args.time_step * units.fs,
            temperature_K=args.temperature,
            friction=args.friction,
            fixcm=False,
            rng=rng,
            logfile=str(sample_dir / production_log),
            loginterval=100,
        )

    def record() -> None:
        trajectory.write(atoms)
        positions.append(atoms.get_positions().copy())
        velocities.append(atoms.get_velocities().copy())
        potential_energies.append(float(atoms.get_potential_energy()))
        kinetic_energies.append(float(atoms.get_kinetic_energy()))
        temperatures.append(float(atoms.get_temperature()))

    dynamics.attach(record, interval=1)
    production_started = time.perf_counter()
    dynamics.run(args.n_steps)
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(args.device))
    production_seconds = time.perf_counter() - production_started
    save_stage_time("ase_production", production_seconds)
    trajectory.close()

    positions = np.asarray(positions, dtype=np.float64)
    velocities = np.asarray(velocities, dtype=np.float64)
    potential_energies = np.asarray(potential_energies, dtype=np.float64)
    kinetic_energies = np.asarray(kinetic_energies, dtype=np.float64)
    temperatures = np.asarray(temperatures, dtype=np.float64)
    np.savez_compressed(
        sample_dir / f"ase_{args.production_ensemble}_trajectory.npz",
        atomic_numbers=np.asarray(atoms.numbers, dtype=np.int64),
        positions_A=positions.astype(np.float32),
        velocities_A_per_ase_time=velocities.astype(np.float32),
        potential_energy_eV=potential_energies.astype(np.float32),
        kinetic_energy_eV=kinetic_energies.astype(np.float32),
        temperature_K=temperatures.astype(np.float32),
        time_step_fs=np.asarray(args.time_step),
    )

    # The official MACE developers recommend evaluating response properties
    # after trajectory generation with a batched configuration evaluator.  The
    # raw-model path below implements that contract and is parity-checked on
    # one frame against the public ASE MACECalculator interface.
    atoms.calc = None
    del md_calc
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    from scripts.harmospec.recompute_mace_mdp_ir import (
        load_model as load_response_model,
        predict_observables,
    )

    response_model, z_table, response_dtype = load_response_model(
        args.dipole_model, args.device, args.response_dtype
    )
    dipoles, polarizabilities, dipole_seconds = predict_observables(
        response_model,
        z_table,
        response_dtype,
        positions,
        np.asarray(atoms.numbers, dtype=np.int64),
        args.device,
        args.response_batch_size,
        args.response_graph_chunk_size,
        require_polarizability=args.model_family != "mace4ir",
    )
    dipoles = np.asarray(dipoles, dtype=np.float64).reshape(len(positions), 3)
    if polarizabilities is not None:
        polarizabilities = np.asarray(polarizabilities, dtype=np.float64)

    from mace.calculators.mace import MACECalculator

    official_response = MACECalculator(
        model_paths=str(args.dipole_model),
        model_type=(
            "DipoleMACE" if args.model_family == "mace4ir"
            else "DipolePolarizabilityMACE"
        ),
        device=args.device,
        default_dtype=args.response_dtype,
    )
    probe = Atoms(numbers=atoms.numbers, positions=positions[0], pbc=False)
    official_first_dipole = np.asarray(
        official_response.get_property("dipole", probe), dtype=np.float64
    ).reshape(3)
    response_interface_max_abs_delta = float(
        np.max(np.abs(official_first_dipole - dipoles[0]))
    )

    translated_probe = probe.copy()
    translated_probe.positions += np.asarray([1.25, -0.75, 0.50])
    translated_dipole = np.asarray(
        official_response.get_property("dipole", translated_probe),
        dtype=np.float64,
    ).reshape(3)
    translation_invariance_max_abs_delta = float(
        np.max(np.abs(translated_dipole - official_first_dipole))
    )

    angle_z, angle_y = np.deg2rad(37.0), np.deg2rad(-23.0)
    rotation_z = np.asarray([
        [np.cos(angle_z), -np.sin(angle_z), 0.0],
        [np.sin(angle_z), np.cos(angle_z), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotation_y = np.asarray([
        [np.cos(angle_y), 0.0, np.sin(angle_y)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle_y), 0.0, np.cos(angle_y)],
    ])
    rotation = rotation_z @ rotation_y
    rotated_probe = probe.copy()
    rotated_probe.positions = probe.positions @ rotation.T
    rotated_dipole = np.asarray(
        official_response.get_property("dipole", rotated_probe),
        dtype=np.float64,
    ).reshape(3)
    expected_rotated_dipole = official_first_dipole @ rotation.T
    rotation_equivariance_max_abs_delta = float(
        np.max(np.abs(rotated_dipole - expected_rotated_dipole))
    )
    response_check_errors = {
        "batch_vs_calculator": response_interface_max_abs_delta,
        "translation_invariance": translation_invariance_max_abs_delta,
        "rotation_equivariance": rotation_equivariance_max_abs_delta,
    }
    failed_response_checks = {
        name: value for name, value in response_check_errors.items()
        if value > args.response_parity_tol
    }
    save_stage_time("mace_response_dipoles", dipole_seconds)
    if failed_response_checks and not args.timing_only:
        raise RuntimeError(
            "MACE response parity/equivariance check failed: "
            f"{failed_response_checks}; tolerance={args.response_parity_tol}"
        )
    del official_response, response_model
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    spectrum_started = time.perf_counter()
    frequency, intensity = compute_ir(
        dipoles, args.time_step, args.skip_initial, args.resolution
    )
    spectrum_seconds = time.perf_counter() - spectrum_started
    save_stage_time("spectrum_analysis", spectrum_seconds)
    if args.timing_only:
        save_stage_time("model_warm_total_from_2d", sum(
            stage_times[k] for k in (
                "rdkit_conformer", "mace_bfgs", "ase_langevin_equilibration",
                "ase_production", "mace_response_dipoles", "spectrum_analysis")))
        payload = {"sample_id": row["sample_id"], "timing_only": True,
                   "timing_seconds": stage_times,
                   "response_checks_passed": not bool(failed_response_checks),
                   "response_check_errors": response_check_errors,
                   "arguments": {k: str(v) if isinstance(v, Path) else v
                                 for k, v in vars(args).items()}}
        (sample_dir / "timing_complete.json").write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2))
        return

    reference = np.load(row["reference_path"])
    grid = np.asarray(reference["frequency_cm1"], dtype=np.float64)
    target = np.asarray(reference["experimental_ir"], dtype=np.float64)
    dft = np.asarray(reference["harmonic_dft_ir"], dtype=np.float64)
    mask = np.asarray(reference["mask"], dtype=bool)
    predicted = interpolate_spectrum(frequency, intensity, grid)
    spectrum_payload = {
        "frequency_raw_cm1": frequency.astype(np.float32),
        "intensity_raw": intensity.astype(np.float32),
        "frequency_cm1": grid.astype(np.float32),
        "mace_mlmd_ir": predicted.astype(np.float32),
        "experimental_ir": target.astype(np.float32),
        "harmonic_dft_ir": dft.astype(np.float32),
        "valid_mask": mask,
        "dipole_eA": dipoles.astype(np.float32),
    }
    if polarizabilities is not None:
        spectrum_payload["polarizability_eA2_per_V"] = (
            polarizabilities.astype(np.float32)
        )
    np.savez_compressed(
        sample_dir / "official_mace_mlmd_ir.npz", **spectrum_payload
    )

    def unit_height(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64).copy()
        values[~np.isfinite(values)] = 0.0
        values = np.clip(values, 0.0, None)
        return values / max(float(values.max()), 1e-12)

    figure, axis = plt.subplots(figsize=(10, 4.5), dpi=200)
    axis.plot(grid, unit_height(target), color="0.15", linewidth=1.8,
              label="Experiment")
    axis.plot(grid, unit_height(dft), color="#1976D2", linewidth=1.4,
              linestyle=(0, (5, 3)), label="Harmonic DFT")
    method_label = (
        "MACE4IR ML-MD" if args.model_family == "mace4ir"
        else "MACE-OFF23 MD + MACE-MDP"
    )
    axis.plot(grid, unit_height(predicted), color="#D62728", linewidth=1.8,
              label=method_label)
    axis.set_xlim(float(grid.min()), float(grid.max()))
    axis.set_ylim(0.0, 1.05)
    axis.set_xlabel(r"Wavenumber (cm$^{-1}$)")
    axis.set_ylabel("Normalized intensity")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=3, loc="upper center")
    figure.tight_layout()
    figure.savefig(sample_dir / "spectrum_comparison.png", bbox_inches="tight")
    plt.close(figure)

    maximum_bond_stretch = 1.0
    if len(pairs):
        lengths = np.linalg.norm(
            positions[:, pairs[:, 0], :] - positions[:, pairs[:, 1], :], axis=-1
        )
        maximum_bond_stretch = float(
            np.max(lengths / optimized_bond_lengths[None, :])
        )
    dipole_step = np.linalg.norm(np.diff(dipoles, axis=0), axis=1)
    total_energies = potential_energies + kinetic_energies
    production_duration_ps = args.n_steps * args.time_step / 1000.0
    if args.production_ensemble == "nve":
        energy_drift_eV_per_atom = float(
            (total_energies[-1] - total_energies[0]) / len(atoms)
        )
        energy_drift_eV_per_atom_ps = float(
            energy_drift_eV_per_atom / max(production_duration_ps, 1e-12)
        )
    else:
        energy_drift_eV_per_atom = None
        energy_drift_eV_per_atom_ps = None
    response_model_type = (
        "DipoleMACE" if args.model_family == "mace4ir"
        else "DipolePolarizabilityMACE"
    )
    result = {
        "version": "official-mace-family-mlmd-ir-v4",
        "model_family": args.model_family,
        "sample_id": row["sample_id"],
        "ordinal": args.ordinal,
        "canonical_smiles": row["canonical_smiles"],
        "heavy_atom_count": row["heavy_atom_count"],
        "total_atom_count": row["total_atom_count"],
        "trajectory_engine": (
            "ASE Langevin equilibration + "
            + (
                "VelocityVerlet NVE"
                if args.production_ensemble == "nve"
                else "Langevin production"
            )
        ),
        "production_ensemble": args.production_ensemble,
        "potential": (
            "official MACE4IR QCML energy/force model"
            if args.model_family == "mace4ir"
            else "official MACE-OFF23 medium"
        ),
        "response_model": (
            "official MACE4IR QCML dipole model"
            if args.model_family == "mace4ir"
            else "official MACE-MDP dipole/polarizability model"
        ),
        "response_model_type": response_model_type,
        "uses_hessian": False,
        "energy_force_model": str(args.ef_model),
        "energy_force_sha256": sha256(args.ef_model),
        "dipole_model": str(args.dipole_model),
        "dipole_sha256": sha256(args.dipole_model),
        "optimization_dtype": args.optimization_dtype,
        "md_dtype": args.md_dtype,
        "response_dtype": args.response_dtype,
        "device": args.device,
        "rdkit_force_field": geometry["force_field"],
        "rdkit_force_field_converged": geometry["force_field_converged"],
        "optimization_converged": converged,
        "optimization_steps": int(optimizer.nsteps),
        "optimization_fmax_target_eV_A": args.opt_fmax,
        "initial_fmax_eV_A": initial_fmax,
        "final_fmax_eV_A": final_fmax,
        "initial_potential_energy_eV": initial_energy,
        "final_potential_energy_eV": final_energy,
        "temperature_target_K": args.temperature,
        "equilibration_steps": args.equilibration_steps,
        "nvt_endpoint_temperature_K": nvt_endpoint_temperature,
        "production_initial_temperature_K": production_initial_temperature,
        "nve_velocity_rescaling": (
            "ASE force_temperature once after NVT"
            if args.production_ensemble == "nve" else None
        ),
        "temperature_median_K": float(np.median(temperatures)),
        "temperature_p99_K": float(np.quantile(temperatures, 0.99)),
        "temperature_max_K": float(np.max(temperatures)),
        "time_step_fs": args.time_step,
        "langevin_friction_ase_inverse_time": args.friction,
        "n_steps": args.n_steps,
        "production_duration_ps": production_duration_ps,
        "recorded_frames": int(len(positions)),
        "skip_initial": args.skip_initial,
        "spectrum_resolution": args.resolution,
        "maximum_bond_stretch_ratio": maximum_bond_stretch,
        "nve_energy_drift_eV_per_atom": energy_drift_eV_per_atom,
        "nve_energy_drift_eV_per_atom_ps": energy_drift_eV_per_atom_ps,
        "dipole_finite": bool(np.isfinite(dipoles).all()),
        "dipole_step_median_eA": float(np.median(dipole_step)),
        "dipole_step_max_eA": float(np.max(dipole_step)),
        "response_interface_max_abs_delta_eA": response_interface_max_abs_delta,
        "dipole_translation_invariance_max_abs_delta_eA": (
            translation_invariance_max_abs_delta
        ),
        "dipole_rotation_equivariance_max_abs_delta_eA": (
            rotation_equivariance_max_abs_delta
        ),
        "response_batch_size": args.response_batch_size,
        "response_graph_chunk_size": args.response_graph_chunk_size,
        "response_parity_tolerance_eA": args.response_parity_tol,
        "response_checks_passed": True,
        "mace_mlmd_exp_cosine": normalized_cosine(predicted, target, mask),
        "dft_exp_cosine": normalized_cosine(dft, target, mask),
        "timing_seconds": {
            "rdkit_conformer": rdkit_seconds,
            "model_setup": setup_seconds,
            "mace_bfgs": optimization_seconds,
            "ase_langevin_equilibration": equilibration_seconds,
            "ase_production": production_seconds,
            "mace_response_dipoles": dipole_seconds,
            "spectrum_analysis": spectrum_seconds,
            "model_warm_total_from_2d": (
                rdkit_seconds + optimization_seconds + equilibration_seconds
                + production_seconds
                + dipole_seconds + spectrum_seconds
            ),
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "ase": importlib.metadata.version("ase"),
            "mace_torch": importlib.metadata.version("mace-torch"),
            "e3nn": importlib.metadata.version("e3nn"),
        },
        "reference_paths": {
            "manifest": str((args.benchmark_dir / "manifest.csv").resolve()),
            "spectrum": str(Path(row["reference_path"]).resolve()),
        },
    }
    (sample_dir / "diagnostics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
