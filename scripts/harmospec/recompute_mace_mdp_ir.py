#!/usr/bin/env python3
"""Re-evaluate saved MACE-OFF23 trajectories with the MACE-MDP dipole model.

The molecular trajectory is immutable input.  MACE-MDP is evaluated in batches
on every saved frame, after which the existing SchNetPack IR autocorrelation
and FFT convention is applied.  Outputs use distinct ``mace_mdp`` names and
never overwrite the QMe14S dipoles or spectra stored by the original run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MACE_PREFIX = PROJECT_ROOT / ".venv-mace"
MACE_PYTHON = MACE_PREFIX / "bin" / "python"
DEFAULT_MODEL = PROJECT_ROOT / "checkpoints/external/mace/MACE-MDP.model"


def _reexec_in_mace_environment() -> None:
    if Path(sys.prefix).resolve() == MACE_PREFIX.resolve():
        return
    if not MACE_PYTHON.is_file():
        raise RuntimeError(
            "MACE-MDP requires the isolated .venv-mace environment. Run "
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
from ase import Atoms
from scipy.spatial.distance import cosine as cosine_distance
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute IR spectra on saved trajectories with MACE-MDP"
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark"),
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--graph-chunk-size",
        type=int,
        default=2048,
        help="Frames converted to MACE graphs at once to bound CPU memory",
    )
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--ordinal", type=int, action="append",
        help="Zero-based manifest ordinal; may be repeated",
    )
    selection.add_argument("--shard-index", type=int)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--defer-collect", action="store_true")
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for ordinal, row in enumerate(rows):
        row["ordinal"] = ordinal
        for key in ("panel_index", "record_index", "heavy_atom_count", "total_atom_count"):
            row[key] = int(row[key])
        row["population_weight"] = float(row.get("population_weight", 1.0))
    return rows


def select_rows(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.num_shards is not None and args.shard_index is None:
        raise ValueError("--num-shards requires --shard-index")
    if args.shard_index is not None:
        if args.num_shards is None or args.num_shards <= 0:
            raise ValueError("--shard-index requires positive --num-shards")
        if not 0 <= args.shard_index < args.num_shards:
            raise ValueError("--shard-index must be in [0, num-shards)")
        return rows[args.shard_index::args.num_shards]
    if args.ordinal:
        requested = set(args.ordinal)
        missing = sorted(requested - set(range(len(rows))))
        if missing:
            raise IndexError(f"manifest ordinals out of range: {missing}")
        return [row for row in rows if row["ordinal"] in requested]
    if args.all or args.collect_only:
        return rows
    raise ValueError("select --all, one or more --ordinal, or --shard-index")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    from schnetpack.md.data import HDF5Loader

    loader = HDF5Loader(str(path), skip_initial=0, load_properties=False)
    positions = np.asarray(loader.get_positions(mol_idx=0), dtype=np.float64)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError(f"unexpected trajectory shape {positions.shape} in {path}")
    # SchNetPack stores positions in nm; MACE/ASE expect Angstrom.
    positions *= 10.0
    atomic_numbers = np.asarray(
        loader.get_property("_atomic_numbers", atomistic=True, mol_idx=0),
        dtype=np.int64,
    ).reshape(-1)
    time_step = float(loader.time_step)
    database = getattr(loader, "database", None)
    if database is not None:
        database.close()
    return positions, atomic_numbers, time_step


def load_model(path: Path, device: str, dtype: str):
    from mace.tools import utils

    if not path.is_file():
        raise FileNotFoundError(
            f"MACE-MDP checkpoint not found: {path}. Download the official model "
            "from https://raw.githubusercontent.com/Nilsgoe/MACE-MDP/main/models/"
            "MACE-MDP.model"
        )
    model = torch.load(path, map_location="cpu", weights_only=False)
    if model.__class__.__name__ != "AtomicDielectricMACE":
        raise TypeError(
            f"expected AtomicDielectricMACE, found {model.__class__.__name__}"
        )
    target_dtype = torch.float32 if dtype == "float32" else torch.float64
    model = model.to(device=device, dtype=target_dtype).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    return model, z_table, target_dtype


def predict_observables(
    model,
    z_table,
    model_dtype: torch.dtype,
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    device: str,
    batch_size: int,
    graph_chunk_size: int,
    require_polarizability: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    from mace import data
    from mace.tools import torch_geometric

    supported = {int(z) for z in model.atomic_numbers}
    unsupported = sorted(set(int(z) for z in atomic_numbers) - supported)
    if unsupported:
        raise ValueError(f"MACE response model does not support atomic numbers {unsupported}")
    heads = getattr(model, "heads", None)
    head_name = heads[0] if heads else "Default"
    cutoff = float(model.r_max)
    dipoles, polarizabilities = [], []
    saw_polarizability = None
    started = time.perf_counter()
    frame_bar = tqdm(total=len(positions), desc="MACE response frames", leave=False)
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(model_dtype)
    try:
        for chunk_start in range(0, len(positions), graph_chunk_size):
            chunk = positions[chunk_start:chunk_start + graph_chunk_size]
            graphs = []
            for coordinates in chunk:
                atoms = Atoms(numbers=atomic_numbers, positions=coordinates, pbc=False)
                atoms.info["charge"] = 0.0
                config = data.config_from_atoms(atoms, head_name=head_name)
                graphs.append(
                    data.AtomicData.from_config(
                        config,
                        z_table=z_table,
                        cutoff=cutoff,
                        heads=heads,
                    )
                )
            loader = torch_geometric.dataloader.DataLoader(
                graphs,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
            )
            with torch.no_grad():
                for batch in loader:
                    batch = batch.to(device)
                    output = model(batch.to_dict(), compute_stress=False)
                    dipole = output.get("dipole")
                    polarizability = output.get("polarizability")
                    if dipole is None:
                        raise RuntimeError("MACE response model omitted dipole")
                    has_polarizability = polarizability is not None
                    if saw_polarizability is None:
                        saw_polarizability = has_polarizability
                    elif saw_polarizability != has_polarizability:
                        raise RuntimeError(
                            "MACE response model emitted polarizability "
                            "inconsistently across batches"
                        )
                    if require_polarizability and not has_polarizability:
                        raise RuntimeError(
                            "MACE response model omitted required polarizability"
                        )
                    dipoles.append(dipole.detach().cpu().numpy())
                    if has_polarizability:
                        polarizabilities.append(
                            polarizability.detach().cpu().numpy()
                        )
                    frame_bar.update(int(dipole.shape[0]))
            del graphs, loader
    finally:
        torch.set_default_dtype(old_dtype)
        frame_bar.close()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))
    elapsed = time.perf_counter() - started
    return (
        np.concatenate(dipoles, axis=0),
        (
            np.concatenate(polarizabilities, axis=0)
            if polarizabilities else None
        ),
        elapsed,
    )


class DipoleTrajectory:
    def __init__(self, dipoles: np.ndarray, time_step: float):
        self.dipoles = dipoles
        self.time_step = time_step

    def get_property(self, _name, _atomistic, mol_idx=0):
        del mol_idx
        return self.dipoles


def compute_ir(
    dipoles: np.ndarray,
    time_step: float,
    skip_initial: int,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    from schnetpack.md.data import IRSpectrum

    if skip_initial < 0 or skip_initial >= len(dipoles) - 4:
        raise ValueError(
            f"invalid skip_initial={skip_initial} for {len(dipoles)} frames"
        )
    started = time.perf_counter()
    data = DipoleTrajectory(dipoles[skip_initial:], time_step)
    spectrum = IRSpectrum(data, resolution=resolution)
    spectrum.compute_spectrum(molecule_idx=0)
    frequencies, intensities = spectrum.get_spectrum()
    return (
        np.asarray(frequencies, dtype=np.float64),
        np.asarray(intensities, dtype=np.float64),
        time.perf_counter() - started,
    )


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


def normalized_cosine(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> float:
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


def run_sample(
    row: dict,
    args: argparse.Namespace,
    model,
    z_table,
    model_dtype: torch.dtype,
    model_hash: str,
) -> dict:
    run_dir = args.benchmark_dir / "runs" / row["sample_id"]
    hdf5_path = run_dir / "simulation.hdf5"
    metrics_path = run_dir / "mace_mdp_metrics.json"
    if metrics_path.is_file() and not args.overwrite:
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        if existing.get("mace_mdp_model_sha256") != model_hash:
            raise RuntimeError(
                f"model signature changed for {metrics_path}; pass --overwrite"
            )
        print(f"[{row['sample_id']}] complete; reusing MACE-MDP result")
        return existing
    if not hdf5_path.is_file():
        raise FileNotFoundError(f"saved trajectory not found: {hdf5_path}")

    positions, atomic_numbers, time_step = load_trajectory(hdf5_path)
    original_metrics_path = run_dir / "metrics.json"
    if not original_metrics_path.is_file():
        raise FileNotFoundError(f"original metrics missing: {original_metrics_path}")
    original = json.loads(original_metrics_path.read_text(encoding="utf-8"))
    skip_initial = int(original["skip_initial"])
    resolution = int(original["run_contract"]["spectrum_resolution"])
    print(
        f"[{row['sample_id']}] frames={len(positions)} atoms={len(atomic_numbers)} "
        f"skip={skip_initial} resolution={resolution}"
    )
    dipoles, polarizabilities, inference_seconds = predict_observables(
        model,
        z_table,
        model_dtype,
        positions,
        atomic_numbers,
        args.device,
        args.batch_size,
        args.graph_chunk_size,
    )
    np.savez_compressed(
        run_dir / "mace_mdp_observables.npz",
        dipole=dipoles.astype(np.float32),
        polarizability=polarizabilities.astype(np.float32),
        dipole_unit=np.asarray("e Angstrom"),
        polarizability_unit=np.asarray("e Angstrom^2 / V"),
        time_step_schnetpack=np.asarray(time_step),
    )
    frequency, intensity, spectrum_seconds = compute_ir(
        dipoles, time_step, skip_initial, resolution
    )
    np.savez_compressed(
        run_dir / "ir_mace_mdp.npz",
        frequencies_cm=frequency.astype(np.float32),
        intensities=intensity.astype(np.float32),
    )

    reference = np.load(row["reference_path"])
    grid = np.asarray(reference["frequency_cm1"], dtype=np.float64)
    target = np.asarray(reference["experimental_ir"], dtype=np.float64)
    dft = np.asarray(reference["harmonic_dft_ir"], dtype=np.float64)
    mask = np.asarray(reference["mask"], dtype=bool)
    predicted = interpolate_spectrum(frequency, intensity, grid)
    np.savez_compressed(
        run_dir / "ir_mace_mdp_1024.npz",
        frequency_cm1=grid.astype(np.float32),
        mace_mdp_ir=predicted.astype(np.float32),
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
        "mace_mdp_exp_cosine": normalized_cosine(predicted, target, mask),
        "qme14s_dipole_exp_cosine": original["ai2md_exp_cosine"],
        "dft_exp_cosine": original["dft_exp_cosine"],
        "trajectory_backend": original.get("mlmd_backend"),
        "trajectory_reused": True,
        "trajectory_frames": int(len(positions)),
        "skip_initial": skip_initial,
        "spectrum_resolution": resolution,
        "mace_mdp_model": str(args.model),
        "mace_mdp_model_sha256": model_hash,
        "mace_mdp_dtype": args.dtype,
        "mace_mdp_batch_size": args.batch_size,
        "mace_mdp_inference_seconds": inference_seconds,
        "mace_mdp_seconds_per_frame": inference_seconds / len(positions),
        "spectrum_analysis_seconds": spectrum_seconds,
        "postprocess_seconds": inference_seconds + spectrum_seconds,
        "timing_scope": (
            "MACE-MDP batched dipole/polarizability inference plus SchNetPack "
            "IR analysis on an existing trajectory; excludes trajectory generation"
        ),
    }
    metrics_path.write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def collect(rows: list[dict], benchmark_dir: Path) -> list[dict]:
    completed = []
    missing = []
    for row in rows:
        path = benchmark_dir / "runs" / row["sample_id"] / "mace_mdp_metrics.json"
        if path.is_file():
            completed.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            missing.append(row["sample_id"])
    if completed:
        fields = list(completed[0])
        with (benchmark_dir / "mace_mdp_summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(completed)
    values = np.asarray(
        [row["mace_mdp_exp_cosine"] for row in completed], dtype=float
    )
    qme14s = np.asarray(
        [row["qme14s_dipole_exp_cosine"] for row in completed], dtype=float
    )
    report = {
        "requested": len(rows),
        "completed": len(completed),
        "missing": len(missing),
        "missing_samples": missing,
        "mace_mdp_exp_cosine_mean": (
            float(np.nanmean(values)) if len(values) else None
        ),
        "qme14s_dipole_exp_cosine_mean": (
            float(np.nanmean(qme14s)) if len(qme14s) else None
        ),
        "mean_mace_mdp_inference_seconds": (
            float(np.mean([row["mace_mdp_inference_seconds"] for row in completed]))
            if completed else None
        ),
        "trajectory_policy": "reuse exact saved MACE-OFF23 trajectories",
    }
    (benchmark_dir / "mace_mdp_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return completed


def main() -> None:
    args = parse_args()
    args.benchmark_dir = args.benchmark_dir.resolve()
    args.model = args.model.resolve()
    rows = read_manifest(args.benchmark_dir / "manifest.csv")
    selected = select_rows(rows, args)
    if args.collect_only:
        collect(rows, args.benchmark_dir)
        return
    model_hash = sha256(args.model)
    model, z_table, model_dtype = load_model(args.model, args.device, args.dtype)
    for row in selected:
        run_sample(row, args, model, z_table, model_dtype, model_hash)
    if not args.defer_collect:
        collect(rows, args.benchmark_dir)


if __name__ == "__main__":
    main()
