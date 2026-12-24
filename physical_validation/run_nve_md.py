"""
NVE Energy Drift Test

Runs short NVE (microcanonical) molecular dynamics simulations using
the model as an ASE calculator and measures total energy conservation.

In NVE, the total energy (E_total = E_potential + E_kinetic) should be
constant. Any drift indicates non-conservative forces or integration error.

Usage:
    python -m physical_validation.run_nve_md \\
        --model equiformer_v3_l6_c128_d6_grad --ds qme14s-sp --task energy-forces \\
        --n-samples 8 --max-atoms 32 --steps 2000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from ase import units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import Trajectory
from ase.md import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from scipy import stats

# Ensure project root is on sys.path so 'physics_validation' is importable
# when the script is invoked directly (e.g. `python physics_validation/run_nve_md.py`).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from physical_validation.utils import (
    DEVICE,
    redact_path,
    resolve_checkpoint,
    resolve_structures,
)
from physical_validation.harmony_calculator import HarmonyCalculator

# Minimum number of post-discard frames for a meaningful linear drift fit
_MIN_FIT_POINTS = 5


def _translational_dof(n_atoms: int) -> int:
    """Translational degrees of freedom after removing COM momentum.

    With Stationary(atoms), bulk NVE diagnostics should use 3N-3 (not 3N).
    Degenerate for N < 2: fall back to max(3N-3, 1) so T stays defined.
    """
    return max(3 * n_atoms - 3, 1)


def _temperature_K(ekin_ev: float, n_atoms: int) -> float:
    """Instantaneous temperature from kinetic energy after COM removal.

    Equipartition: E_kin = (dof/2) k_B T  =>  T = 2 E_kin / (dof k_B),
    with dof = 3N-3 after Stationary.
    """
    dof = _translational_dof(n_atoms)
    return float(ekin_ev / (0.5 * units.kB * dof))


def run_nve_simulation(
    calculator,
    atoms,
    timestep_fs: float = 0.5,
    n_steps: int = 2000,
    temperature_K: float = 300.0,
    trajectory_file: str | None = None,
    seed: int = 42,
    discard_fraction: float = 0.2,
) -> dict:
    """
    Run NVE MD simulation and track energy conservation.

    Args:
        calculator: ASE calculator (HarmonyCalculator wrapping our model)
        atoms: ASE Atoms object
        timestep_fs: Timestep in femtoseconds
        n_steps: Number of MD steps
        temperature_K: Target initial temperature in Kelvin
        trajectory_file: Optional path to save trajectory
        seed: RNG seed for initial velocities (reproducibility)
        discard_fraction: Fraction of early trajectory to discard before drift fit

    Returns:
        dict with energy time series and drift metrics
    """
    atoms = atoms.copy()
    # Drop any dataset SinglePointCalculator so MD uses the ML calculator only
    atoms.calc = calculator

    n_atoms = len(atoms)
    dof = _translational_dof(n_atoms)

    # Initialize velocities, remove COM momentum, then rescale to target T
    # with dof=3N-3 (Stationary removes 3 translational modes).
    rng = np.random.RandomState(seed)
    MaxwellBoltzmannDistribution(
        atoms,
        temperature_K=temperature_K,
        force_temp=False,
        rng=rng,
    )
    Stationary(atoms)
    ekin = float(atoms.get_kinetic_energy())
    t_now = _temperature_K(ekin, n_atoms)
    if t_now > 0.0 and np.isfinite(t_now):
        scale = float(np.sqrt(temperature_K / t_now))
        atoms.set_momenta(atoms.get_momenta() * scale)

    dyn = VelocityVerlet(atoms, timestep_fs * units.fs)

    tracked: dict[str, list] = {
        "step": [],
        "time_fs": [],
        "epot": [],
        "ekin": [],
        "etot": [],
        "temp": [],
    }

    trajectory_writer = None
    if trajectory_file:
        trajectory_writer = Trajectory(trajectory_file, mode="w", atoms=atoms)

    def record_frame(step: int) -> None:
        epot = float(atoms.get_potential_energy())
        ekin = float(atoms.get_kinetic_energy())
        if not (np.isfinite(epot) and np.isfinite(ekin)):
            raise FloatingPointError(
                f"Non-finite energy at step {step}: epot={epot}, ekin={ekin}"
            )
        temp = _temperature_K(ekin, n_atoms)
        time = step * timestep_fs

        tracked["step"].append(step)
        tracked["time_fs"].append(time)
        tracked["epot"].append(epot)
        tracked["ekin"].append(ekin)
        tracked["etot"].append(epot + ekin)
        tracked["temp"].append(temp)

        if trajectory_writer:
            atoms_copy = atoms.copy()
            calc = SinglePointCalculator(
                atoms_copy,
                energy=epot,
                forces=atoms.get_forces(),
            )
            atoms_copy.calc = calc
            trajectory_writer.write(atoms_copy)

    def track_energy() -> None:
        record_frame(dyn.get_number_of_steps())

    # Record t=0 before integrating
    record_frame(0)
    dyn.attach(track_energy, interval=1)

    print(
        f"  Running {n_steps} steps of NVE MD "
        f"(dt={timestep_fs} fs, T_init={temperature_K} K, seed={seed}, dof={dof})..."
    )
    dyn.run(n_steps)

    if trajectory_writer:
        trajectory_writer.close()

    etot = np.asarray(tracked["etot"], dtype=np.float64)
    epot = np.asarray(tracked["epot"], dtype=np.float64)
    ekin = np.asarray(tracked["ekin"], dtype=np.float64)
    temps = np.asarray(tracked["temp"], dtype=np.float64)
    time_ps = np.asarray(tracked["time_fs"], dtype=np.float64) / 1000.0

    # Discard initial transient for linear drift fit
    start = int(len(etot) * discard_fraction)
    start = min(start, max(0, len(etot) - 2))
    time_fit = time_ps[start:]
    etot_fit = etot[start:]
    n_fit = int(len(etot_fit))
    fit_reliable = n_fit >= _MIN_FIT_POINTS

    if not fit_reliable:
        print(
            f"  Warning: only {n_fit} points after discard "
            f"(need >= {_MIN_FIT_POINTS}) — drift fit is unreliable."
        )

    slope, intercept, r_value, p_value, std_err = stats.linregress(time_fit, etot_fit)
    # With exactly 2 points, |r| is always 1; flag it
    if n_fit < 3:
        r_value = float("nan")

    etot_std = float(np.std(etot_fit))
    drift_per_atom_per_ps = float(slope / n_atoms)
    temp_mean = float(np.mean(temps[start:]))
    temp_std = float(np.std(temps[start:]))

    return {
        "status": "ok",
        "n_atoms": n_atoms,
        "dof": dof,
        "n_steps": n_steps,
        "total_time_ps": float(time_ps[-1]),
        "timestep_fs": timestep_fs,
        "seed": seed,
        "discard_fraction": discard_fraction,
        "fit_start_index": start,
        "n_fit_points": n_fit,
        "fit_reliable": fit_reliable,
        "drift_ev_per_atom_per_ps": drift_per_atom_per_ps,
        "drift_ev_per_ps": float(slope),
        "drift_mev_per_atom_per_ps": drift_per_atom_per_ps * 1000.0,
        "drift_stderr_ev_per_ps": float(std_err),
        "drift_r_value": float(r_value) if np.isfinite(r_value) else None,
        "drift_p_value": float(p_value) if np.isfinite(p_value) else None,
        "etot_std_ev": etot_std,
        "etot_range_ev": float(etot_fit.max() - etot_fit.min()),
        "etot_initial_ev": float(etot[0]),
        "etot_final_ev": float(etot[-1]),
        "etot_drift_total_ev": float(etot[-1] - etot[0]),
        "epot_initial_ev": float(epot[0]),
        "ekin_initial_ev": float(ekin[0]),
        "temp_mean_K": temp_mean,
        "temp_std_K": temp_std,
        # Timeseries can be large; keep for JSON/plots when requested
        "epot_timeseries": epot.tolist(),
        "ekin_timeseries": ekin.tolist(),
        "etot_timeseries": etot.tolist(),
        "temp_timeseries": temps.tolist(),
        "time_ps_timeseries": time_ps.tolist(),
    }


def _json_safe(obj):
    """Convert numpy / non-JSON types for serialization."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        if not np.isfinite(x):
            return None
        return x
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    return obj


def _save_results(
    all_results: list[tuple[str, dict]],
    output_json: str,
    meta: dict,
    save_timeseries: bool,
) -> None:
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": _json_safe(meta),
        "structures": {},
    }
    for name, result in all_results:
        row = dict(result)
        if not save_timeseries:
            for key in (
                "epot_timeseries",
                "ekin_timeseries",
                "etot_timeseries",
                "temp_timeseries",
                "time_ps_timeseries",
            ):
                row.pop(key, None)
        payload["structures"][name] = _json_safe(row)

    # Aggregate over successful runs only
    ok = [r for _, r in all_results if r.get("status") == "ok"]
    if ok:
        drifts = np.array([r["drift_mev_per_atom_per_ps"] for r in ok], dtype=np.float64)
        payload["aggregate"] = {
            "n_ok": len(ok),
            "n_failed": len(all_results) - len(ok),
            "abs_drift_mev_per_atom_per_ps": {
                "mean": float(np.mean(np.abs(drifts))),
                "median": float(np.median(np.abs(drifts))),
                "max": float(np.max(np.abs(drifts))),
                "min": float(np.min(np.abs(drifts))),
            },
        }
    else:
        payload["aggregate"] = {
            "n_ok": 0,
            "n_failed": len(all_results),
            "abs_drift_mev_per_atom_per_ps": None,
        }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved metrics JSON: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NVE Energy Drift Test")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint path (auto-resolved if omitted)",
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
        "--model",
        type=str,
        default="equiformer_v3_l6_c128_d6_grad",
        help="Model registry name (default: equiformer_v3_l6_c128_d6_grad)",
    )
    parser.add_argument(
        "--ds",
        type=str,
        default="qme14s-sp",
        help="Dataset short code (default: qme14s-sp)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="energy-forces",
        help="Task string (default: energy-forces)",
    )
    parser.add_argument("--timestep", type=float, default=0.5, help="Timestep in fs")
    parser.add_argument("--steps", type=int, default=2000, help="Number of MD steps")
    parser.add_argument("--temperature", type=float, default=300.0, help="Initial temperature (K)")
    parser.add_argument(
        "--source",
        type=str,
        default="val",
        choices=["val", "synthetic"],
        help="Structure source: val (MPtrj held-out, default) or synthetic (debug only)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=8,
        help="Number of val structures to sample (source=val)",
    )
    parser.add_argument(
        "--max-atoms",
        type=int,
        default=32,
        help="Max atoms per sampled structure (controls MD cost)",
    )
    parser.add_argument(
        "--min-atoms",
        type=int,
        default=2,
        help="Min atoms per sampled structure",
    )
    parser.add_argument(
        "--structure",
        type=str,
        default=None,
        help="Optional name substring filter (e.g. formula snippet or val index)",
    )
    parser.add_argument(
        "--structure-index",
        type=int,
        default=None,
        help=(
            "Run only the structure at this index (0-based) from the sampled "
            "list. Enables parallel submission: one job per structure. "
            "Requires same --seed/--n-samples/--filter-min-dist across jobs "
            "so indices are consistent."
        ),
    )
    parser.add_argument(
        "--filter-min-dist",
        type=float,
        default=None,
        help=(
            "Reject structures whose PBC minimum pairwise distance (Å) is "
            "below this value. Eliminates pathological geometries that "
            "cause artificial NVE drift."
        ),
    )
    parser.add_argument(
        "--target-n",
        type=int,
        default=None,
        help=(
            "Number of structures to keep after --filter-min-dist is applied. "
            "Default equals --n-samples. Increase --n-samples to oversample "
            "enough candidates to still get --target-n after filtering."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (sampling + velocities)")
    parser.add_argument(
        "--discard-fraction",
        type=float,
        default=0.2,
        help="Fraction of early frames discarded before drift linear fit",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help=(
            "Path to write summary metrics JSON. "
            "Default: physics_validation/results/nve_<source>_seed<seed>.json"
        ),
    )
    parser.add_argument(
        "--save-timeseries",
        action="store_true",
        help="Include full energy/temperature timeseries in the JSON (larger file)",
    )
    parser.add_argument(
        "--traj-dir",
        type=str,
        default=None,
        help="If set, write one ASE .traj per structure into this directory",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort on first structure failure (default: continue and record error)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Experiment 1: NVE Energy Drift")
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
    print(f"Device: {DEVICE}")
    calc = HarmonyCalculator(
        checkpoint=args.checkpoint if args.energy_ckpt is None else None,
        energy_ckpt=args.energy_ckpt,
        force_ckpt=args.force_ckpt,
        task=task_str,
        model_name=model_name,
    )
    print()

    print(f"Structure source: {args.source}")
    if args.source == "val":
        print(f"  dataset: {args.ds}")
        print(
            f"  sampling: n={args.n_samples}, "
            f"{args.min_atoms}<=n_atoms<={args.max_atoms}, seed={args.seed}"
        )
    else:
        print("  WARNING: synthetic ideal cells — easy to cherry-pick; not paper-primary.")

    print("  Temperature uses dof=3N-3 after COM momentum removal (Stationary).")

    structures, sampling_meta = resolve_structures(
        source=args.source,
        structure_filter=args.structure,
        ds=args.ds,
        n_samples=args.n_samples,
        seed=args.seed,
        min_atoms=args.min_atoms,
        max_atoms=args.max_atoms,
        min_bond_dist=args.filter_min_dist,
        target_n=args.target_n,
    )

    if sampling_meta:
        n_rej = sampling_meta.get("n_rejected", 0)
        min_d = sampling_meta.get("min_bond_dist")
        print(
            f"  Filter: min_bond_dist={min_d} Å  "
            f"rejected={n_rej}  kept={len(structures)}"
        )
        if n_rej > 0:
            for rej in sampling_meta.get("rejected", []):
                print(
                    f"    ✗ {rej['name']}  min_d={rej['min_dist']:.3f} Å "
                    f"< {rej['threshold']:.3f} Å"
                )

    # --structure-index: pick a single structure for parallel jobs
    struct_idx = args.structure_index
    if struct_idx is not None:
        if struct_idx <0 or struct_idx >= len(structures):
            raise IndexError(
                f"--structure-index {struct_idx} out of range "
                f"(0..{len(structures)-1}). Available: {len(structures)} structures."
            )
        structures = [structures[struct_idx]]
        print(f"  Parallel mode: running only structure index {struct_idx}")

    print("Structures to simulate:")
    for name, atoms in structures:
        print(f"  {name}: {len(atoms)} atoms")

    if args.traj_dir:
        os.makedirs(args.traj_dir, exist_ok=True)

    all_results: list[tuple[str, dict]] = []
    for name, atoms in structures:
        print(f"\n{'=' * 50}")
        print(f"Simulating: {name}")
        print(f"{'=' * 50}")

        traj_path = None
        if args.traj_dir:
            safe = name.replace("/", "_")
            traj_path = os.path.join(args.traj_dir, f"{safe}.traj")

        try:
            result = run_nve_simulation(
                calc,
                atoms,
                timestep_fs=args.timestep,
                n_steps=args.steps,
                temperature_K=args.temperature,
                trajectory_file=traj_path,
                seed=args.seed,
                discard_fraction=args.discard_fraction,
            )
            all_results.append((name, result))

            r = result
            print(f"\n  Time: {r['total_time_ps']:.3f} ps ({r['n_steps']} steps)")
            print(
                f"  Drift (fit after discard): "
                f"{r['drift_mev_per_atom_per_ps']:+.4f} meV/atom/ps"
            )
            r_val = r["drift_r_value"]
            print(f"  Drift R: {r_val if r_val is not None else float('nan'):.4f}")
            if not r.get("fit_reliable", True):
                print("  (fit marked unreliable: too few points after discard)")
            print(f"  E_total std: {r['etot_std_ev']:.6f} eV")
            print(f"  E_total range: {r['etot_range_ev']:.6f} eV")
            print(f"  ΔE_tot (final-init): {r['etot_drift_total_ev']:+.6f} eV")
            print(
                f"  T_mean (dof=3N-3): {r['temp_mean_K']:.1f} K ± {r['temp_std_K']:.1f} K"
            )
        except Exception as e:
            print(f"  ERROR during simulation of {name}: {type(e).__name__}: {e}")
            tb = traceback.format_exc()
            print(tb)
            all_results.append(
                (
                    name,
                    {
                        "status": "error",
                        "error_type": type(e).__name__,
                        "error": str(e),
                        "traceback": tb,
                        "n_atoms": len(atoms),
                    },
                )
            )
            if args.fail_fast:
                print("  --fail-fast set; aborting remaining structures.")
                break

    # Summary table (successful runs)
    ok_results = [(n, r) for n, r in all_results if r.get("status") == "ok"]
    err_results = [(n, r) for n, r in all_results if r.get("status") != "ok"]

    print()
    print("=" * 110)
    print(
        f"{'Structure':40s} {'Atoms':6s} {'Time(ps)':8s} "
        f"{'Drift(meV/atom/ps)':18s} {'E_std(eV)':10s} {'ΔE(eV)':10s} {'T(K)':8s}"
    )
    print("-" * 110)
    for name, r in ok_results:
        print(
            f"{name:40s} {r['n_atoms']:6d} {r['total_time_ps']:8.2f} "
            f"{r['drift_mev_per_atom_per_ps']:+18.4f} {r['etot_std_ev']:10.6f} "
            f"{r['etot_drift_total_ev']:+10.6f} {r['temp_mean_K']:8.1f}"
        )
    for name, r in err_results:
        print(f"{name:40s} {r.get('n_atoms', 0):6d} {'FAIL':>8s}  {r.get('error', '')[:40]}")

    if ok_results:
        drifts = np.array(
            [r["drift_mev_per_atom_per_ps"] for _, r in ok_results], dtype=np.float64
        )
        print()
        print(
            f"Aggregate |drift| over {len(drifts)} OK structures "
            f"({len(err_results)} failed): "
            f"mean={np.mean(np.abs(drifts)):.4f}  median={np.median(np.abs(drifts)):.4f}  "
            f"max={np.max(np.abs(drifts)):.4f}  meV/atom/ps"
        )
        worst_drift = float(np.max(np.abs(drifts)))
    else:
        drifts = np.array([])
        worst_drift = float("inf")
        print()
        print("No successful simulations; cannot compute aggregate drift.")

    # Interpretation
    print()
    print("-" * 50)
    print("INTERPRETATION")
    print("-" * 50)
    is_grad = model_name.endswith("_grad")
    if is_grad:
        print("  Model: grad-mode (forces = -dE/dx via autograd).")
    else:
        print("  Model: direct force head (not F=-dE/dx).")
        print("  NVE drift alone does not prove conservativity.")
    print("  Temperature reported with dof=3N-3 after COM removal.")

    if ok_results:
        if worst_drift < 0.1:
            print("  ✓ Excellent energy conservation (worst |drift| < 0.1 meV/atom/ps)")
        elif worst_drift < 1.0:
            print("  ~ Good energy conservation (worst |drift| < 1 meV/atom/ps)")
        elif worst_drift < 10.0:
            print("  ⚠ Moderate energy drift (worst |drift| < 10 meV/atom/ps)")
            print("  → Direct force head may need gradient regularization")
        else:
            print("  ✗ Severe energy drift (worst |drift| >= 10 meV/atom/ps)")
            print("  → Forces are significantly non-conservative")

    # Persist metrics
    if args.output_json is None:
        results_dir = Path(__file__).resolve().parent / "results"
        suffix = f"_s{struct_idx}" if struct_idx is not None else ""
        args.output_json = str(
            results_dir
            / f"nve_{model_name}_{args.source}_seed{args.seed}_s{args.steps}{suffix}.json"
        )

    meta = {
        "checkpoint": redact_path(args.checkpoint) if args.energy_ckpt is None else None,
        "energy_ckpt": args.energy_ckpt,
        "force_ckpt": args.force_ckpt,
        "model_name": model_name,
        "ds": args.ds,
        "task": args.task,
        "source": args.source,
        "n_samples": args.n_samples,
        "min_atoms": args.min_atoms,
        "max_atoms": args.max_atoms,
        "seed": args.seed,
        "timestep_fs": args.timestep,
        "steps": args.steps,
        "temperature_K": args.temperature,
        "discard_fraction": args.discard_fraction,
        "temperature_dof": "3N-3 after Stationary (COM removal)",
        "structure_filter": args.structure,
        "filter_min_dist": args.filter_min_dist,
        "target_n": args.target_n,
        "sampling_meta": sampling_meta,
    }
    _save_results(
        all_results,
        output_json=args.output_json,
        meta=meta,
        save_timeseries=args.save_timeseries,
    )


if __name__ == "__main__":
    main()
