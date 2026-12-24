#!/usr/bin/env python3
"""Build a HarmoSpec variant using an entirely learned theory pipeline.

For every unique molecule, the script performs

    SMILES -> ETKDG/MMFF(UFF) -> EqV3 energy/force optimization
           -> EqV3 Hi/Hij/dedipole/depolar -> harmonic IR/Raman

and writes the resulting spectra and optimized geometry into molecule-disjoint
HarmoSpec LMDB splits without changing experimental targets or metadata.
DFT-optimized coordinates and DFT tensor/mode arrays are never used as model
inputs in the generated dataset.

The expensive unit is a unique canonical SMILES, not an experimental record.
Per-molecule NPZ caches make the job resumable and allow deterministic GPU
sharding. Run every shard with ``--cache-only`` and then one
``--assemble-only`` invocation, or omit both flags for a single-device build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import lmdb
import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.optimize import LBFGS
from rdkit import Chem
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.constant import atom_masses
from physical_validation.harmony_calculator import HarmonyCalculator
from scripts.conformers.generate import (
    SpectrumPredictor,
    generate_candidates,
    optimize_candidates,
    preselect_force_field_candidates,
    refine_soft_modes,
    select_candidates,
)
from scripts.conformers.batched_fire import (
    BatchedFIREOptimizer,
    EqV3BatchEvaluator,
    FIREInput,
)
from utils.dataloader import ExpSpecDataset
from utils.metadata import MetadataCollater


CACHE_VERSION = 3
FULLML_GEOMETRY_POLICY_VERSION = "fullml-geometry-strict-v1"
SPLITS = ("train", "val", "test")
DFT_ONLY_KEYS = (
    "dft_wasserstein_cm1",
    "hessian",
    "dipole_derivative",
    "polarizability_derivative",
    "polarizability_derivative_6",
    "equilibrium_coordinates",
    "pos",
    "mode_frequency_raw",
    "mode_displacements",
    "mode_displacements_normalized",
)
METADATA_FILES = (
    "metadata_schema.json",
    "metadata_vocab.json",
    "metadata_train_stats.json",
    "metadata_schema_audit.csv",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ds", default="harmospec-v2")
    parser.add_argument(
        "--output-ds", default="harmospec-v2-eqv3-fullml-predict",
        help="Dataset directory name under --data-root")
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--cache-dir", type=Path)

    parser.add_argument("--energy-forces-ckpt")
    parser.add_argument("--energy-ckpt")
    parser.add_argument("--force-ckpt")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--Hi-ckpt")
    parser.add_argument("--Hij-ckpt")
    parser.add_argument("--dd-ckpt")
    parser.add_argument("--dp-ckpt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--stage-a-cutoff", type=float, default=5.0,
        help="Radius cutoff matching the QMe14S training graph (Angstrom)")

    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--num-conformers", type=int, default=8)
    parser.add_argument(
        "--max-opt-conformers", type=int, default=1,
        help="Lowest force-field conformers sent to EqV3 optimization")
    parser.add_argument("--etkdg-prune-rms", type=float, default=0.25)
    parser.add_argument("--ff-energy-window", type=float, default=15.0)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument("--fire-fmax", type=float, default=0.05)
    parser.add_argument("--fire-steps", type=int, default=100)
    parser.add_argument("--fmax", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument(
        "--batched-opt", action="store_true",
        help="Replace serial ASE FIRE+LBFGS with batched GPU FIRE")
    parser.add_argument("--opt-batch-size", type=int, default=16)
    parser.add_argument(
        "--batched-fire-steps", type=int, default=200,
        help="Maximum FIRE steps per molecule in --batched-opt mode")
    parser.add_argument(
        "--allow-unconverged", action="store_true",
        help="Cache geometries above --fmax instead of reporting failure")
    parser.add_argument(
        "--soft-mode-rounds", type=int, default=0,
        help="Optional saddle escape; zero keeps the production build affordable")
    parser.add_argument("--soft-imag-threshold", type=float, default=50.0)
    parser.add_argument("--soft-mode-amplitude", type=float, default=0.10)

    parser.add_argument("--scale", type=float, default=0.965)
    parser.add_argument("--ir-fwhm", type=float, default=20.0)
    parser.add_argument("--raman-fwhm", type=float, default=12.0)
    parser.add_argument("--temperature", type=float, default=298.0)
    parser.add_argument("--raman-wavelength", type=float, default=532.0)

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit-molecules", type=int)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    parser.add_argument('--gradient-fallback-cache', type=Path,
                        help='Assembly only: use validated gradient caches for reported direct-force failures')
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--overwrite-dataset", action="store_true")
    parser.add_argument(
        "--retry-failure-substring",
        help=("Only retry missing molecules whose previous shard failure "
              "message contains this text; successful retries are removed "
              "from the failure report."))
    parser.add_argument(
        "--retry-missing-from-cache", type=Path,
        help=("With --cache-only, run this checkpoint route only for molecules "
              "missing from a direct-force primary cache. Every missing key "
              "must have a recorded failure in that cache."))
    parser.add_argument(
        "--allow-failures", action="store_true",
        help="Assemble failed molecules as zero theory spectra; not recommended")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument(
        "--benchmark-warm", action="store_true",
        help=("Run an uncached, warm end-to-end benchmark from canonical "
              "SMILES through EqV3 optimization/frequency and HarmoNet"))
    parser.add_argument(
        "--harmonet-ckpt", type=Path,
        help="Stage-B checkpoint required by --benchmark-warm")
    parser.add_argument(
        "--benchmark-split", choices=SPLITS, default="test",
        help="Source split used to select unique benchmark molecules")
    parser.add_argument(
        "--benchmark-molecules", type=int, default=100,
        help="Number of unique molecules in the warm benchmark")
    parser.add_argument(
        "--benchmark-molecule-csv", type=Path,
        help=("Optional exact benchmark cohort with a canonical_smiles column. "
              "If an usable column exists, only true rows are selected; this "
              "overrides --benchmark-molecules."))
    parser.add_argument(
        "--benchmark-stage-b-batch-size", type=int, default=64,
        help="HarmoNet batch size; each molecule emits both IR and Raman")
    parser.add_argument(
        "--benchmark-warmup-steps", type=int, default=3,
        help="Unmeasured model forwards before timing")
    parser.add_argument("--benchmark-sg-window", type=int, default=0,
                        help="Time transfer to CPU and SG smoothing (0 preserves historical timings)")
    parser.add_argument("--benchmark-sg-order", type=int, default=3)
    parser.add_argument(
        "--benchmark-output", type=Path,
        default=Path("results/harmospec_fullml_warm_benchmark.json"),
        help="JSON destination for warm end-to-end timing")
    return parser.parse_args()


def validate_args(args):
    dual = bool(args.energy_ckpt or args.force_ckpt)
    if dual and (args.energy_forces_ckpt or not (args.energy_ckpt and args.force_ckpt)):
        raise ValueError("Use either --energy-forces-ckpt or both --energy-ckpt and --force-ckpt")
    if dual and not args.batched_opt:
        raise ValueError("Independent direct forces require --batched-opt")
    source = (args.data_root / args.ds).resolve()
    output = (args.data_root / args.output_ds).resolve()
    if source == output:
        raise ValueError("Output must differ from the source dataset")
    if args.benchmark_warm and any((args.cache_only, args.assemble_only,
                                    args.dry_run, args.limit_molecules)):
        raise ValueError(
            "--benchmark-warm is a standalone uncached path; do not combine "
            "it with cache/assemble/dry-run/limit flags")
    if args.cache_only and args.assemble_only:
        raise ValueError("--cache-only and --assemble-only are mutually exclusive")
    if (args.benchmark_molecule_csv is not None
            and not args.benchmark_molecule_csv.is_file()):
        raise FileNotFoundError(args.benchmark_molecule_csv)
    if args.retry_failure_substring and not args.cache_only:
        raise ValueError(
            "--retry-failure-substring is a cache-only repair operation; "
            "also pass --cache-only")
    if args.retry_missing_from_cache and not args.cache_only:
        raise ValueError("--retry-missing-from-cache requires --cache-only")
    if args.retry_missing_from_cache and args.retry_failure_substring:
        raise ValueError("Choose one targeted cache-repair mode")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= --shard-index < --num-shards")
    if min(args.num_conformers, args.max_opt_conformers) < 1:
        raise ValueError("Conformer counts must be positive")
    if args.stage_a_cutoff <= 0:
        raise ValueError("--stage-a-cutoff must be positive")
    if args.opt_batch_size < 1 or args.batched_fire_steps < 1:
        raise ValueError("Batched optimization sizes and steps must be positive")
    if args.batched_opt and args.soft_mode_rounds:
        raise ValueError(
            "--soft-mode-rounds is not yet supported with --batched-opt")
    if args.limit_molecules is not None and args.limit_molecules < 1:
        raise ValueError("--limit-molecules must be positive")
    if args.limit_molecules and not (args.cache_only or args.dry_run):
        raise ValueError("Use --limit-molecules only with --cache-only or --dry-run")
    if args.benchmark_warm:
        if not args.batched_opt:
            raise ValueError(
                "--benchmark-warm requires --batched-opt so the measured "
                "workflow matches FullML production")
        if not args.harmonet_ckpt or not args.harmonet_ckpt.is_file():
            raise FileNotFoundError(
                args.harmonet_ckpt or "--harmonet-ckpt is required")
        if args.benchmark_molecules < 1:
            raise ValueError("--benchmark-molecules must be positive")
        if args.benchmark_stage_b_batch_size < 1:
            raise ValueError("--benchmark-stage-b-batch-size must be positive")
        if args.benchmark_warmup_steps < 1:
            raise ValueError("--benchmark-warmup-steps must be positive")
    if not args.assemble_only and not args.dry_run:
        for name, path in checkpoint_paths(args).items():
            if not path:
                raise ValueError(f"Missing checkpoint argument for {name}")
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        if str(args.device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; pass --device cpu")


def checkpoint_paths(args):
    return {
        **({"energy": args.energy_ckpt, "forces": args.force_ckpt}
           if getattr(args, "force_ckpt", None) else
           {"energy_forces": args.energy_forces_ckpt}),
        "Hi": args.Hi_ckpt,
        "Hij": args.Hij_ckpt,
        "dedipole": args.dd_ckpt,
        "depolar": args.dp_ckpt,
    }


def make_relaxation_calculator(args, device):
    if getattr(args, "force_ckpt", None):
        return HarmonyCalculator(energy_ckpt=args.energy_ckpt, force_ckpt=args.force_ckpt,
                                 device=device, graph_cutoff=args.stage_a_cutoff)
    return HarmonyCalculator(checkpoint=args.energy_forces_ckpt, task="energy-forces",
                             device=device, graph_cutoff=args.stage_a_cutoff)


def make_batch_evaluator(calculator, args, device):
    return EqV3BatchEvaluator(calculator._force_model, device=device,
                             cutoff=args.stage_a_cutoff,
                             energy_model=(calculator._energy_model
                                           if not calculator._is_grad else None))


class ForceOnlyLBFGS(LBFGS):
    """No energy logging or energy-based line search for independent forces."""
    def log(self, *args, **kwargs):
        pass


def checkpoint_signature(args):
    result = {}
    for name, value in checkpoint_paths(args).items():
        path = Path(value).resolve()
        stat = path.stat()
        result[name] = {
            "path": str(path), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return result


def pipeline_signature(args):
    return {
        "version": CACHE_VERSION,
        **({"force_protocol": "independent-direct-force-terminal-energy-v1"}
           if getattr(args, "force_ckpt", None) else {}),
        "pipeline": "smiles_etkdg_forcefield_eqv3_opt_eqv3_freq",
        "checkpoints": checkpoint_signature(args),
        "seed": args.seed,
        "num_conformers": args.num_conformers,
        "max_opt_conformers": args.max_opt_conformers,
        "etkdg_prune_rms": args.etkdg_prune_rms,
        "ff_energy_window_kcal_mol": args.ff_energy_window,
        "rdkit_max_iters": args.rdkit_max_iters,
        "fire_fmax_eV_A": args.fire_fmax,
        "fire_steps": args.fire_steps,
        "fmax_eV_A": args.fmax,
        "max_steps": args.max_steps,
        "optimizer": (
            "batched_fire_deferred_lbfgs"
            if args.batched_opt else "ase_fire_lbfgs"),
        "opt_batch_size": args.opt_batch_size if args.batched_opt else None,
        "batched_fire_steps": args.batched_fire_steps if args.batched_opt else None,
        "allow_unconverged": args.allow_unconverged,
        "soft_mode_rounds": args.soft_mode_rounds,
        "soft_imag_threshold_cm1": args.soft_imag_threshold,
        "soft_mode_amplitude_A": args.soft_mode_amplitude,
        "frequency_scale": args.scale,
        "ir_fwhm_cm1": args.ir_fwhm,
        "raman_fwhm_cm1": args.raman_fwhm,
        "temperature_k": args.temperature,
        "raman_wavelength_nm": args.raman_wavelength,
        "stage_a_graph_cutoff_A": args.stage_a_cutoff,
        "grid": [400.0, 4000.0, 1024],
    }


def canonical_smiles(record):
    smiles = (
        record.get("canonical_smiles")
        or record.get("smiles")
        or record.get("kekule_smiles")
    )
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    if molecule is None:
        raise ValueError(f"Cannot parse record SMILES: {smiles!r}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def molecule_key(smiles):
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:24]


def collect_source(args):
    source_dir = args.data_root / args.ds
    split_paths = {
        split: source_dir / f"{split}.lmdb" for split in getattr(args, "splits", SPLITS)}
    molecules = {}
    record_counts, molecule_counts = {}, {}
    for split, path in split_paths.items():
        split_keys = set()
        env = lmdb.open(
            str(path), subdir=False, readonly=True, lock=False,
            readahead=False, meminit=False)
        try:
            with env.begin() as transaction:
                length = int(pickle.loads(transaction.get(b"length")))
                record_counts[split] = length
                for index in tqdm(range(length), desc=f"Index {split}"):
                    raw = transaction.get(str(index).encode("ascii"))
                    if raw is None:
                        raise KeyError(f"Missing LMDB record {index} in {path}")
                    canonical = canonical_smiles(pickle.loads(raw))
                    key = molecule_key(canonical)
                    previous = molecules.setdefault(key, canonical)
                    if previous != canonical:
                        raise RuntimeError(f"SHA collision for {canonical!r}")
                    split_keys.add(key)
        finally:
            env.close()
        molecule_counts[split] = len(split_keys)
    return source_dir, split_paths, record_counts, molecules, molecule_counts


def conformer_args(args):
    retry_substring = getattr(args, "retry_failure_substring", None)
    return SimpleNamespace(
        seed=args.seed,
        num_conformers=args.num_conformers,
        max_opt_conformers=args.max_opt_conformers,
        max_conformers=1,
        etkdg_prune_rms=args.etkdg_prune_rms,
        cluster_rms=0.0,
        ff_energy_window=args.ff_energy_window,
        energy_window=float("inf"),
        rdkit_max_iters=args.rdkit_max_iters,
        fire_fmax=args.fire_fmax,
        fire_steps=args.fire_steps,
        fmax=args.fmax,
        max_steps=args.max_steps,
        soft_imag_threshold=args.soft_imag_threshold,
        soft_mode_amplitude=args.soft_mode_amplitude,
        soft_mode_rounds=args.soft_mode_rounds,
        finite_difference_hessian=False,
        fd_step=0.01,
        Hi_ckpt=args.Hi_ckpt,
        Hij_ckpt=args.Hij_ckpt,
        dedipole_ckpt=args.dd_ckpt,
        depolar_ckpt=args.dp_ckpt,
        scale=args.scale,
        ir_fwhm=args.ir_fwhm,
        raman_fwhm=args.raman_fwhm,
        temperature=args.temperature,
        laser_wavelength=args.raman_wavelength,
        stage_a_cutoff=args.stage_a_cutoff,
        force_coordgen_fallback=(
            bool(getattr(args, "force_coordgen", False))
            or (bool(retry_substring)
                and "RDKit ETKDG failed" in retry_substring)),
    )


def normalize_spectrum(values):
    values = np.nan_to_num(
        np.asarray(values, dtype=np.float32), nan=0.0,
        posinf=0.0, neginf=0.0)
    values = np.maximum(values, 0.0)
    return values / max(float(values.max()), 1e-12)


def atomic_savez(path, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", suffix=".npz", prefix=path.stem + ".",
        dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            np.savez_compressed(handle, **payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def cache_is_compatible(path, signature_text, canonical):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as payload:
            return (
                str(payload["signature"].item()) == signature_text
                and str(payload["canonical_smiles"].item()) == canonical
                and bool(payload["valid"].item()))
    except Exception:
        return False


def prepare_one(canonical, worker_args):
    canonical_generated, numbers, force_field, generated = generate_candidates(
        canonical, worker_args)
    # Optimize the normal lowest-energy candidate first.  Keep up to three
    # additional force-field conformers in memory, but touch them only if the
    # primary geometry cannot meet the strict EqV3 force threshold.  Thus the
    # common production path and its cost remain unchanged.
    rescue_args = SimpleNamespace(**vars(worker_args))
    rescue_args.max_opt_conformers = max(
        worker_args.max_opt_conformers,
        min(4, len(generated)),
    )
    candidate_pool = preselect_force_field_candidates(
        generated, numbers, rescue_args)
    candidates = candidate_pool[:worker_args.max_opt_conformers]
    return {
        "canonical": canonical_generated,
        "numbers": numbers,
        "force_field": force_field,
        "generated_count": len(generated),
        "candidates": candidates,
        "rescue_candidates": candidate_pool[worker_args.max_opt_conformers:],
        "optimized_count": len(candidates),
    }


def finish_one(prepared, cache_path, signature_text, calculator, predictor,
               worker_args, args):
    canonical_generated = prepared["canonical"]
    numbers = prepared["numbers"]
    force_field = prepared["force_field"]
    candidates = prepared["candidates"]
    selected = select_candidates(candidates, numbers, worker_args)
    if not selected:
        raise RuntimeError("No finite EqV3-optimized conformer")
    candidate = min(selected, key=lambda item: item.energy)
    if not candidate.converged and not args.allow_unconverged:
        raise RuntimeError(
            f"EqV3 optimization did not reach fmax={args.fmax}; "
            f"final fmax={candidate.final_fmax:.6f}")

    prediction = predictor(numbers, candidate.positions)
    if args.soft_mode_rounds:
        refined_items, refined_predictions = refine_soft_modes(
            [candidate], [prediction], numbers, calculator, predictor,
            worker_args)
        candidate, prediction = refined_items[0], refined_predictions[0]
        if not candidate.converged and not args.allow_unconverged:
            raise RuntimeError(
                "Soft-mode refinement produced an unconverged geometry: "
                f"final fmax={candidate.final_fmax:.6f}")
    if "raman_spectrum" not in prediction:
        raise RuntimeError("depolar checkpoint did not produce Raman spectrum")

    frequency = np.asarray(prediction["frequency"], dtype=np.float32)
    ir_intensity = np.asarray(
        prediction["mode_ir_intensity"], dtype=np.float32)
    raman_activity = np.asarray(
        prediction["mode_raman_activity"], dtype=np.float32)
    keep = (
        np.isfinite(frequency) & np.isfinite(ir_intensity)
        & np.isfinite(raman_activity) & (frequency >= 200.0)
        & (frequency <= 4200.0))
    if not keep.any():
        raise RuntimeError("No finite positive modes in [200, 4200] cm^-1")

    heavy_atoms = int(np.count_nonzero(numbers > 1))
    diagnostics = prediction["diagnostics"]
    atomic_savez(
        cache_path,
        signature=np.asarray(signature_text),
        valid=np.asarray(True),
        canonical_smiles=np.asarray(canonical_generated),
        atomic_numbers=np.asarray(numbers, dtype=np.int16),
        atomic_masses=atom_masses[
            torch.as_tensor(numbers, dtype=torch.long)].cpu().numpy().astype(np.float32),
        coordinates=np.asarray(candidate.positions, dtype=np.float32),
        ir=normalize_spectrum(prediction["ir_spectrum"]),
        raman=normalize_spectrum(prediction["raman_spectrum"]),
        mode_frequency=frequency[keep],
        mode_frequency_signed=frequency,
        mode_ir_intensity=np.clip(ir_intensity[keep], 0, None),
        mode_raman_activity=np.clip(raman_activity[keep], 0, None),
        mode_id=np.flatnonzero(keep).astype(np.int64),
        optimization_converged=np.asarray(candidate.converged),
        optimization_energy_eV=np.asarray(candidate.energy, dtype=np.float64),
        optimization_final_fmax_eV_A=np.asarray(
            candidate.final_fmax, dtype=np.float32),
        optimization_fire_steps=np.asarray(candidate.fire_steps, dtype=np.int32),
        optimization_lbfgs_steps=np.asarray(candidate.n_steps, dtype=np.int32),
        force_field=np.asarray(force_field),
        force_field_energy_kcal_mol=np.asarray(
            candidate.initial_energy, dtype=np.float32),
        generated_conformers=np.asarray(
            prepared["generated_count"], dtype=np.int32),
        optimized_conformers=np.asarray(
            prepared.get("optimized_count", len(candidates)), dtype=np.int32),
        n_imaginary=np.asarray(diagnostics["n_imaginary"], dtype=np.int32),
        min_signed_frequency_cm1=np.asarray(
            diagnostics["min_signed_frequency_cm-1"], dtype=np.float32),
        heavy_atom_count=np.asarray(heavy_atoms, dtype=np.int32),
        qme14s_heavy_atom_ood=np.asarray(heavy_atoms > 14),
        stage_a_graph_cutoff_A=np.asarray(
            args.stage_a_cutoff, dtype=np.float32),
        optimization_method=np.asarray(
            "batched_fire_deferred_lbfgs"
            if args.batched_opt else "ase_fire_lbfgs"),
    )


def build_one(canonical, cache_path, signature_text, calculator, predictor,
              worker_args, args):
    prepared = prepare_one(canonical, worker_args)
    optimize_candidates(
        prepared["candidates"], prepared["numbers"], calculator, worker_args)
    if (not any(item.converged for item in prepared["candidates"])
            and prepared["rescue_candidates"]):
        alternatives = prepared["rescue_candidates"]
        optimize_candidates(
            alternatives, prepared["numbers"], calculator, worker_args)
        prepared["optimized_count"] += len(alternatives)
        converged = [item for item in alternatives if item.converged]
        if converged:
            prepared["candidates"] = converged
    finish_one(
        prepared, cache_path, signature_text, calculator, predictor,
        worker_args, args)


def optimize_prepared_batch(prepared_items, optimizer, batch_size):
    """Optimize every selected conformer and update Candidate objects."""
    jobs = []
    for prepared in prepared_items:
        for candidate in prepared["candidates"]:
            jobs.append((prepared, candidate))
    for start in range(0, len(jobs), batch_size):
        chunk = jobs[start:start + batch_size]
        results = optimizer.run([
            FIREInput(
                atomic_numbers=prepared["numbers"],
                positions=candidate.positions,
            )
            for prepared, candidate in chunk
        ])
        for (_, candidate), result in zip(chunk, results):
            candidate.positions = result.positions
            candidate.energy = result.energy
            candidate.final_fmax = result.final_fmax
            candidate.converged = result.converged
            candidate.fire_steps = result.steps
            candidate.n_steps = 0


def refine_unconverged_lbfgs(
        prepared_items, calculator, args, show_progress=False):
    """Finish only batched-FIRE tail cases with serial ASE LBFGS."""
    attempted = converged = total_steps = 0
    iterable = prepared_items
    if show_progress:
        iterable = tqdm(
            prepared_items, desc="Deferred LBFGS fallback", leave=False)
    for prepared in iterable:
        numbers = prepared["numbers"]
        for candidate in prepared["candidates"]:
            if candidate.converged:
                continue
            attempted += 1
            try:
                atoms = Atoms(numbers=numbers, positions=candidate.positions)
                atoms.calc = calculator
                optimizer_cls = ForceOnlyLBFGS if not calculator._is_grad else LBFGS
                optimizer = optimizer_cls(atoms, logfile=None, use_line_search=False)
                optimizer.run(fmax=args.fmax, steps=args.max_steps)
                candidate.n_steps = int(optimizer.get_number_of_steps())
                total_steps += candidate.n_steps
                candidate.positions = atoms.positions.copy()
                candidate.energy = float(atoms.get_potential_energy())
                forces = atoms.get_forces()
                candidate.final_fmax = float(
                    np.linalg.norm(forces, axis=1).max())
                candidate.converged = candidate.final_fmax <= args.fmax
                converged += int(candidate.converged)
            except Exception:
                candidate.energy = math.nan
                candidate.converged = False
    return attempted, converged, total_steps


def rescue_with_alternate_conformers(
        prepared_items, optimizer, calculator, args):
    """Try alternate force-field conformers only after the primary fails."""
    rescue_pairs = []
    for prepared in prepared_items:
        if any(item.converged for item in prepared["candidates"]):
            continue
        alternatives = prepared.get("rescue_candidates", [])
        if not alternatives:
            continue
        temporary = {
            "numbers": prepared["numbers"],
            "candidates": alternatives,
        }
        rescue_pairs.append((prepared, temporary))
        prepared["optimized_count"] += len(alternatives)
    if not rescue_pairs:
        return 0, 0, 0, 0

    temporary_items = [temporary for _, temporary in rescue_pairs]
    try:
        optimize_prepared_batch(
            temporary_items, optimizer, getattr(args, "opt_batch_size", 1))
    except Exception:
        # Preserve per-molecule fault isolation for pathological graphs.
        for _, temporary in rescue_pairs:
            try:
                optimize_prepared_batch([temporary], optimizer, 1)
            except Exception:
                for candidate in temporary["candidates"]:
                    candidate.energy = math.nan
                    candidate.converged = False

    attempted, _, steps = refine_unconverged_lbfgs(
        temporary_items, calculator, args, show_progress=True)
    recovered = 0
    for prepared, temporary in rescue_pairs:
        converged = [
            item for item in temporary["candidates"]
            if item.converged and np.isfinite(item.energy)
        ]
        if converged:
            # Do not allow a lower-energy but unconverged primary candidate to
            # win selection over a valid alternate geometry.
            prepared["candidates"] = converged
            recovered += 1
    return len(rescue_pairs), recovered, attempted, steps


def optimize_single_molecule_strict(
        canonical, worker_args, optimizer, calculator, args):
    """Run the production FullML geometry policy for one canonical SMILES.

    The shared contract is ETKDG (with deterministic CoordGen rescue),
    MMFF/UFF, batched FIRE, deferred LBFGS, then alternate force-field
    conformers.  A result is returned only when the selected geometry meets
    the configured force threshold unless ``allow_unconverged`` is explicit.
    """
    prepared = prepare_one(canonical, worker_args)
    optimize_prepared_batch([prepared], optimizer, 1)
    fire_converged = any(
        item.converged for item in prepared["candidates"])

    if fire_converged:
        lbfgs_attempted = lbfgs_converged = lbfgs_steps = 0
    else:
        (lbfgs_attempted, lbfgs_converged,
         lbfgs_steps) = refine_unconverged_lbfgs(
            [prepared], calculator, args)

    (alternate_attempted, alternate_recovered,
     alternate_lbfgs_attempted, alternate_lbfgs_steps) = (
        rescue_with_alternate_conformers(
            [prepared], optimizer, calculator, args))

    selected = select_candidates(
        prepared["candidates"], prepared["numbers"], worker_args)
    if not selected:
        raise RuntimeError("No finite EqV3-optimized conformer")
    candidate = min(selected, key=lambda item: item.energy)
    if (not candidate.converged
            and not getattr(args, "allow_unconverged", False)):
        raise RuntimeError(
            f"Optimization did not reach fmax={args.fmax}; "
            f"final fmax={candidate.final_fmax:.6f}")

    trace = {
        "workflow_version": FULLML_GEOMETRY_POLICY_VERSION,
        "geometry_initialization": prepared["force_field"],
        "used_coordgen_fallback": prepared["force_field"].startswith(
            "CoordGen-jitter"),
        "fire_converged": bool(fire_converged),
        "lbfgs_fallback_attempted": int(lbfgs_attempted),
        "lbfgs_fallback_converged": int(lbfgs_converged),
        "lbfgs_fallback_steps": int(lbfgs_steps),
        "alternate_conformer_rescue_attempted": int(alternate_attempted),
        "alternate_conformer_rescue_recovered": int(alternate_recovered),
        "alternate_lbfgs_attempted": int(alternate_lbfgs_attempted),
        "alternate_lbfgs_steps": int(alternate_lbfgs_steps),
        "generated_conformers": int(prepared["generated_count"]),
        "optimized_conformers": int(prepared["optimized_count"]),
        "strict_fmax_eV_A": float(args.fmax),
    }
    return prepared, candidate, trace


def failure_record(key, canonical, error):
    return {
        "key": key,
        "canonical_smiles": canonical,
        "error": f"{type(error).__name__}: {error}",
    }


def process_cache(molecules, args, cache_dir, signature):
    keys = sorted(molecules)
    if not args.retry_failure_substring:
        keys = [
            key for position, key in enumerate(keys)
            if position % args.num_shards == args.shard_index]
    if args.limit_molecules:
        keys = keys[:args.limit_molecules]
    failure_path = cache_dir / f"failures_shard_{args.shard_index}.json"
    preserved_failures = []
    if args.retry_failure_substring:
        if not failure_path.is_file():
            raise FileNotFoundError(
                "--retry-failure-substring requires an existing failure "
                f"report: {failure_path}")
        previous_failures = json.loads(failure_path.read_text())
        selected_keys = {
            item["key"] for item in previous_failures
            if args.retry_failure_substring in item.get("error", "")}
        preserved_failures = [
            item for item in previous_failures
            if item["key"] not in selected_keys]
        # Filter before opening any cached NPZ files. A targeted retry should
        # not decompress and validate the complete production cache.
        keys = [key for key in keys if key in selected_keys]
    signature_text = json.dumps(signature, sort_keys=True)
    pending = [
        key for key in keys
        if args.overwrite_cache or not cache_is_compatible(
            cache_dir / f"{key}.npz", signature_text, molecules[key])]
    print(json.dumps({
        "shard": f"{args.shard_index}/{args.num_shards}",
        "assigned_molecules": len(keys),
        "cached": len(keys) - len(pending),
        "pending": len(pending),
    }, indent=2))
    if not pending or args.dry_run:
        return []

    device = torch.device(args.device)
    calculator = make_relaxation_calculator(args, device)
    worker_args = conformer_args(args)
    predictor = SpectrumPredictor(worker_args, device)
    failures = []
    if args.batched_opt:
        evaluator = make_batch_evaluator(calculator, args, device)
        optimizer = BatchedFIREOptimizer(
            evaluator=evaluator,
            device=device,
            fmax=args.fmax,
            max_steps=args.batched_fire_steps,
        )
        timing = {"prepare_seconds": 0.0, "optimize_seconds": 0.0,
                  "lbfgs_fallback_seconds": 0.0,
                  "alternate_conformer_rescue_seconds": 0.0,
                  "frequency_and_write_seconds": 0.0}
        completed = 0
        converged = 0
        fire_steps = []
        fallback_attempted = 0
        fallback_converged = 0
        fallback_steps = 0
        alternate_rescue_attempted = 0
        alternate_rescue_recovered = 0
        fallback_queue = []

        def finalize(prepared_items):
            nonlocal completed, converged
            timestamp = time.perf_counter()
            for prepared in prepared_items:
                key = prepared["key"]
                canonical = molecules[key]
                try:
                    if "optimization_error" in prepared:
                        raise prepared["optimization_error"]
                    finish_one(
                        prepared, cache_dir / f"{key}.npz", signature_text,
                        calculator, predictor, worker_args, args)
                    completed += 1
                    valid_candidates = [
                        item for item in prepared["candidates"]
                        if np.isfinite(item.energy)]
                    if valid_candidates:
                        best = min(
                            valid_candidates, key=lambda item: item.energy)
                        converged += int(best.converged)
                        fire_steps.append(best.fire_steps)
                except Exception as error:
                    failure = failure_record(key, canonical, error)
                    failures.append(failure)
                    tqdm.write(f"FAILED {key}: {failure['error']}")
                    if args.fail_fast:
                        raise
                    if args.overwrite_cache:
                        traceback.print_exc()
            timing["frequency_and_write_seconds"] += (
                time.perf_counter() - timestamp)

        progress = tqdm(total=len(pending), desc=f"EqV3 batched shard {args.shard_index}")
        for start in range(0, len(pending), args.opt_batch_size):
            chunk_keys = pending[start:start + args.opt_batch_size]
            prepared_items = []
            timestamp = time.perf_counter()
            for key in chunk_keys:
                canonical = molecules[key]
                try:
                    prepared = prepare_one(canonical, worker_args)
                    prepared["key"] = key
                    prepared_items.append(prepared)
                except Exception as error:
                    failure = failure_record(key, canonical, error)
                    failures.append(failure)
                    tqdm.write(f"FAILED {key}: {failure['error']}")
                    if args.fail_fast:
                        raise
            timing["prepare_seconds"] += time.perf_counter() - timestamp
            timestamp = time.perf_counter()
            try:
                optimize_prepared_batch(
                    prepared_items, optimizer, args.opt_batch_size)
            except Exception as error:
                if args.fail_fast:
                    raise
                # A batched model error does not identify one molecule. Retry
                # separately so a single pathological graph cannot lose a batch.
                for prepared in prepared_items:
                    try:
                        optimize_prepared_batch([prepared], optimizer, 1)
                    except Exception as single_error:
                        prepared["optimization_error"] = single_error
            timing["optimize_seconds"] += time.perf_counter() - timestamp
            ready_items = []
            for prepared in prepared_items:
                if "optimization_error" in prepared:
                    ready_items.append(prepared)
                elif any(
                        not candidate.converged
                        for candidate in prepared["candidates"]):
                    fallback_queue.append(prepared)
                else:
                    ready_items.append(prepared)
            finalize(ready_items)
            progress.update(len(chunk_keys))
            progress.set_postfix(
                completed=completed,
                fallback_queued=len(fallback_queue),
                fire_steps=(f"{np.mean(fire_steps):.1f}"
                            if fire_steps else "n/a"))
        progress.close()

        # Do not interrupt the high-throughput FIRE stream with serial work.
        # Tail molecules are refined only after every regular batch is done.
        timestamp = time.perf_counter()
        attempted, recovered, steps = refine_unconverged_lbfgs(
            fallback_queue, calculator, args, show_progress=True)
        timing["lbfgs_fallback_seconds"] += time.perf_counter() - timestamp
        fallback_attempted += attempted
        fallback_converged += recovered
        fallback_steps += steps
        timestamp = time.perf_counter()
        (alternate_rescue_attempted, alternate_rescue_recovered,
         alternate_lbfgs_attempted, alternate_lbfgs_steps) = (
            rescue_with_alternate_conformers(
                fallback_queue, optimizer, calculator, args))
        timing["alternate_conformer_rescue_seconds"] += (
            time.perf_counter() - timestamp)
        fallback_attempted += alternate_lbfgs_attempted
        fallback_steps += alternate_lbfgs_steps
        finalize(fallback_queue)
        total_seconds = sum(timing.values())
        timing.update({
            "completed_molecules": completed,
            "failed_molecules": len(failures),
            "converged_molecules": converged,
            "mean_fire_steps": float(np.mean(fire_steps)) if fire_steps else None,
            "lbfgs_fallback_attempted": fallback_attempted,
            "lbfgs_fallback_converged": fallback_converged,
            "lbfgs_fallback_steps": fallback_steps,
            "alternate_conformer_rescue_attempted": (
                alternate_rescue_attempted),
            "alternate_conformer_rescue_recovered": (
                alternate_rescue_recovered),
            "wall_seconds": total_seconds,
            "molecules_per_second": completed / max(total_seconds, 1e-12),
        })
        print("Batched optimization timing:")
        print(json.dumps(timing, indent=2))
        failure_path.write_text(
            json.dumps(preserved_failures + failures, indent=2) + "\n")
        return failures

    for key in tqdm(pending, desc=f"EqV3 full-ML shard {args.shard_index}"):
        canonical = molecules[key]
        try:
            build_one(
                canonical, cache_dir / f"{key}.npz", signature_text,
                calculator, predictor, worker_args, args)
        except Exception as error:
            failure = failure_record(key, canonical, error)
            failures.append(failure)
            tqdm.write(f"FAILED {key}: {failure['error']}")
            if args.fail_fast:
                raise
            if args.overwrite_cache:
                traceback.print_exc()
    failure_path.write_text(
        json.dumps(preserved_failures + failures, indent=2) + "\n")
    return failures


def load_cached(cache_path, signature_text, canonical):
    if not cache_is_compatible(cache_path, signature_text, canonical):
        return None
    with np.load(cache_path, allow_pickle=False) as payload:
        return {name: payload[name].copy() for name in payload.files}


def transformed_record(record, cached, key):
    item = dict(record)
    is_v3 = str(item.get("schema_version", "")).startswith(
        "harmospec-v3.")
    for name in DFT_ONLY_KEYS:
        item.pop(name, None)
    if cached is None:
        if is_v3:
            points = len(np.asarray(
                record["harmonic_spectrum"]).reshape(-1))
            item["harmonic_spectrum"] = np.zeros(
                points, dtype=np.float32)
        else:
            points = len(np.asarray(record["ir"]).reshape(-1))
            item["ir"] = np.zeros(points, dtype=np.float32)
            item["raman"] = np.zeros(points, dtype=np.float32)
        for name in (
                "mode_frequency", "mode_ir_intensity",
                "mode_raman_activity", "mode_id", "atomic_numbers",
                "atomic_masses", "coordinates"):
            item.pop(name, None)
        item["full_ml_valid"] = False
    else:
        if is_v3:
            modality = item.get("modality")
            if modality not in {"ir", "raman"}:
                raise ValueError(
                    f"Invalid HarmoSpec-v3 modality {modality!r}")
            item["harmonic_spectrum"] = np.asarray(
                cached[modality], dtype=np.float32)
        else:
            for name in (
                    "atomic_numbers", "atomic_masses", "coordinates", "ir",
                    "raman", "mode_frequency", "mode_ir_intensity",
                    "mode_raman_activity", "mode_id"):
                item[name] = cached[name]
        item.update({
            "full_ml_valid": True,
            "eqv3_optimization_converged": bool(
                cached["optimization_converged"].item()),
            "eqv3_optimization_energy_eV": float(
                cached["optimization_energy_eV"].item()),
            "eqv3_optimization_final_fmax_eV_A": float(
                cached["optimization_final_fmax_eV_A"].item()),
            "eqv3_optimization_fire_steps": int(
                cached["optimization_fire_steps"].item()),
            "eqv3_optimization_lbfgs_steps": int(
                cached["optimization_lbfgs_steps"].item()),
            "eqv3_frequency_n_imaginary": int(cached["n_imaginary"].item()),
            "eqv3_frequency_min_signed_cm1": float(
                cached["min_signed_frequency_cm1"].item()),
            "initial_geometry_method": str(cached["force_field"].item()),
            "initial_force_field_energy_kcal_mol": float(
                cached["force_field_energy_kcal_mol"].item()),
            "generated_conformer_count": int(
                cached["generated_conformers"].item()),
            "eqv3_optimized_conformer_count": int(
                cached["optimized_conformers"].item()),
            "eqv3_optimization_method": str(
                cached["optimization_method"].item()),
            "qme14s_heavy_atom_ood": bool(
                cached["qme14s_heavy_atom_ood"].item()),
            "stage_a_graph_cutoff_A": float(
                cached["stage_a_graph_cutoff_A"].item()),
        })
        if not is_v3:
            item["eqv3_mode_frequency_signed"] = cached[
                "mode_frequency_signed"]
    item.update({
        "full_ml_molecule_key": key,
        "geometry_source": "rdkit_etkdg_forcefield_eqv3_optimized",
        "predicted_spectrum_source": "eqv3_from_eqv3_optimized_geometry",
        "full_ml_pipeline_version": CACHE_VERSION,
    })
    return item


def write_split(source, target, cache_dir, signature_text, overwrite,
                allow_failures, fallback=None):
    incomplete = Path(str(target) + ".incomplete")
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {target}")
    for path in (target, incomplete):
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    source_env = lmdb.open(
        str(source), subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False)
    with source_env.begin() as source_transaction:
        length = int(pickle.loads(source_transaction.get(b"length")))
    env = lmdb.open(
        str(incomplete), subdir=False,
        map_size=max(1 << 30, length * 350_000), meminit=False)
    failed = 0
    try:
        with source_env.begin() as source_transaction, env.begin(write=True) as transaction:
            transaction.put(b"length", pickle.dumps(length))
            for index in tqdm(range(length), desc=f"Write {target.stem}"):
                raw = source_transaction.get(str(index).encode("ascii"))
                if raw is None:
                    raise KeyError(f"Missing LMDB record {index} in {source}")
                record = pickle.loads(raw)
                canonical = canonical_smiles(record)
                key = molecule_key(canonical)
                cached = load_cached(
                    cache_dir / f"{key}.npz", signature_text, canonical)
                used_fallback = cached is None and fallback is not None and key in fallback['keys']
                if used_fallback:
                    cached = load_cached(fallback['directory'] / f'{key}.npz',
                                         fallback['signature_text'], canonical)
                if cached is None:
                    failed += 1
                    if not allow_failures:
                        raise RuntimeError(
                            f"Missing/incompatible cache for {key} ({canonical})")
                item = transformed_record(record, cached, key)
                if fallback is not None:
                    item['eqv3_force_source'] = 'gradient_fallback' if used_fallback else 'direct'
                    if used_fallback:
                        item['eqv3_force_fallback_reason'] = fallback['reasons'][key]
                transaction.put(
                    str(index).encode("ascii"),
                    pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL))
        env.sync()
    finally:
        env.close()
        source_env.close()
    os.replace(incomplete, target)
    lock = Path(str(incomplete) + "-lock")
    if lock.exists():
        lock.unlink()
    return failed


def assemble_dataset(source_dir, split_paths, record_counts, molecules, args,
                     cache_dir, signature):
    output_dir = args.data_root / args.output_ds
    output_dir.mkdir(parents=True, exist_ok=True)
    signature_text = json.dumps(signature, sort_keys=True)
    from concurrent.futures import ThreadPoolExecutor
    def inspect_cache(entry):
        key, canonical = entry
        return key, cache_is_compatible(cache_dir / f'{key}.npz', signature_text, canonical)
    with ThreadPoolExecutor(max_workers=8) as pool:
        missing = [key for key, valid in tqdm(
            pool.map(inspect_cache, molecules.items()), total=len(molecules),
            desc='Check molecule caches') if not valid]
    fallback = None
    fallback_dir = getattr(args, 'gradient_fallback_cache', None)
    if fallback_dir is not None:
        if not args.assemble_only or signature.get('force_protocol') != 'independent-direct-force-terminal-energy-v1':
            raise ValueError('Gradient fallback requires assemble-only and a direct-force primary cache')
        gs = json.loads((fallback_dir / 'pipeline_signature.json').read_text())
        if gs.get('force_protocol') or 'energy_forces' not in gs['checkpoints']:
            raise ValueError('Fallback cache must use gradient energy-forces')
        for field in ('pipeline', 'grid', 'frequency_scale', 'ir_fwhm_cm1', 'raman_fwhm_cm1',
                      'temperature_k', 'raman_wavelength_nm', 'stage_a_graph_cutoff_A'):
            if gs[field] != signature[field]:
                raise ValueError(f'Fallback protocol mismatch: {field}')
        for task in ('Hi', 'Hij', 'dedipole', 'depolar'):
            if gs['checkpoints'][task] != signature['checkpoints'][task]:
                raise ValueError(f'Fallback tensor checkpoint mismatch: {task}')
        reasons = {}
        for report in cache_dir.glob('failures_shard_*.json'):
            reasons.update({r['key']: r['error'] for r in json.loads(report.read_text())})
        gst = json.dumps(gs, sort_keys=True)
        for key in missing:
            if key not in reasons:
                raise ValueError(f'No recorded failure for fallback molecule {key}')
            c = load_cached(fallback_dir / f'{key}.npz', gst, molecules[key])
            if c is None or not bool(c['optimization_converged']) or not np.isfinite(float(c['optimization_final_fmax_eV_A'])) or float(c['optimization_final_fmax_eV_A']) > signature['fmax_eV_A']:
                raise ValueError(f'Invalid or unconverged fallback cache: {key}')
            for modality in ('ir', 'raman'):
                if c[modality].shape != (1024,) or not np.isfinite(c[modality]).all():
                    raise ValueError(f'Invalid fallback spectrum: {key}/{modality}')
        fallback = dict(directory=fallback_dir, signature_text=gst, keys=set(missing), reasons=reasons)
    if missing and fallback is None and not args.allow_failures:
        raise RuntimeError(
            f"Cannot assemble: {len(missing)}/{len(molecules)} molecule caches "
            "are missing or incompatible. Re-run cache shards first.")

    failed_records = {}
    for split, source in split_paths.items():
        failed_records[split] = write_split(
            source, output_dir / f"{split}.lmdb", cache_dir,
            signature_text, args.overwrite_dataset, args.allow_failures, fallback)
    for name in METADATA_FILES:
        source = source_dir / name
        if source.exists():
            shutil.copy2(source, output_dir / name)

    ood = converged = imaginary = 0
    for key, canonical in molecules.items():
        cached = load_cached(cache_dir / f"{key}.npz", signature_text, canonical)
        if cached is None and fallback is not None and key in fallback['keys']:
            cached = load_cached(fallback_dir / f'{key}.npz', fallback['signature_text'], canonical)
        if cached is None:
            continue
        ood += int(cached["qme14s_heavy_atom_ood"].item())
        converged += int(cached["optimization_converged"].item())
        imaginary += int(cached["n_imaginary"].item() > 0)
    manifest = {
        "dataset": args.output_ds,
        "source_dataset": args.ds,
        "pipeline": signature,
        "records": record_counts,
        "included_splits": list(split_paths),
        "evaluation_only": set(split_paths) != set(SPLITS),
        "unique_molecules": len(molecules),
        "missing_molecule_caches": 0 if fallback is not None else len(missing),
        "failed_records": failed_records,
        "optimization_converged_molecules": converged,
        "molecules_with_predicted_imaginary_modes": imaginary,
        "qme14s_heavy_atom_ood_molecules": ood,
        "qme14s_heavy_atom_ood_fraction": ood / max(len(molecules), 1),
        "split_identity": "record order and train/val/test membership preserved",
    }
    if fallback is not None:
        manifest['force_policy'] = 'direct-force primary with explicit gradient-force cache fallback; no DFT fallback'
        manifest['direct_force_molecules'] = len(molecules) - len(missing)
        manifest['gradient_fallback'] = dict(cache_dir=str(fallback_dir.resolve()), pipeline=gs,
            molecules=len(missing), molecule_keys=sorted(missing),
            failure_reasons={k: reasons[k] for k in sorted(missing)},
            timing_note='Reused cached results; assembly time is not deployment latency. Include failed direct attempts and gradient rescue in deployment timing.')
    (output_dir / "full_ml_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def _synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _benchmark_records(source_path, count, molecule_csv=None):
    """Select unique molecules without timing source-dataset I/O.

    A CSV cohort is useful when an external method is available for only a
    strict subset of a split.  Selection is performed by canonical molecular
    identity and therefore cannot duplicate records with different metadata.
    """
    requested_keys = None
    requested_order = None
    if molecule_csv is not None:
        cohort = pd.read_csv(molecule_csv)
        if "canonical_smiles" not in cohort.columns:
            raise ValueError(
                f"{molecule_csv} has no canonical_smiles column")
        if "usable" in cohort.columns:
            usable = cohort["usable"].map(
                lambda value: str(value).strip().lower()
                in {"1", "true", "t", "yes"})
            cohort = cohort[usable]
        requested_order = []
        for value in cohort["canonical_smiles"]:
            canonical = canonical_smiles({"canonical_smiles": value})
            key = molecule_key(canonical)
            if key not in requested_order:
                requested_order.append(key)
        requested_keys = set(requested_order)

    selected_by_key, seen = {}, set()
    env = lmdb.open(
        str(source_path), subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False)
    try:
        with env.begin() as transaction:
            length = int(pickle.loads(transaction.get(b"length")))
            for index in range(length):
                raw = transaction.get(str(index).encode("ascii"))
                if raw is None:
                    raise KeyError(f"Missing LMDB record {index} in {source_path}")
                canonical = canonical_smiles(pickle.loads(raw))
                key = molecule_key(canonical)
                if key in seen:
                    continue
                seen.add(key)
                if requested_keys is not None and key not in requested_keys:
                    continue
                selected_by_key[key] = {
                    "record_index": index,
                    "key": key,
                    "canonical": canonical,
                }
                if requested_keys is None and len(selected_by_key) == count:
                    break
    finally:
        env.close()
    expected = len(requested_keys) if requested_keys is not None else count
    if len(selected_by_key) < expected:
        missing = (
            sorted(requested_keys.difference(selected_by_key))[:5]
            if requested_keys is not None else [])
        raise ValueError(
            f"Requested {expected} unique molecules, found "
            f"{len(selected_by_key)} in {source_path}; missing={missing}")
    if requested_order is not None:
        return [selected_by_key[key] for key in requested_order]
    return list(selected_by_key.values())


def _warm_stage_a(evaluator, predictor, worker_args, steps, device):
    """Compile/allocate Stage-A kernels before any benchmark timer starts."""
    dummy = prepare_one("CC", worker_args)
    candidate = dummy["candidates"][0]
    numbers = torch.as_tensor(dummy["numbers"], dtype=torch.long, device=device)
    positions = torch.as_tensor(
        candidate.positions, dtype=torch.float32, device=device)
    for _ in range(steps):
        evaluator([numbers], [positions])
        predictor(dummy["numbers"], candidate.positions)
    _synchronize(device)


def _predict_optimized(prepared, predictor, args, device):
    """Render harmonic spectra from the best converged optimized candidate."""
    selected = select_candidates(
        prepared["candidates"], prepared["numbers"], conformer_args(args))
    if not selected:
        raise RuntimeError("No finite EqV3-optimized conformer")
    candidate = min(selected, key=lambda item: item.energy)
    if not candidate.converged and not args.allow_unconverged:
        raise RuntimeError(
            f"EqV3 optimization did not reach fmax={args.fmax}; "
            f"final fmax={candidate.final_fmax:.6f}")
    _synchronize(device)
    started = time.perf_counter()
    prediction = predictor(prepared["numbers"], candidate.positions)
    _synchronize(device)
    elapsed = time.perf_counter() - started
    if "raman_spectrum" not in prediction:
        raise RuntimeError("depolar checkpoint did not produce Raman spectrum")
    return {
        "ir": normalize_spectrum(prediction["ir_spectrum"]),
        "raman": normalize_spectrum(prediction["raman_spectrum"]),
    }, elapsed


def benchmark_warm_end_to_end(args):
    """Benchmark uncached warm SMILES -> EqV3 -> HarmoNet IR+Raman inference."""
    from regression_eval import load_model as load_stage_b_model
    from utils.spectral_postprocessing import smooth_prediction, validate_sg

    window, order = args.benchmark_sg_window, args.benchmark_sg_order
    validate_sg(window, order)

    device = torch.device(args.device)
    source_dir = args.data_root / args.ds
    source_path = source_dir / f"{args.benchmark_split}.lmdb"
    records = _benchmark_records(
        source_path, args.benchmark_molecules, args.benchmark_molecule_csv)
    worker_args = conformer_args(args)

    # All checkpoint loading is intentionally outside the benchmark.  This is
    # a steady-state deployment benchmark, not a process-startup benchmark.
    calculator = make_relaxation_calculator(args, device)
    predictor = SpectrumPredictor(worker_args, device)
    evaluator = make_batch_evaluator(calculator, args, device)
    optimizer = BatchedFIREOptimizer(
        evaluator=evaluator, device=device, fmax=args.fmax,
        max_steps=args.batched_fire_steps)
    harmonet = load_stage_b_model(args.harmonet_ckpt, device).eval()

    _warm_stage_a(
        evaluator, predictor, worker_args,
        args.benchmark_warmup_steps, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    timing = {
        "conformer_and_force_field_seconds": 0.0,
        "eqv3_optimization_seconds": 0.0,
        "lbfgs_fallback_seconds": 0.0,
        "alternate_conformer_rescue_seconds": 0.0,
        "eqv3_frequency_and_physics_seconds": 0.0,
        "harmonet_preprocess_seconds": 0.0,
        "harmonet_model_seconds": 0.0,
    }
    failures = []
    prepared_items = []
    started = time.perf_counter()
    for record in tqdm(records, desc="Warm benchmark: ETKDG/MMFF"):
        try:
            prepared = prepare_one(record["canonical"], worker_args)
            prepared.update(record)
            prepared_items.append(prepared)
        except Exception as error:
            failures.append(failure_record(
                record["key"], record["canonical"], error))
    timing["conformer_and_force_field_seconds"] = time.perf_counter() - started

    fallback_queue, ready_items = [], []
    _synchronize(device)
    started = time.perf_counter()
    for offset in tqdm(
            range(0, len(prepared_items), args.opt_batch_size),
            desc="Warm benchmark: batched FIRE"):
        chunk = prepared_items[offset:offset + args.opt_batch_size]
        try:
            optimize_prepared_batch(chunk, optimizer, args.opt_batch_size)
        except Exception as error:
            if args.fail_fast:
                raise
            for prepared in chunk:
                try:
                    optimize_prepared_batch([prepared], optimizer, 1)
                except Exception as single_error:
                    prepared["optimization_error"] = single_error
        for prepared in chunk:
            if "optimization_error" in prepared:
                failures.append(failure_record(
                    prepared["key"], prepared["canonical"],
                    prepared["optimization_error"]))
            elif any(
                    not candidate.converged
                    for candidate in prepared["candidates"]):
                fallback_queue.append(prepared)
            else:
                ready_items.append(prepared)
    _synchronize(device)
    timing["eqv3_optimization_seconds"] = time.perf_counter() - started

    _synchronize(device)
    started = time.perf_counter()
    refine_unconverged_lbfgs(
        fallback_queue, calculator, args, show_progress=True)
    _synchronize(device)
    timing["lbfgs_fallback_seconds"] = time.perf_counter() - started
    _synchronize(device)
    started = time.perf_counter()
    rescue_with_alternate_conformers(
        fallback_queue, optimizer, calculator, args)
    _synchronize(device)
    timing["alternate_conformer_rescue_seconds"] = (
        time.perf_counter() - started)
    ready_items.extend(fallback_queue)

    successful = []
    for prepared in tqdm(ready_items, desc="Warm benchmark: EqV3 frequency"):
        try:
            spectra, elapsed = _predict_optimized(
                prepared, predictor, args, device)
            timing["eqv3_frequency_and_physics_seconds"] += elapsed
            successful.append((prepared, spectra))
        except Exception as error:
            failures.append(failure_record(
                prepared["key"], prepared["canonical"], error))
    stage_a_peak_mib = (
        torch.cuda.max_memory_allocated(device) / 2 ** 20
        if device.type == "cuda" else 0.0)
    if not successful:
        raise RuntimeError("Every molecule failed before HarmoNet inference")

    # Reuse the production data conversion and metadata contract, replacing
    # only the harmonic theory channels with the spectra produced in memory.
    source_dataset = ExpSpecDataset(str(source_path))
    collater = MetadataCollater(source_dir)
    stage_b_samples = []
    started = time.perf_counter()
    for prepared, spectra in successful:
        base = source_dataset[prepared["record_index"]]
        base.ir = torch.from_numpy(spectra["ir"]).reshape(1, -1)
        base.raman = torch.from_numpy(spectra["raman"]).reshape(1, -1)
        # One shared Stage-A calculation emits both requested experimental
        # modalities.  Their two HarmoNet forwards are batched together.
        for modality in (0, 1):
            sample = base.clone()
            sample.modality = torch.tensor(modality, dtype=torch.long)
            stage_b_samples.append(sample)
    batches = [
        collater(stage_b_samples[start:start + args.benchmark_stage_b_batch_size])
        for start in range(
            0, len(stage_b_samples), args.benchmark_stage_b_batch_size)
    ]
    timing["harmonet_preprocess_seconds"] = time.perf_counter() - started

    first_batch = batches[0].to(device)
    with torch.inference_mode():
        for _ in range(args.benchmark_warmup_steps):
            warm = harmonet(first_batch, return_loss=False)
            if window:
                smooth_prediction(warm["hidden_states"].cpu().numpy().reshape(-1, 1024), window, order)
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    outputs = 0
    post_seconds = 0.0
    with torch.inference_mode():
        for batch in batches:
            batch = batch.to(device)
            prediction = harmonet(batch, return_loss=False)["hidden_states"]
            outputs += int(prediction.shape[0])
            if window:
                _synchronize(device)
                post_start = time.perf_counter()
                filtered = smooth_prediction(prediction.cpu().numpy().reshape(-1, 1024), window, order)
                if not np.isfinite(filtered).all():
                    raise ValueError("Nonfinite postprocessed spectrum")
                post_seconds += time.perf_counter() - post_start
    _synchronize(device)
    timing["harmonet_model_seconds"] = time.perf_counter() - started - post_seconds
    if window:
        timing["harmonet_d2h_and_savgol_seconds"] = post_seconds
    stage_b_peak_mib = (
        torch.cuda.max_memory_allocated(device) / 2 ** 20
        if device.type == "cuda" else 0.0)

    completed = len(successful)
    compute_seconds = sum(timing.values())
    result = {
        "benchmark": "warm_smiles_to_experimental_ir_and_raman",
        "measurement_protocol": (
            "single_molecule_serial_latency"
            if args.opt_batch_size == 1
            and args.benchmark_stage_b_batch_size == 1
            else "batched_amortized_throughput"
        ),
        "cold_start_included": False,
        "cache_used": False,
        "cohort_selection_lmdb_scan_included": False,
        "stage_b_source_record_read_included": True,
        "intermediate_theory_disk_io_included": False,
        "source_dataset": args.ds,
        "source_split": args.benchmark_split,
        "requested_molecules": len(records),
        "completed_molecules": completed,
        "failed_molecules": len(failures),
        "experimental_spectra_emitted": outputs,
        "timing_seconds": timing,
        "warm_end_to_end_seconds": compute_seconds,
        "seconds_per_molecule_for_both_modalities": (
            compute_seconds / completed),
        "molecules_per_second": completed / compute_seconds,
        "experimental_spectra_per_second": outputs / compute_seconds,
        "stage_a_peak_gpu_mib": stage_a_peak_mib,
        "stage_b_peak_gpu_mib": stage_b_peak_mib,
        "configuration": {
            "opt_batch_size": args.opt_batch_size,
            "stage_b_batch_size": args.benchmark_stage_b_batch_size,
            "warmup_steps": args.benchmark_warmup_steps,
            "savgol_window": window,
            "savgol_order": order,
            "benchmark_molecule_csv": (
                str(args.benchmark_molecule_csv.resolve())
                if args.benchmark_molecule_csv is not None else None),
            "stage_a_cutoff_A": args.stage_a_cutoff,
            "num_conformers": args.num_conformers,
            "max_opt_conformers": args.max_opt_conformers,
            "harmonet_checkpoint": str(args.harmonet_ckpt.resolve()),
            "stage_a_checkpoints": checkpoint_signature(args),
        },
        "hardware": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "device": str(device),
            "gpu": (torch.cuda.get_device_name(device)
                    if device.type == "cuda" else None),
        },
        "failures": failures,
    }
    args.benchmark_output.parent.mkdir(parents=True, exist_ok=True)
    args.benchmark_output.write_text(json.dumps(result, indent=2) + "\n")
    print("Warm end-to-end benchmark:")
    print(json.dumps(result, indent=2))
    print(f"Wrote {args.benchmark_output}")
    return result


def main():
    args = parse_args()
    validate_args(args)
    if args.benchmark_warm:
        benchmark_warm_end_to_end(args)
        return
    args.cache_dir = args.cache_dir or (
        args.data_root / f"{args.output_ds}_molecule_cache")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if args.retry_failure_substring:
        failure_path = (
            args.cache_dir / f"failures_shard_{args.shard_index}.json")
        if not failure_path.is_file():
            raise FileNotFoundError(failure_path)
        selected = [
            item for item in json.loads(failure_path.read_text())
            if args.retry_failure_substring in item.get("error", "")
        ]
        molecules = {
            item["key"]: item["canonical_smiles"] for item in selected}
        source_dir = args.data_root / args.ds
        split_paths = {}
        record_counts = {}
        molecule_counts = {}
    else:
        (source_dir, split_paths, record_counts, molecules,
         molecule_counts) = collect_source(args)
    if args.retry_missing_from_cache:
        primary_cache = args.retry_missing_from_cache
        signature_path = primary_cache / "pipeline_signature.json"
        if not signature_path.is_file():
            raise FileNotFoundError(signature_path)
        primary_signature = json.loads(signature_path.read_text())
        if primary_signature.get("force_protocol") != "independent-direct-force-terminal-energy-v1":
            raise ValueError("Primary cache must use independent direct forces")
        primary_text = json.dumps(primary_signature, sort_keys=True)
        failures = {}
        for report in primary_cache.glob("failures_shard_*.json"):
            for item in json.loads(report.read_text()):
                failures[item["key"]] = item["error"]
        missing = {
            key: canonical for key, canonical in molecules.items()
            if not cache_is_compatible(primary_cache / f"{key}.npz", primary_text, canonical)
        }
        unreported = set(missing) - failures.keys()
        if unreported:
            raise ValueError(
                f"{len(unreported)} primary-cache misses lack failure reports; "
                "refusing unbounded fallback")
        molecules = missing
    print(json.dumps({
        "source_records": record_counts,
        "unique_molecules": len(molecules),
        "unique_molecules_by_split": molecule_counts,
        "targeted_retry": bool(args.retry_failure_substring or args.retry_missing_from_cache),
        "primary_cache_for_missing": (
            str(args.retry_missing_from_cache) if args.retry_missing_from_cache else None),
        "cache_dir": str(args.cache_dir),
        "output_dir": str(args.data_root / args.output_ds),
    }, indent=2))

    signature = None
    if args.assemble_only:
        manifest_path = args.cache_dir / "pipeline_signature.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing cache signature: {manifest_path}")
        signature = json.loads(manifest_path.read_text())
    elif not args.dry_run:
        signature = pipeline_signature(args)
        signature_path = args.cache_dir / "pipeline_signature.json"
        signature_text = json.dumps(signature, indent=2, sort_keys=True) + "\n"
        if signature_path.exists() and signature_path.read_text() != signature_text:
            if not args.overwrite_cache:
                raise RuntimeError(
                    "Cache pipeline signature changed; use a new --cache-dir or "
                    "pass --overwrite-cache")
        signature_path.write_text(signature_text)

    if not args.assemble_only:
        process_cache(molecules, args, args.cache_dir, signature or {})
    if not args.cache_only and not args.dry_run:
        assemble_dataset(
            source_dir, split_paths, record_counts, molecules, args,
            args.cache_dir, signature)


if __name__ == "__main__":
    main()
