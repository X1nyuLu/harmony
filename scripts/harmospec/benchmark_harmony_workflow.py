#!/usr/bin/env python3
"""Benchmark the warm, uncached 2D-SMILES -> experimental-IR workflow.

The benchmark uses the same fixed gas-phase IR cohort as the historical DFT
timing and end-to-end graph baselines.  Every timed call contains exactly one
molecule and executes the production path without intermediate disk caches::

    canonical SMILES -> ETKDG/MMFF(UFF) -> EqV3 FIRE (+ LBFGS fallback)
      -> EqV3 Hi/Hij/dedipole/depolar -> harmonic IR/Raman
      -> graph + scientific metadata -> HarmoNet -> SG post-processing

Checkpoint loading, source-LMDB reads, and CUDA first-use initialization are
excluded.  The script saves per-molecule timings, spectra, and evaluation-
aligned cosine similarities so runtime and accuracy remain strictly paired.
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import random
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import lmdb
import numpy as np
import pandas as pd
import torch
from rdkit import Chem


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from physical_validation.harmony_calculator import HarmonyCalculator
from utils.spectral_postprocessing import smooth_prediction, validate_sg, DEFAULT_SG_WINDOW, DEFAULT_SG_ORDER
from regression_eval import load_model
from scripts.conformers.batched_fire import (
    BatchedFIREOptimizer,
    EqV3BatchEvaluator,
)
from scripts.conformers.generate import SpectrumPredictor, select_candidates
from scripts.harmospec.build_full_ml_dataset import (
    conformer_args,
    normalize_spectrum,
    optimize_prepared_batch,
    prepare_one,
    refine_unconverged_lbfgs,
    rescue_with_alternate_conformers,
    make_relaxation_calculator,
    make_batch_evaluator,
)
from scripts.harmospec.predict_smiles import (
    DEFAULT_CHECKPOINTS,
    graph_sample,
    resolve_force_checkpoints,
)
from scripts.harmospec.summarize_gas_ir_accuracy import spectrum_cosine
from utils.metadata import MetadataCollater


DEFAULT_TIMING_CSV = Path("md_runs/gas_ir_v3_test_cp2k_45/manifest.csv")
DEFAULT_OUTPUT_DIR = Path(
    "results/gas_phase_benchmark/v3_common_45/harmony_direct_force_workflow"
)
DEFAULT_HARMONET_CHECKPOINT = DEFAULT_CHECKPOINTS["harmonet"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ds", default="harmospec-v3")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--timing-csv", type=Path, default=DEFAULT_TIMING_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Debug only; omit for the fixed 45")
    parser.add_argument("--fail-fast", action="store_true")

    parser.add_argument(
        "--energy-forces-ckpt", default=None
    )
    parser.add_argument("--energy-ckpt")
    parser.add_argument("--force-ckpt")
    parser.add_argument("--Hi-ckpt", default=str(DEFAULT_CHECKPOINTS["Hi"]))
    parser.add_argument("--Hij-ckpt", default=str(DEFAULT_CHECKPOINTS["Hij"]))
    parser.add_argument(
        "--dedipole-ckpt", dest="dd_ckpt",
        default=str(DEFAULT_CHECKPOINTS["dedipole"]),
    )
    parser.add_argument(
        "--depolar-ckpt", dest="dp_ckpt",
        default=str(DEFAULT_CHECKPOINTS["depolar"]),
    )
    parser.add_argument(
        "--harmonet-ckpt", type=Path, default=DEFAULT_HARMONET_CHECKPOINT
    )

    # These defaults are deliberately identical to predict_smiles.py.
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--num-conformers", type=int, default=8)
    parser.add_argument("--max-opt-conformers", type=int, default=1)
    parser.add_argument("--etkdg-prune-rms", type=float, default=0.25)
    parser.add_argument("--ff-energy-window", type=float, default=15.0)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument("--fire-fmax", type=float, default=0.05)
    parser.add_argument("--fire-steps", type=int, default=100)
    parser.add_argument("--fmax", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--batched-fire-steps", type=int, default=200)
    parser.add_argument("--allow-unconverged", action="store_true")
    parser.add_argument("--soft-mode-rounds", type=int, default=0)
    parser.add_argument("--soft-imag-threshold", type=float, default=50.0)
    parser.add_argument("--soft-mode-amplitude", type=float, default=0.10)
    parser.add_argument("--stage-a-cutoff", type=float, default=5.0)
    parser.add_argument("--scale", type=float, default=0.965)
    parser.add_argument("--ir-fwhm", type=float, default=20.0)
    parser.add_argument("--raman-fwhm", type=float, default=12.0)
    parser.add_argument("--temperature", type=float, default=298.0)
    parser.add_argument("--raman-wavelength", type=float, default=532.0)
    parser.add_argument("--sg-window", type=int, default=DEFAULT_SG_WINDOW)
    parser.add_argument("--sg-order", type=int, default=DEFAULT_SG_ORDER)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--torch-num-threads", type=int, default=1)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    dual = resolve_force_checkpoints(args)
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if args.num_conformers < 1 or args.max_opt_conformers < 1:
        raise ValueError("conformer counts must be positive")
    validate_sg(args.sg_window, args.sg_order)
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be non-negative")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    required = {
        **({"energy": args.energy_ckpt, "forces": args.force_ckpt} if dual else
           {"energy-forces": args.energy_forces_ckpt}),
        "Hi": args.Hi_ckpt,
        "Hij": args.Hij_ckpt,
        "dedipole": args.dd_ckpt,
        "depolar": args.dp_ckpt,
        "HarmoNet": args.harmonet_ckpt,
    }
    for label, value in required.items():
        if not value or not Path(value).is_file():
            raise FileNotFoundError(f"missing {label} checkpoint: {value}")


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin(("true", "1", "yes"))


def canonical_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def load_cohort(
    timing_csv: Path, lmdb_path: Path, limit: int | None,
) -> tuple[pd.DataFrame, list[dict]]:
    if not timing_csv.is_file():
        raise FileNotFoundError(timing_csv)
    if not lmdb_path.is_file():
        raise FileNotFoundError(lmdb_path)
    cohort = pd.read_csv(timing_csv)
    if "dft_usable_timing" in cohort:
        cohort = cohort[_bool_series(cohort["dft_usable_timing"])].copy()
    elif "dft_stage_timing_available" in cohort:
        cohort = cohort[_bool_series(
            cohort["dft_stage_timing_available"]
        )].copy()
    cohort = cohort.sort_values("panel_index", ignore_index=True)
    if limit is not None:
        cohort = cohort.iloc[:limit].copy()

    records = []
    env = lmdb.open(
        str(lmdb_path), subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False,
    )
    try:
        with env.begin() as transaction:
            for row in cohort.itertuples(index=False):
                index = int(row.record_index)
                payload = transaction.get(str(index).encode("ascii"))
                if payload is None:
                    raise KeyError(f"missing test sample {index}")
                record = pickle.loads(payload)
                if str(record.get("experimental_id")) != str(row.experimental_id):
                    raise ValueError(f"sample identity mismatch at record {index}")
                is_ir = (
                    record.get("modality") == "ir"
                    if "experimental_spectrum" in record else "exp_ir" in record
                )
                if record.get("sample_phase") != "gas" or not is_ir:
                    raise ValueError(f"record {index} is not explicit gas-phase IR")
                record = dict(record)
                smiles = record.get("canonical_smiles") or record.get("smiles")
                record["canonical_smiles"] = canonical_smiles(smiles)
                records.append(record)
    finally:
        env.close()
    # The compact fixed-panel asset omits size columns present in MD manifests.
    # Derive both counts from the identity-checked record, never DFT geometry.
    molecules = [Chem.AddHs(Chem.MolFromSmiles(r["canonical_smiles"]))
                 for r in records]
    counts = {
        "heavy_atom_count": [sum(a.GetAtomicNum() > 1 for a in m.GetAtoms())
                             for m in molecules],
        "total_atom_count": [m.GetNumAtoms() for m in molecules],
    }
    for name, values in counts.items():
        if name in cohort:
            provided = pd.to_numeric(cohort[name], errors="raise")
            mismatch = provided.notna() & (provided != np.asarray(values))
            if mismatch.any():
                raise ValueError(f"{name} disagrees with molecular identity")
        cohort[name] = values
    return cohort, records


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def elapsed_gpu_wall(device: torch.device, function):
    synchronize(device)
    started = time.perf_counter()
    result = function()
    synchronize(device)
    return result, time.perf_counter() - started


def metadata_values(record: dict, collater: MetadataCollater) -> dict:
    values = {
        field: record.get(field, "unknown")
        for field in collater.categorical_fields
    }
    values.update({
        field: record.get(field)
        for field in collater.continuous_fields
    })
    values["processing_flags"] = record.get("processing_flags") or {}
    values["metadata_availability"] = record.get("metadata_availability") or {}
    values["metadata_inferred"] = record.get("metadata_inferred") or {}
    return values


def select_optimized(prepared: dict, worker_args, args: argparse.Namespace):
    selected = select_candidates(
        prepared["candidates"], prepared["numbers"], worker_args
    )
    if not selected:
        raise RuntimeError("no finite EqV3-optimized conformer")
    candidate = min(selected, key=lambda item: item.energy)
    if not candidate.converged and not args.allow_unconverged:
        raise RuntimeError(
            f"optimization did not reach fmax={args.fmax}; "
            f"final fmax={candidate.final_fmax:.6f}"
        )
    return candidate


def stats(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {"count": 0}
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "median": float(np.median(array)),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
        "p95": float(np.quantile(array, 0.95)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def hardware_metadata(device: torch.device) -> dict:
    output = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "device": str(device),
    }
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        output.update({
            "gpu_name": properties.name,
            "gpu_total_memory_bytes": int(properties.total_memory),
            "cuda_runtime": torch.version.cuda,
        })
    return output


def warm_models(
    evaluator, predictor, harmonet, collater, first_record,
    worker_args, device, warmup_steps,
) -> None:
    if warmup_steps <= 0:
        return
    dummy = prepare_one("CC", worker_args)
    candidate = dummy["candidates"][0]
    numbers = torch.as_tensor(dummy["numbers"], dtype=torch.long, device=device)
    positions = torch.as_tensor(
        candidate.positions, dtype=torch.float32, device=device
    )
    for _ in range(warmup_steps):
        # The energy/force checkpoint obtains forces through autograd, so this
        # call must remain outside torch.inference_mode().
        evaluator([numbers], [positions])
        prediction = predictor(dummy["numbers"], candidate.positions)
        theory = {
            "ir": normalize_spectrum(prediction["ir_spectrum"]),
            "raman": normalize_spectrum(prediction["raman_spectrum"]),
        }
        sample = graph_sample(
            first_record["canonical_smiles"], theory, 0,
            metadata_values(first_record, collater), collater,
        )
        # Preserve the source record's availability/inference masks exactly;
        # graph_sample's default is appropriate for user-entered conditions.
        sample.metadata_record = metadata_values(first_record, collater)
        batch = collater([sample]).to(device)
        if int(batch.num_graphs) != 1:
            raise RuntimeError("warmup created a batched Stage-B call")
        with torch.inference_mode():
            output = harmonet(batch, return_loss=False)["hidden_states"]
        if output.shape != (1, 1024):
            raise RuntimeError(f"unexpected warmup output: {output.shape}")
    synchronize(device)


def benchmark_one(
    record: dict,
    cohort_row,
    args: argparse.Namespace,
    worker_args,
    calculator,
    predictor,
    optimizer,
    harmonet,
    collater,
    device: torch.device,
) -> tuple[dict, dict]:
    timings = {}
    total_start = time.perf_counter()

    started = time.perf_counter()
    prepared = prepare_one(record["canonical_smiles"], worker_args)
    timings["conformer_forcefield_seconds"] = time.perf_counter() - started

    _, timings["eqv3_fire_seconds"] = elapsed_gpu_wall(
        device, lambda: optimize_prepared_batch([prepared], optimizer, 1)
    )
    needs_fallback = any(
        not candidate.converged for candidate in prepared["candidates"]
    )
    if needs_fallback:
        fallback_result, timings["lbfgs_fallback_seconds"] = elapsed_gpu_wall(
            device,
            lambda: refine_unconverged_lbfgs([prepared], calculator, args),
        )
        fallback_attempted, fallback_converged, fallback_steps = fallback_result
    else:
        timings["lbfgs_fallback_seconds"] = 0.0
        fallback_attempted = fallback_converged = fallback_steps = 0

    alternate_result, timings["alternate_conformer_rescue_seconds"] = (
        elapsed_gpu_wall(
            device,
            lambda: rescue_with_alternate_conformers(
                [prepared], optimizer, calculator, args),
        ))
    (alternate_attempted, alternate_recovered,
     alternate_lbfgs_attempted, alternate_lbfgs_steps) = alternate_result

    candidate = select_optimized(prepared, worker_args, args)
    prediction, timings["eqv3_frequency_physics_seconds"] = elapsed_gpu_wall(
        device,
        lambda: predictor(prepared["numbers"], candidate.positions),
    )
    if "raman_spectrum" not in prediction:
        raise RuntimeError("depolar checkpoint produced no Raman spectrum")
    theory = {
        "ir": normalize_spectrum(prediction["ir_spectrum"]),
        "raman": normalize_spectrum(prediction["raman_spectrum"]),
    }

    # SMILES -> normalized harmonic spectra; excludes the downstream HarmoNet.
    timings["harmonic_workflow_seconds"] = time.perf_counter() - total_start

    started = time.perf_counter()
    sample = graph_sample(
        record["canonical_smiles"], theory, 0,
        metadata_values(record, collater), collater,
    )
    sample.metadata_record = metadata_values(record, collater)
    batch = collater([sample])
    if int(batch.num_graphs) != 1:
        raise RuntimeError("benchmark attempted a batched Stage-B call")
    timings["harmonet_preprocess_seconds"] = time.perf_counter() - started

    _, timings["harmonet_h2d_seconds"] = elapsed_gpu_wall(
        device, lambda: batch.to(device)
    )
    with torch.inference_mode():
        output, timings["harmonet_forward_seconds"] = elapsed_gpu_wall(
            device,
            lambda: harmonet(batch, return_loss=False)["hidden_states"],
        )
        synchronize(device)
        started = time.perf_counter()
        raw = output.float().cpu().numpy()[0]
        synchronize(device)
        timings["harmonet_d2h_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    raw = np.maximum(raw, 0.0).astype(np.float32)
    filtered = smooth_prediction(raw, args.sg_window, args.sg_order)
    filtered = np.maximum(filtered, 0.0).astype(np.float32)
    filtered = normalize_spectrum(filtered)
    timings["savgol_postprocess_seconds"] = time.perf_counter() - started
    timings["end_to_end_seconds"] = time.perf_counter() - total_start

    target = np.asarray(
        record.get("experimental_spectrum", record.get("exp_ir")),
        dtype=np.float32,
    )
    mask = np.asarray(
        record.get("valid_mask", record.get("mask")), dtype=bool
    )
    harmonic = np.asarray(
        record.get("harmonic_spectrum", record.get("ir")), dtype=np.float32
    )
    row = {
        "panel_index": int(cohort_row.panel_index),
        "record_index": int(cohort_row.record_index),
        "sample_id": cohort_row.sample_id,
        "experimental_id": cohort_row.experimental_id,
        "canonical_smiles": record["canonical_smiles"],
        "heavy_atom_count": int(cohort_row.heavy_atom_count),
        "total_atom_count": int(cohort_row.total_atom_count),
        "optimization_converged": bool(candidate.converged),
        "optimization_final_fmax_eV_A": float(candidate.final_fmax),
        "optimization_fire_steps": int(candidate.fire_steps),
        "optimization_lbfgs_steps": int(candidate.n_steps),
        "lbfgs_fallback_attempted": int(fallback_attempted),
        "lbfgs_fallback_converged": int(fallback_converged),
        "lbfgs_fallback_steps": int(fallback_steps),
        "alternate_conformer_rescue_attempted": int(alternate_attempted),
        "alternate_conformer_rescue_recovered": int(alternate_recovered),
        "alternate_lbfgs_attempted": int(alternate_lbfgs_attempted),
        "alternate_lbfgs_steps": int(alternate_lbfgs_steps),
        "generated_conformers": int(prepared["generated_count"]),
        "force_field": prepared["force_field"],
        "n_imaginary": int(prediction["diagnostics"]["n_imaginary"]),
        "min_signed_frequency_cm1": float(
            prediction["diagnostics"]["min_signed_frequency_cm-1"]
        ),
        "dft_harmonic_cosine": spectrum_cosine(harmonic, target, mask),
        "eqv3_harmonic_cosine": spectrum_cosine(theory["ir"], target, mask),
        "harmonet_raw_cosine": spectrum_cosine(raw, target, mask),
        "harmonet_sg_cosine": spectrum_cosine(filtered, target, mask),
        **timings,
    }
    spectra = {
        "eqv3_ir": theory["ir"],
        "harmonet_raw_ir": raw,
        "harmonet_sg_ir": filtered,
        "target_ir": target,
        "mask": mask,
    }
    return row, spectra


def main() -> None:
    args = parse_args()
    validate_args(args)
    torch.set_num_threads(args.torch_num_threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    source_dir = Path("datasets") / args.ds
    lmdb_path = source_dir / f"{args.split}.lmdb"
    cohort, records = load_cohort(args.timing_csv, lmdb_path, args.limit)
    collater = MetadataCollater(source_dir)
    worker_args = conformer_args(args)

    # All checkpoint and data-contract loading precedes warmup and timing.
    calculator = make_relaxation_calculator(args, device)
    predictor = SpectrumPredictor(worker_args, device)
    evaluator = make_batch_evaluator(calculator, args, device)
    optimizer = BatchedFIREOptimizer(
        evaluator=evaluator, device=device, fmax=args.fmax,
        max_steps=args.batched_fire_steps,
    )
    harmonet = load_model(str(args.harmonet_ckpt), device).eval()
    expected_labels = {"HarmoNet + All Heavy-Atom Nodes", "HarmoNet + Patch-Seam Difference Loss"}
    if getattr(harmonet, "_evaluation_label", None) not in expected_labels:
        raise ValueError(
            "benchmark requires the selected all-heavy-node HarmoNet; got "
            f"{getattr(harmonet, '_evaluation_label', None)!r}"
        )
    warm_models(
        evaluator, predictor, harmonet, collater, records[0],
        worker_args, device, args.warmup_steps,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows = []
    spectrum_rows = []
    failures = []
    for position, (cohort_row, record) in enumerate(
        zip(cohort.itertuples(index=False), records, strict=True), start=1
    ):
        print(
            f"[{position:02d}/{len(records):02d}] "
            f"{record['canonical_smiles']} ({cohort_row.heavy_atom_count} heavy atoms)",
            flush=True,
        )
        try:
            row, spectra = benchmark_one(
                record, cohort_row, args, worker_args, calculator, predictor,
                optimizer, harmonet, collater, device,
            )
            rows.append(row)
            spectrum_rows.append(spectra)
            print(
                f"  {row['end_to_end_seconds']:.3f} s | "
                f"EqV3 cos={row['eqv3_harmonic_cosine']:.4f} | "
                f"HarmoNet cos={row['harmonet_raw_cosine']:.4f}",
                flush=True,
            )
        except Exception as error:
            failure = {
                "panel_index": int(cohort_row.panel_index),
                "record_index": int(cohort_row.record_index),
                "canonical_smiles": record["canonical_smiles"],
                "error": f"{type(error).__name__}: {error}",
            }
            failures.append(failure)
            print(f"  FAILED: {failure['error']}", flush=True)
            if args.fail_fast:
                raise

    if not rows:
        raise RuntimeError("all molecules failed")
    per_sample = pd.DataFrame(rows).sort_values("panel_index", ignore_index=True)
    timing_columns = [
        "harmonic_workflow_seconds",
        "conformer_forcefield_seconds",
        "eqv3_fire_seconds",
        "lbfgs_fallback_seconds",
        "eqv3_frequency_physics_seconds",
        "harmonet_preprocess_seconds",
        "harmonet_h2d_seconds",
        "harmonet_forward_seconds",
        "harmonet_d2h_seconds",
        "savgol_postprocess_seconds",
        "end_to_end_seconds",
    ]
    accuracy_columns = [
        "dft_harmonic_cosine",
        "eqv3_harmonic_cosine",
        "harmonet_raw_cosine",
        "harmonet_sg_cosine",
    ]
    summary = {
        "version": "harmony-warm-single-molecule-full-workflow-v2",
        "method": "HARMONY FullML + HarmoNet",
        "cohort": "common DFT-timed gas-phase IR",
        "requested_molecules": int(len(records)),
        "completed_molecules": int(len(per_sample)),
        "failed_molecules": int(len(failures)),
        "batch_size": 1,
        "cold_start_included": False,
        "source_lmdb_io_included": False,
        "intermediate_cache_used": False,
        "timed_input": "in-memory canonical SMILES + semantic metadata",
        "timed_output": "one CPU 1024-point SG-filtered experimental IR spectrum",
        "timing_seconds": {
            column: stats(per_sample[column]) for column in timing_columns
        },
        "accuracy": {
            column: stats(per_sample[column]) for column in accuracy_columns
        },
        "throughput_molecules_per_second": float(
            1.0 / per_sample["end_to_end_seconds"].mean()
        ),
        "parameters": {
            "energy_forces": int(sum(
                p.numel() for p in calculator._force_model.parameters()
            ) + (sum(p.numel() for p in calculator._energy_model.parameters())
                 if args.force_ckpt else 0)),
            "Hi": int(sum(p.numel() for p in predictor.hi_model.parameters())),
            "Hij": int(sum(p.numel() for p in predictor.hij_model.parameters())),
            "dedipole": int(sum(
                p.numel() for p in predictor.dd_model.parameters()
            )),
            "depolar": int(sum(
                p.numel() for p in predictor.dp_model.parameters()
            )),
            "stage_b": int(sum(p.numel() for p in harmonet.parameters())),
        },
        "configuration": {
            "force_protocol": "independent-direct" if args.force_ckpt else "energy-gradient",
            "dataset": args.ds,
            "split": args.split,
            "seed": args.seed,
            "num_conformers": args.num_conformers,
            "max_opt_conformers": args.max_opt_conformers,
            "optimization_fmax_eV_A": args.fmax,
            "batched_fire_steps": args.batched_fire_steps,
            "lbfgs_max_steps": args.max_steps,
            "stage_a_cutoff_A": args.stage_a_cutoff,
            "frequency_scale": args.scale,
            "ir_fwhm_cm1": args.ir_fwhm,
            "raman_fwhm_cm1": args.raman_fwhm,
            "raman_wavelength_nm": args.raman_wavelength,
            "savgol_window": args.sg_window,
            "savgol_order": args.sg_order,
            "warmup_steps": args.warmup_steps,
        },
        "checkpoints": {
            **({"energy": str(Path(args.energy_ckpt).resolve()),
                "forces": str(Path(args.force_ckpt).resolve())} if args.force_ckpt else
               {"energy_forces": str(Path(args.energy_forces_ckpt).resolve())}),
            "Hi": str(Path(args.Hi_ckpt).resolve()),
            "Hij": str(Path(args.Hij_ckpt).resolve()),
            "dedipole": str(Path(args.dd_ckpt).resolve()),
            "depolar": str(Path(args.dp_ckpt).resolve()),
            "harmonet": str(args.harmonet_ckpt.resolve()),
        },
        "hardware": hardware_metadata(device),
        "peak_gpu_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / 2 ** 20)
            if device.type == "cuda" else 0.0
        ),
        "failures": failures,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_sample_path = args.output_dir / "per_sample.csv"
    summary_path = args.output_dir / "summary.json"
    spectra_path = args.output_dir / "spectra.npz"
    per_sample.to_csv(per_sample_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        spectra_path,
        panel_index=per_sample["panel_index"].to_numpy(dtype=np.int64),
        wavenumber_cm1=np.linspace(400.0, 4000.0, 1024, dtype=np.float32),
        eqv3_ir=np.stack([item["eqv3_ir"] for item in spectrum_rows]),
        harmonet_raw_ir=np.stack([
            item["harmonet_raw_ir"] for item in spectrum_rows
        ]),
        harmonet_sg_ir=np.stack([
            item["harmonet_sg_ir"] for item in spectrum_rows
        ]),
        target_ir=np.stack([item["target_ir"] for item in spectrum_rows]),
        mask=np.stack([item["mask"] for item in spectrum_rows]),
    )

    print("\nAccuracy (cosine):")
    for column in accuracy_columns:
        values = summary["accuracy"][column]
        print(
            f"  {column:27s} mean={values['mean']:.6f} "
            f"median={values['median']:.6f}"
        )
    print("\nLatency:")
    end_to_end = summary["timing_seconds"]["end_to_end_seconds"]
    print(
        f"  end-to-end mean={end_to_end['mean']:.6f} s "
        f"median={end_to_end['median']:.6f} s "
        f"p95={end_to_end['p95']:.6f} s"
    )
    print(f"Per sample: {per_sample_path}")
    print(f"Spectra:    {spectra_path}")
    print(f"Summary:    {summary_path}")


if __name__ == "__main__":
    main()
