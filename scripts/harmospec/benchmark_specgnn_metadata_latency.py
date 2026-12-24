#!/usr/bin/env python3
"""Benchmark warm, strictly single-molecule SpecGNN+Metadata inference.

The timed deployment path starts from an in-memory SMILES string and semantic
metadata, constructs the explicit-H SpecGNN graph, tensorizes metadata, moves
one graph to the requested device, predicts one 1024-point IR spectrum, clamps
negative intensity, and copies the spectrum back to CPU. Checkpoint loading,
LMDB I/O, and first-use CUDA initialization are excluded.

No DataLoader or batched inference is used. Every forward call is asserted to
contain exactly one graph.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import random
import socket
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Batch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression_eval import load_model
from utils.functions import smile2graph
from utils.metadata import MetadataCollater


DEFAULT_CHECKPOINT = Path(
    "checkpoints/harmospec-v3/exp_ir-exp_raman/specgnn_metadata/"
    "2026-08-31-11-56-0cba84/epoch137.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Warm single-molecule SpecGNN+Metadata latency benchmark"
    )
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pasgen-embedding", type=Path, default=Path(
        "datasets/external_resources/PASGeN/matscholar-embedding.json"))
    parser.add_argument("--chemprop-manifest", type=Path,
                        help="Chemprop pretraining dataset manifest with train-only phase scaler")
    parser.add_argument(
        "--timing-csv",
        type=Path,
        default=Path("md_runs/gas_ir_v3_test_cp2k_45/manifest.csv"),
        help="Defines the fixed shared DFT-timed cohort",
    )
    parser.add_argument("--ds", default="harmospec-v3")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--torch-num-threads", type=int, default=1)
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use CUDA FP16 autocast; disabled by default to match evaluation",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Debug only; production reports must use the complete cohort",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/gas_phase_benchmark/v3_common_45/specgnn_metadata_latency"
        ),
    )
    return parser.parse_args()


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin(("true", "1", "yes"))


def load_inputs(
    timing_csv: Path, lmdb_path: Path, limit: int | None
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
        if limit <= 0:
            raise ValueError("--limit must be positive")
        cohort = cohort.iloc[:limit].copy()

    records = []
    env = lmdb.open(
        str(lmdb_path), subdir=False, readonly=True, lock=False, readahead=False
    )
    with env.begin() as transaction:
        for row in cohort.itertuples(index=False):
            sample_index = int(row.record_index)
            raw = transaction.get(str(sample_index).encode())
            if raw is None:
                raise KeyError(f"sample {sample_index} missing from {lmdb_path}")
            record = pickle.loads(raw)
            if str(record.get("experimental_id")) != str(row.experimental_id):
                raise ValueError(f"sample identity mismatch at index {sample_index}")
            is_ir = (
                record.get("modality") == "ir"
                if "experimental_spectrum" in record else "exp_ir" in record
            )
            if record.get("sample_phase") != "gas" or not is_ir:
                raise ValueError(f"sample {sample_index} is not explicit gas-phase IR")
            records.append(record)
    env.close()
    return cohort, records


def build_single_graph(record: dict, collater: MetadataCollater):
    smiles = record.get("canonical_smiles") or record.get("smiles")
    if isinstance(collater, tuple):
        from utils.external_baseline_features import pasgen_features
        embedding, metadata_collater = collater
        features = pasgen_features(smiles, embedding)
        sample = Data(num_nodes=int(features["pasgen_num_nodes"][0]),
                      modality=torch.tensor(0, dtype=torch.long))
        for key, value in features.items():
            sample[key] = torch.as_tensor(
                value, dtype=torch.float32 if value.dtype.kind == "f" else torch.long)
        fields = list(metadata_collater.categorical_fields) + list(metadata_collater.continuous_fields)
        fields += ["processing_flags", "metadata_available", "metadata_availability", "metadata_inferred"]
        sample.metadata_record = {field: record.get(field) for field in fields}
        return metadata_collater([sample])
    if isinstance(collater, dict):
        from utils.external_baseline_features import chemprop_ir_features
        features = chemprop_ir_features(
            smiles, record, collater["mean"], collater["std"])
        sample = Data(num_nodes=int(features["chemprop_num_nodes"][0]),
                      modality=torch.tensor(0, dtype=torch.long))
        for key, value in features.items():
            sample[key] = torch.as_tensor(
                value, dtype=torch.float32 if value.dtype.kind == "f" else torch.long)
        batch = Batch.from_data_list([sample])
        assert batch.num_graphs == 1
        return batch
    node_attr, edge_index, edge_attr = smile2graph(smiles)
    sample = Data(
        x=node_attr,
        edge_index=edge_index,
        edge_attr=edge_attr,
        modality=torch.tensor(0, dtype=torch.long),
    )
    if collater is None:
        return Batch.from_data_list([sample])
    # Match ExpSpecDataset's compact semantic payload instead of accidentally
    # collating spectra, Hessians, or other LMDB-only arrays.
    metadata_fields = (
        list(collater.categorical_fields)
        + list(collater.continuous_fields)
        + [
            "processing_flags", "metadata_available",
            "metadata_availability", "metadata_inferred",
        ]
    )
    sample.metadata_record = {
        field: record.get(field) for field in metadata_fields
    }
    batch = collater([sample])
    if int(batch.num_graphs) != 1:
        raise RuntimeError("latency benchmark attempted a batched model call")
    return batch


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_context(device: torch.device, amp: bool):
    if amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def warm_model(
    model, records: list[dict], collater: MetadataCollater,
    device: torch.device, warmup: int, amp: bool,
) -> None:
    if warmup <= 0:
        return
    with torch.inference_mode():
        for index in range(warmup):
            batch = build_single_graph(records[index % len(records)], collater)
            batch = batch.to(device)
            with autocast_context(device, amp):
                prediction = model(batch, return_loss=False)["hidden_states"]
                prediction = prediction.clamp_min(0)
            if prediction.shape != (1, 1024):
                raise RuntimeError(
                    f"unexpected prediction shape during warmup: {prediction.shape}"
                )
        synchronize(device)


def timed_call(
    model, record: dict, collater: MetadataCollater,
    device: torch.device, amp: bool,
) -> dict:
    if device.type == "cuda":
        # Construct profiler events before the wall timer so instrumentation
        # allocation is not charged to deployment latency.
        h2d_start = torch.cuda.Event(enable_timing=True)
        h2d_end = torch.cuda.Event(enable_timing=True)
        forward_end = torch.cuda.Event(enable_timing=True)
        d2h_end = torch.cuda.Event(enable_timing=True)
    total_start = time.perf_counter_ns()
    preprocess_start = total_start
    batch = build_single_graph(record, collater)
    preprocess_end = time.perf_counter_ns()

    if device.type == "cuda":
        h2d_start.record()
        batch = batch.to(device)
        h2d_end.record()
        with autocast_context(device, amp):
            prediction = model(batch, return_loss=False)["hidden_states"]
            prediction = prediction.clamp_min(0)
        forward_end.record()
        prediction_cpu = prediction.float().cpu()
        d2h_end.record()
        synchronize(device)
        total_end = time.perf_counter_ns()
        h2d_seconds = h2d_start.elapsed_time(h2d_end) / 1000.0
        forward_seconds = h2d_end.elapsed_time(forward_end) / 1000.0
        d2h_seconds = forward_end.elapsed_time(d2h_end) / 1000.0
    else:
        h2d_start_ns = time.perf_counter_ns()
        batch = batch.to(device)
        h2d_end_ns = time.perf_counter_ns()
        with autocast_context(device, amp):
            prediction = model(batch, return_loss=False)["hidden_states"]
            prediction = prediction.clamp_min(0)
        forward_end_ns = time.perf_counter_ns()
        prediction_cpu = prediction.float().cpu()
        d2h_end_ns = time.perf_counter_ns()
        total_end = d2h_end_ns
        h2d_seconds = (h2d_end_ns - h2d_start_ns) / 1e9
        forward_seconds = (forward_end_ns - h2d_end_ns) / 1e9
        d2h_seconds = (d2h_end_ns - forward_end_ns) / 1e9

    if prediction_cpu.shape != (1, 1024) or not torch.isfinite(prediction_cpu).all():
        raise RuntimeError("invalid spectrum produced during latency benchmark")
    return {
        "preprocess_seconds": (preprocess_end - preprocess_start) / 1e9,
        "host_to_device_seconds": h2d_seconds,
        "forward_seconds": forward_seconds,
        "device_to_host_seconds": d2h_seconds,
        "end_to_end_seconds": (total_end - total_start) / 1e9,
    }


def statistics(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return {
        "count": int(array.size),
        "mean_seconds": float(array.mean()),
        "std_seconds": float(array.std()),
        "median_seconds": float(np.median(array)),
        "p25_seconds": float(np.quantile(array, 0.25)),
        "p75_seconds": float(np.quantile(array, 0.75)),
        "p95_seconds": float(np.quantile(array, 0.95)),
        "min_seconds": float(array.min()),
        "max_seconds": float(array.max()),
    }


def hardware_metadata(device: torch.device) -> dict:
    metadata = {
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
        metadata.update(
            {
                "gpu_name": properties.name,
                "gpu_total_memory_bytes": int(properties.total_memory),
                "cuda_runtime": torch.version.cuda,
            }
        )
    return metadata


def main() -> None:
    args = parse_args()
    if args.repeats <= 0 or args.warmup < 0:
        raise ValueError("--repeats must be positive and --warmup non-negative")
    if not args.ckpt.is_file():
        raise FileNotFoundError(args.ckpt)
    if args.amp and not args.device.startswith("cuda"):
        raise ValueError("--amp is supported only on CUDA")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    torch.set_num_threads(args.torch_num_threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    lmdb_path = Path("datasets") / args.ds / f"{args.split}.lmdb"
    cohort, records = load_inputs(args.timing_csv, lmdb_path, args.limit)
    collater = None

    # All startup work precedes warmup and timing.
    model = load_model(str(args.ckpt), device)
    if hasattr(model, "chemprop_ir_config"):
        if args.chemprop_manifest is None:
            raise ValueError("Chemprop requires --chemprop-manifest")
        from utils.external_baseline_features import chemprop_ir_features
        collater = json.loads(args.chemprop_manifest.read_text())["chemprop_phase_scaler"]
        mean, std = np.asarray(collater["mean"]), np.asarray(collater["std"])
        if (collater.get("fit_split") != "train" or mean.shape != (5,)
                or std.shape != (5,) or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or (std <= 0).any()):
            raise ValueError("Invalid train-fitted Chemprop phase scaler")
    elif hasattr(model, "pasgen_config"):
        if not args.pasgen_embedding.is_file():
            raise FileNotFoundError(args.pasgen_embedding)
        collater = (str(args.pasgen_embedding.resolve()), MetadataCollater(lmdb_path.parent))
    elif model._evaluation_label == "SpecGNN + Phase/Preparation/Matrix":
        collater = MetadataCollater(lmdb_path.parent)
    elif model._evaluation_label != "SpecGNN Original":
        raise ValueError(
            f"checkpoint is not a supported SpecGNN: {model._evaluation_label}"
        )
    if model._evaluation_label == "SpecGNN Original":
        collater = None  # Do not tensorize or transfer unused experimental metadata.
    model.eval()
    warm_model(model, records, collater, device, args.warmup, args.amp)

    order = list(range(len(records)))
    raw_rows = []
    with torch.inference_mode():
        for repeat in range(args.repeats):
            random.Random(args.seed + repeat).shuffle(order)
            for position in order:
                timing = timed_call(
                    model, records[position], collater, device, args.amp
                )
                panel = cohort.iloc[position]
                raw_rows.append(
                    {
                        "repeat": repeat,
                        "panel_index": int(panel.panel_index),
                        "record_index": int(panel.record_index),
                        "canonical_smiles": panel.canonical_smiles,
                        "heavy_atom_count": int(panel.heavy_atom_count),
                        "total_atom_count": int(panel.total_atom_count),
                        **timing,
                    }
                )

    raw = pd.DataFrame(raw_rows)
    timing_columns = [
        "preprocess_seconds", "host_to_device_seconds", "forward_seconds",
        "device_to_host_seconds", "end_to_end_seconds",
    ]
    aggregations = {}
    for column in timing_columns:
        aggregations[column] = ["mean", "std", "median", "min", "max"]
    per_molecule = raw.groupby(
        ["panel_index", "record_index", "canonical_smiles", "heavy_atom_count",
         "total_atom_count"],
        as_index=False,
    ).agg(aggregations)
    per_molecule.columns = [
        "_".join(str(value) for value in column if value)
        if isinstance(column, tuple) else column
        for column in per_molecule.columns
    ]

    component_summary = {
        column: statistics(raw[column]) for column in timing_columns
    }
    mean_latency = component_summary["end_to_end_seconds"]["mean_seconds"]
    summary = {
        "version": "specgnn-metadata-warm-single-molecule-latency-v2",
        "method": model._evaluation_label,
        "chemprop_phase_scaler": collater if isinstance(collater, dict) else None,
        "chemprop_manifest": str(args.chemprop_manifest.resolve()) if args.chemprop_manifest else None,
        "checkpoint": str(args.ckpt.resolve()),
        "dataset": args.ds,
        "split": args.split,
        "cohort_timing_csv": str(args.timing_csv.resolve()),
        "cohort_molecules": int(len(records)),
        "warmup_calls": args.warmup,
        "repeats_per_molecule": args.repeats,
        "total_timed_calls": int(len(raw)),
        "batch_size": 1,
        "amp": args.amp,
        "startup_excluded": True,
        "lmdb_io_excluded": True,
        "timed_path": (
            ("in-memory SMILES -> explicit-H graph -> " if collater is None else
             "in-memory SMILES+metadata -> explicit-H graph+metadata tensors -> ") +
            "device transfer -> model forward -> nonnegative clamp -> CPU spectrum"
        ),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "throughput_molecules_per_second": float(1.0 / mean_latency),
        "components": component_summary,
        "heavy_atom_counts": {
            str(key): int(value)
            for key, value in Counter(cohort["heavy_atom_count"].astype(int)).items()
        },
        "hardware": hardware_metadata(device),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "latency_raw.csv"
    molecule_path = args.output_dir / "latency_per_molecule.csv"
    summary_path = args.output_dir / "latency_summary.json"
    raw.to_csv(raw_path, index=False)
    per_molecule.to_csv(molecule_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    display = pd.DataFrame(
        [
            {"component": name, **values}
            for name, values in component_summary.items()
        ]
    )
    print(display.to_string(index=False, float_format=lambda value: f"{value:.8f}"))
    print(
        f"\nEnd-to-end throughput: "
        f"{summary['throughput_molecules_per_second']:.2f} molecule/s"
    )
    print(f"Raw calls:     {raw_path}")
    print(f"Per molecule:  {molecule_path}")
    print(f"Summary:       {summary_path}")


if __name__ == "__main__":
    main()
