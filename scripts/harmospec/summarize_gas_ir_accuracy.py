#!/usr/bin/env python3
"""Summarize paired gas-phase IR accuracy on one fixed DFT-timed cohort.

The cohort is defined exclusively by ``dft_usable_timing`` in the timing table,
so every reported method is evaluated on exactly the same molecules. Model
predictions are read from the per-sample CSVs written by ``regression_eval.py``;
the harmonic DFT cosine is recomputed directly from the source LMDB using the
same clipping, masking, and per-spectrum shape normalization as that evaluator.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd


DEFAULT_METHODS = {
    "SpecGNN Original": Path(
        "results/final_stage_b_ablation/harmospec-v2/test/specgnn_original/"
        "2026-08-26-07-39-b2796e/epoch106_exp_ir_per_sample.csv"
    ),
    "SpecGNN + Metadata": Path(
        "results/gas_phase_benchmark/harmospec-v2/test/specgnn_metadata/"
        "2026-08-29-10-17-733494/epoch123_exp_ir_per_sample.csv"
    ),
    "Chemprop-IR/Raman": Path(
        "results/gas_phase_benchmark/harmospec-v2-external-baselines/test/"
        "chemprop_ir_raman/2026-08-29-11-19-c61fdb/"
        "epoch66_exp_ir_per_sample.csv"
    ),
    "PASGeN IR/Raman": Path(
        "results/gas_phase_benchmark/harmospec-v2-external-baselines/test/"
        "pasgen_ir_raman/2026-08-29-11-12-e68069/"
        "epoch38_exp_ir_per_sample.csv"
    ),
    "HarmoNet": Path(
        "results/final_stage_b_ablation/harmospec-v2/test/"
        "harmonet_graph_crossattn_all_heavy_nodes/"
        "2026-08-26-11-25-18943a/epoch57_exp_ir_per_sample.csv"
    ),
}

METHOD_FAMILY = {
    "Harmonic DFT": "theory",
    "SpecGNN Original": "end-to-end graph",
    "SpecGNN + Metadata": "end-to-end graph + metadata",
    "Chemprop-IR/Raman": "end-to-end graph + metadata",
    "PASGeN IR/Raman": "end-to-end graph + metadata",
    "HarmoNet": "harmonic + graph + metadata",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize gas IR cosine on the common DFT-timed cohort"
    )
    parser.add_argument(
        "--timing-csv",
        type=Path,
        default=Path("md_runs/gas_ir_ai2md_benchmark/dft_timing.csv"),
    )
    parser.add_argument("--ds", default="harmospec-v3")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        metavar="LABEL=CSV",
        help="Override defaults with one or more regression_eval per-sample CSVs",
    )
    parser.add_argument(
        "--reference-method", default="HarmoNet",
        help="Method used for paired-difference reporting",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/gas_phase_benchmark/common_45"),
    )
    return parser.parse_args()


def parse_methods(values: list[str]) -> dict[str, Path]:
    if not values:
        return dict(DEFAULT_METHODS)
    methods = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--method must be LABEL=CSV, received {value!r}")
        label, path = value.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError("--method label cannot be empty")
        methods[label] = Path(path)
    return methods


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin(("true", "1", "yes"))


def select_dft_timed_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    """Accept both the historical timing table and the v3 panel manifest."""
    if "dft_usable_timing" in frame:
        frame = frame[_bool_series(frame["dft_usable_timing"])].copy()
    elif "dft_stage_timing_available" in frame:
        frame = frame[_bool_series(frame["dft_stage_timing_available"])].copy()
    required = {"panel_index", "record_index", "experimental_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"cohort table lacks columns {sorted(missing)}")
    return frame.sort_values("panel_index", ignore_index=True)


def spectrum_cosine(prediction, target, mask) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool)
    valid &= np.isfinite(prediction) & np.isfinite(target)
    prediction = np.clip(prediction[valid], 0, None)
    target = np.clip(target[valid], 0, None)
    epsilon = 1e-12
    if (
        prediction.size < 2
        or prediction.sum() <= epsilon
        or target.sum() <= epsilon
        or prediction.std() <= epsilon
        or target.std() <= epsilon
    ):
        return float("nan")
    prediction = (prediction - prediction.min()) / max(
        prediction.max() - prediction.min(), epsilon
    )
    target = (target - target.min()) / max(target.max() - target.min(), epsilon)
    denominator = float(np.linalg.norm(prediction) * np.linalg.norm(target))
    return float(np.dot(prediction, target) / max(denominator, epsilon))


def load_dft_cosines(cohort: pd.DataFrame, lmdb_path: Path) -> dict[int, float]:
    if not lmdb_path.is_file():
        raise FileNotFoundError(lmdb_path)
    output = {}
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
                raise ValueError(
                    f"experimental_id mismatch at sample {sample_index}: "
                    f"{record.get('experimental_id')!r} != {row.experimental_id!r}"
                )
            harmonic = record.get("harmonic_spectrum", record.get("ir"))
            target = record.get("experimental_spectrum", record.get("exp_ir"))
            mask = record.get("valid_mask", record.get("mask"))
            if harmonic is None or target is None or mask is None:
                raise KeyError(
                    f"sample {sample_index} lacks the IR spectrum contract"
                )
            output[sample_index] = spectrum_cosine(harmonic, target, mask)
    env.close()
    return output


def safe_column_name(label: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return f"{value}_cosine"


def bootstrap_interval(
    values: np.ndarray, samples: int, seed: int
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, values.size, size=(samples, values.size))
    means = values[indices].mean(axis=1)
    return tuple(float(value) for value in np.quantile(means, (0.025, 0.975)))


def metric_summary(
    label: str, values: np.ndarray, dft: np.ndarray, args: argparse.Namespace
) -> dict:
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    clean = values[valid]
    ci_low, ci_high = bootstrap_interval(
        clean, args.bootstrap_samples, args.seed
    )
    paired = values - dft
    paired = paired[np.isfinite(paired)]
    return {
        "method": label,
        "family": METHOD_FAMILY.get(label, "user supplied"),
        "n": int(clean.size),
        "mean_cosine": float(clean.mean()),
        "std_cosine": float(clean.std()),
        "median_cosine": float(np.median(clean)),
        "p25_cosine": float(np.quantile(clean, 0.25)),
        "p75_cosine": float(np.quantile(clean, 0.75)),
        "min_cosine": float(clean.min()),
        "max_cosine": float(clean.max()),
        "mean_cosine_ci95_low": ci_low,
        "mean_cosine_ci95_high": ci_high,
        "mean_gain_vs_dft": (
            float(paired.mean()) if label != "Harmonic DFT" else 0.0
        ),
        "win_rate_vs_dft": (
            float(np.mean(paired > 0)) if label != "Harmonic DFT" else float("nan")
        ),
    }


def main() -> None:
    args = parse_args()
    methods = parse_methods(args.method)
    if args.reference_method not in methods:
        raise ValueError(
            f"reference method {args.reference_method!r} is absent from methods"
        )
    if not args.timing_csv.is_file():
        raise FileNotFoundError(args.timing_csv)

    timing = pd.read_csv(args.timing_csv)
    cohort = select_dft_timed_cohort(timing)
    if cohort["record_index"].duplicated().any():
        raise ValueError("cohort contains duplicate HarmoSpec record indices")
    sample_indices = cohort["record_index"].astype(int).to_numpy()
    expected_ids = dict(
        zip(sample_indices, cohort["experimental_id"].astype(str), strict=True)
    )

    lmdb_path = Path("datasets") / args.ds / f"{args.split}.lmdb"
    dft_by_index = load_dft_cosines(cohort, lmdb_path)
    per_sample = cohort.copy()
    dft_column = safe_column_name("Harmonic DFT")
    per_sample[dft_column] = [dft_by_index[index] for index in sample_indices]
    method_columns = {"Harmonic DFT": dft_column}
    provenance = {"Harmonic DFT": str(lmdb_path.resolve())}

    for label, path in methods.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        required = {"sample_index", "experimental_id", "cosine"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        if frame["sample_index"].duplicated().any():
            raise ValueError(f"duplicate sample_index values in {path}")
        frame = frame.set_index("sample_index", drop=False)
        absent = sorted(set(sample_indices).difference(frame.index))
        if absent:
            raise ValueError(f"{path} is missing cohort indices: {absent}")
        aligned = frame.loc[sample_indices]
        mismatched = [
            index
            for index, experimental_id in zip(
                sample_indices, aligned["experimental_id"].astype(str), strict=True
            )
            if experimental_id != expected_ids[index]
        ]
        if mismatched:
            raise ValueError(
                f"sample identity mismatch in {path}: {mismatched[:10]}"
            )
        if "sample_phase" in aligned and not aligned["sample_phase"].eq("gas").all():
            raise ValueError(f"non-gas sample entered the cohort from {path}")
        column = safe_column_name(label)
        per_sample[column] = aligned["cosine"].to_numpy(dtype=np.float64)
        method_columns[label] = column
        checkpoint = (
            str(aligned["checkpoint"].iloc[0])
            if "checkpoint" in aligned
            else str(path.resolve())
        )
        provenance[label] = checkpoint

    dft_values = per_sample[dft_column].to_numpy(dtype=np.float64)
    summary_rows = [
        metric_summary(label, per_sample[column].to_numpy(), dft_values, args)
        for label, column in method_columns.items()
    ]
    summary = pd.DataFrame(summary_rows).sort_values(
        "mean_cosine", ascending=False, ignore_index=True
    )

    reference_values = per_sample[
        method_columns[args.reference_method]
    ].to_numpy(dtype=np.float64)
    pairwise_rows = []
    for label, column in method_columns.items():
        if label == args.reference_method:
            continue
        comparator = per_sample[column].to_numpy(dtype=np.float64)
        difference = reference_values - comparator
        valid = np.isfinite(difference)
        difference = difference[valid]
        low, high = bootstrap_interval(
            difference, args.bootstrap_samples, args.seed
        )
        pairwise_rows.append(
            {
                "reference": args.reference_method,
                "comparator": label,
                "n": int(difference.size),
                "mean_paired_cosine_gain": float(difference.mean()),
                "median_paired_cosine_gain": float(np.median(difference)),
                "gain_ci95_low": low,
                "gain_ci95_high": high,
                "reference_win_rate": float(np.mean(difference > 0)),
            }
        )
    pairwise = pd.DataFrame(pairwise_rows).sort_values(
        "mean_paired_cosine_gain", ascending=False, ignore_index=True
    )

    long_rows = []
    for label, column in method_columns.items():
        subset = per_sample[["stratum", column]].copy()
        subset["method"] = label
        subset = subset.rename(columns={column: "cosine"})
        long_rows.append(subset)
    long_frame = pd.concat(long_rows, ignore_index=True)
    by_stratum = (
        long_frame.groupby(["method", "stratum"], sort=False)["cosine"]
        .agg(["count", "mean", "std", "median"])
        .reset_index()
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_sample_path = args.output_dir / "accuracy_per_sample.csv"
    summary_path = args.output_dir / "accuracy_summary.csv"
    pairwise_path = args.output_dir / "accuracy_pairwise_vs_harmonet.csv"
    stratum_path = args.output_dir / "accuracy_by_stratum.csv"
    json_path = args.output_dir / "accuracy_summary.json"
    per_sample.to_csv(per_sample_path, index=False)
    summary.to_csv(summary_path, index=False)
    pairwise.to_csv(pairwise_path, index=False)
    by_stratum.to_csv(stratum_path, index=False)
    payload = {
        "version": "gas-ir-common-dft-timed-cohort-v2",
        "dataset": args.ds,
        "split": args.split,
        "cohort_size": int(len(per_sample)),
        "cohort_definition": "normally terminated matched NIST DFT opt+freq timing",
        "timing_csv": str(args.timing_csv.resolve()),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.seed,
        "methods": provenance,
        "summary": summary.to_dict("records"),
        "paired_vs_reference": pairwise.to_dict("records"),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nPaired comparison against", args.reference_method)
    print(pairwise.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nPer-sample table: {per_sample_path}")
    print(f"Summary table:    {summary_path}")
    print(f"Paired table:     {pairwise_path}")
    print(f"Stratum table:    {stratum_path}")
    print(f"JSON summary:     {json_path}")


if __name__ == "__main__":
    main()
