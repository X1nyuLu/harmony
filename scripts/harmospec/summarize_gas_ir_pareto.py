#!/usr/bin/env python3
"""Assemble the paired v3 gas-IR accuracy/runtime Pareto table.

Every method must resolve to the same immutable 45-row cohort through
``panel_index``, ``record_index``, and ``experimental_id``.  Missing method
outputs are reported as pending; historical v2 results are never substituted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("results/gas_phase_benchmark/v3_common_45")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("md_runs/gas_ir_v3_test_cp2k_45/manifest.csv"),
    )
    parser.add_argument(
        "--accuracy-csv", type=Path,
        default=DEFAULT_ROOT / "accuracy_per_sample.csv",
    )
    parser.add_argument(
        "--specgnn-latency-dir", type=Path,
        default=DEFAULT_ROOT / "specgnn_metadata_latency",
    )
    parser.add_argument(
        "--harmony-dir", type=Path,
        default=DEFAULT_ROOT / "harmony_full_workflow",
    )
    parser.add_argument(
        "--detanet-md-dir", type=Path,
        default=Path("md_runs/gas_ir_detanet_md_qme14s_benchmark"),
    )
    parser.add_argument(
        "--mace-md-dir", type=Path,
        default=Path("md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark"),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "pareto")
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def finite_stats(values) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"count": 0}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "p25": float(np.quantile(values, 0.25)),
        "p75": float(np.quantile(values, 0.75)),
        "p95": float(np.quantile(values, 0.95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def identity_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column for column in ("panel_index", "record_index", "experimental_id")
        if column in frame.columns
    ]


def validate_identity(
    frame: pd.DataFrame, cohort: pd.DataFrame, label: str,
    *, require_experimental_id: bool = False,
) -> pd.DataFrame:
    required = {"panel_index", "record_index"}
    if require_experimental_id:
        required.add("experimental_id")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} lacks identity columns {sorted(missing)}")
    if frame["panel_index"].duplicated().any():
        raise ValueError(f"{label} contains duplicate panel indices")
    aligned = frame.set_index("panel_index").reindex(cohort["panel_index"])
    if aligned["record_index"].isna().any():
        absent = cohort.loc[
            aligned["record_index"].isna().to_numpy(), "panel_index"
        ].tolist()
        raise ValueError(f"{label} is missing panel indices {absent}")
    expected = cohort.set_index("panel_index")
    bad_record = aligned["record_index"].astype(int) != expected["record_index"].astype(int)
    if bad_record.any():
        raise ValueError(
            f"{label} record identity mismatch at "
            f"{aligned.index[bad_record].tolist()}"
        )
    if "experimental_id" in aligned and "experimental_id" in expected:
        bad_experiment = (
            aligned["experimental_id"].astype(str)
            != expected["experimental_id"].astype(str)
        )
        if bad_experiment.any():
            raise ValueError(
                f"{label} experiment identity mismatch at "
                f"{aligned.index[bad_experiment].tolist()}"
            )
    return aligned.reset_index()


def method_row(
    method: str, paradigm: str, accuracy, runtime, timing_scope: str,
    resource: str, source: str,
) -> dict:
    accuracy_stats = finite_stats(accuracy)
    runtime_stats = finite_stats(runtime)
    return {
        "method": method,
        "paradigm": paradigm,
        "n_accuracy": accuracy_stats["count"],
        "mean_cosine": accuracy_stats.get("mean"),
        "median_cosine": accuracy_stats.get("median"),
        "std_cosine": accuracy_stats.get("std"),
        "n_runtime": runtime_stats["count"],
        "mean_seconds_per_molecule": runtime_stats.get("mean"),
        "median_seconds_per_molecule": runtime_stats.get("median"),
        "p95_seconds_per_molecule": runtime_stats.get("p95"),
        "timing_scope": timing_scope,
        "resource": resource,
        "source": source,
    }


def main() -> None:
    args = parse_args()
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    if not args.accuracy_csv.is_file():
        raise FileNotFoundError(args.accuracy_csv)
    cohort = pd.read_csv(args.manifest).sort_values("panel_index", ignore_index=True)
    required = {"panel_index", "record_index", "experimental_id", "dft_elapsed_seconds"}
    missing = required.difference(cohort.columns)
    if missing:
        raise ValueError(f"manifest lacks columns {sorted(missing)}")
    if len(cohort) != 45 or cohort["panel_index"].duplicated().any():
        raise ValueError("the release benchmark must contain 45 unique panel rows")

    accuracy = pd.read_csv(args.accuracy_csv)
    accuracy = validate_identity(
        accuracy, cohort, "accuracy table", require_experimental_id=True
    )
    rows = [
        method_row(
            "Harmonic DFT", "DFT harmonic simulation",
            accuracy["harmonic_dft_cosine"], cohort["dft_elapsed_seconds"],
            "Gaussian combined opt+freq elapsed wall time",
            "54--64 CPU cores; 60--450 GB declared memory",
            str(args.manifest.resolve()),
        )
    ]
    pending = []

    latency_csv = args.specgnn_latency_dir / "latency_per_molecule.csv"
    latency_json = args.specgnn_latency_dir / "latency_summary.json"
    if latency_csv.is_file() and latency_json.is_file():
        latency = pd.read_csv(latency_csv)
        latency = validate_identity(latency, cohort, "SpecGNN latency")
        rows.append(method_row(
            "SpecGNN + Metadata", "end-to-end deep learning",
            accuracy["specgnn_metadata_cosine"],
            latency["end_to_end_seconds_mean"],
            "warm SMILES+metadata to one CPU spectrum; batch size 1",
            json.loads(latency_json.read_text())["hardware"].get(
                "gpu_name", "unknown GPU"
            ),
            str(latency_json.resolve()),
        ))
    else:
        pending.append("SpecGNN + Metadata latency")

    harmony_csv = args.harmony_dir / "per_sample.csv"
    harmony_json = args.harmony_dir / "summary.json"
    if harmony_csv.is_file() and harmony_json.is_file():
        harmony = pd.read_csv(harmony_csv)
        harmony = validate_identity(
            harmony, cohort, "HARMONY full workflow", require_experimental_id=True
        )
        metadata = json.loads(harmony_json.read_text())
        rows.append(method_row(
            "HARMONY FullML", "learned physics prior + HarmoNet",
            harmony["harmonet_sg_cosine"], harmony["end_to_end_seconds"],
            "warm canonical SMILES+metadata to one CPU spectrum; batch size 1",
            metadata["hardware"].get("gpu_name", "unknown GPU"),
            str(harmony_json.resolve()),
        ))
    else:
        pending.append("HARMONY FullML accuracy/runtime")

    detanet_csv = args.detanet_md_dir / "summary.csv"
    detanet_json = args.detanet_md_dir / "run_summary.json"
    if detanet_csv.is_file() and detanet_json.is_file():
        detanet = pd.read_csv(detanet_csv)
        if len(detanet) == len(cohort):
            detanet = validate_identity(detanet, cohort, "DetaNet-MD")
            if not detanet.get(
                "trajectory_qc_pass", pd.Series(False, index=detanet.index)
            ).astype(bool).all():
                raise ValueError("DetaNet-MD contains a trajectory that failed QC")
            rows.append(method_row(
                "DetaNet-MD", "ML potential molecular dynamics",
                detanet["ai2md_exp_cosine"],
                detanet["from_2d_model_warm_seconds"],
                "warm SMILES-to-RDKit + MLMD + spectrum analysis; batch size 1",
                str(detanet["device"].iloc[0]), str(detanet_json.resolve()),
            ))
        else:
            pending.append(
                f"DetaNet-MD complete cohort ({len(detanet)}/45 available)"
            )
    else:
        pending.append("DetaNet-MD complete cohort (0/45 available)")

    mace_csv = args.mace_md_dir / "summary.csv"
    mace_json = args.mace_md_dir / "run_summary.json"
    if mace_csv.is_file() and mace_json.is_file():
        mace = pd.read_csv(mace_csv)
        if len(mace) == len(cohort):
            mace = validate_identity(mace, cohort, "MACE-OFF23 MLMD")
            if not mace.get(
                "trajectory_qc_pass", pd.Series(False, index=mace.index)
            ).astype(bool).all():
                raise ValueError("MACE-OFF23 MLMD contains a trajectory that failed QC")
            rows.append(method_row(
                "MACE-OFF23 MD + QMe14S dipole",
                "ML potential molecular dynamics",
                mace["ai2md_exp_cosine"],
                mace["from_2d_model_warm_seconds"],
                "warm SMILES-to-RDKit + MLMD + spectrum analysis; batch size 1",
                str(mace["device"].iloc[0]), str(mace_json.resolve()),
            ))
        else:
            pending.append(
                f"MACE-OFF23 MLMD complete cohort ({len(mace)}/45 available)"
            )
    else:
        pending.append("MACE-OFF23 MLMD complete cohort (0/45 available)")

    if args.require_complete and pending:
        raise RuntimeError("incomplete Pareto inputs: " + "; ".join(pending))

    table = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "pareto_summary.csv"
    json_path = args.output_dir / "pareto_summary.json"
    table.to_csv(csv_path, index=False)
    payload = {
        "version": "gas-ir-v3-paired-accuracy-runtime-pareto-v1",
        "cohort": str(args.manifest.resolve()),
        "cohort_size": int(len(cohort)),
        "methods": table.to_dict("records"),
        "pending": pending,
        "comparability_note": (
            "Accuracy is paired on identical experiments. Runtime is real wall "
            "time under each method's reported resource; hardware is retained "
            "explicitly and should not be interpreted as hardware-normalized cost."
        ),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    if pending:
        print("\nPending:")
        for item in pending:
            print(f"  - {item}")
    print(f"\nCSV:  {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
