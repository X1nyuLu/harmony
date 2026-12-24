#!/usr/bin/env python3
"""Benchmark warm single-molecule FullML latency by heavy-atom stratum.

Each molecule is evaluated exactly once.  The script partitions the exact DFT
timing cohort by heavy-atom count and invokes the existing uncached warm FullML
benchmark once per stratum with molecule batch size one.  The resulting
single-molecule stage latencies are merged into the JSON consumed by the
manuscript Figure 4 script.  Model loading and warm-up remain outside the
reported timing contract.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE_A = {
    "energy-forces-ckpt": REPO_ROOT / "checkpoints/qme14s-sp/energy-forces/equiformer_v3_l6_c128_d6_grad/2026-07-29-09-36-799055/epoch197.pth",
    "Hi-ckpt": REPO_ROOT / "checkpoints/qme14s-opt/Hi/equiformer_v3_l6_c128_d6/2026-07-31-08-11-5dfeca/epoch199.pth",
    "Hij-ckpt": REPO_ROOT / "checkpoints/qme14s-opt/Hij/equiformer_v3_l6_c128_d6/2026-07-31-08-12-8652e3/epoch198.pth",
    "dd-ckpt": REPO_ROOT / "checkpoints/qme14s-opt/dedipole/equiformer_v3_l6_c128_d6/2026-07-31-08-08-6c2d8d/epoch197.pth",
    "dp-ckpt": REPO_ROOT / "checkpoints/qme14s-opt/depolar/equiformer_v3_l6_c128_d6/2026-07-31-08-10-713173/epoch91.pth",
}
DEFAULT_HARMONET = REPO_ROOT / "checkpoints/harmospec-v3-eqv3-fullml/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes/2026-09-02-03-40-dc9472/epoch112.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dft-timing-csv",
        type=Path,
        default=REPO_ROOT / "results/figure4_efficiency/stage_replacement/dft_timing_per_molecule.csv",
    )
    parser.add_argument("--ds", default="harmospec-v3")
    parser.add_argument("--output-ds", default="harmospec-v3-eqv3-fullml")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "datasets")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--energy-forces-ckpt", type=Path, default=DEFAULT_STAGE_A["energy-forces-ckpt"])
    parser.add_argument("--Hi-ckpt", type=Path, default=DEFAULT_STAGE_A["Hi-ckpt"])
    parser.add_argument("--Hij-ckpt", type=Path, default=DEFAULT_STAGE_A["Hij-ckpt"])
    parser.add_argument("--dd-ckpt", type=Path, default=DEFAULT_STAGE_A["dd-ckpt"])
    parser.add_argument("--dp-ckpt", type=Path, default=DEFAULT_STAGE_A["dp-ckpt"])
    parser.add_argument("--harmonet-ckpt", type=Path, default=DEFAULT_HARMONET)
    parser.add_argument("--opt-batch-size", type=int, default=1)
    parser.add_argument("--batched-fire-steps", type=int, default=200)
    parser.add_argument("--stage-b-batch-size", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument(
        "--heavy-atom-boundaries",
        type=int,
        nargs="+",
        default=[8, 14, 22],
        help="Inclusive upper boundaries; the final stratum is open-ended",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results/figure4_efficiency/stage_replacement/heavy_atom_scaling",
    )
    parser.add_argument(
        "--combined-output",
        type=Path,
        default=REPO_ROOT / "results/figure4_efficiency/stage_replacement/eqv3_timing.json",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    boundaries = sorted(set(args.heavy_atom_boundaries))
    if boundaries != args.heavy_atom_boundaries or any(value < 1 for value in boundaries):
        raise ValueError("--heavy-atom-boundaries must be unique, positive, and increasing")
    if args.opt_batch_size < 1 or args.stage_b_batch_size < 1:
        raise ValueError("Batch sizes must be positive")
    if args.opt_batch_size != 1 or args.stage_b_batch_size != 1:
        raise ValueError(
            "Figure 4 uses single-molecule serial latency: require "
            "--opt-batch-size 1 and --stage-b-batch-size 1. Use "
            "build_full_ml_dataset.py --benchmark-warm directly for a "
            "separate throughput benchmark."
        )

    required_paths = [
        args.dft_timing_csv,
        args.energy_forces_ckpt,
        args.Hi_ckpt,
        args.Hij_ckpt,
        args.dd_ckpt,
        args.dp_ckpt,
        args.harmonet_ckpt,
    ]
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    cohort = pd.read_csv(args.dft_timing_csv)
    required_columns = {"canonical_smiles", "heavy_atom_count"}
    missing_columns = required_columns.difference(cohort.columns)
    if missing_columns:
        raise KeyError(f"{args.dft_timing_csv} lacks {sorted(missing_columns)}")
    if "usable" in cohort.columns:
        usable = cohort["usable"].map(
            lambda value: str(value).strip().lower() in {"1", "true", "t", "yes"}
        )
        cohort = cohort[usable].copy()
    else:
        cohort["usable"] = True
    if cohort["canonical_smiles"].duplicated().any():
        raise ValueError("DFT timing cohort contains duplicate canonical_smiles")
    if cohort["heavy_atom_count"].isna().any():
        raise ValueError("DFT timing cohort contains missing heavy_atom_count")

    bin_edges = [-np.inf, *boundaries, np.inf]
    bin_keys = [f"le_{boundaries[0]}"]
    bin_labels = [f"≤{boundaries[0]}"]
    bin_mins = [None]
    bin_maxs = [boundaries[0]]
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        bin_keys.append(f"{lower + 1}_{upper}")
        bin_labels.append(f"{lower + 1}–{upper}")
        bin_mins.append(lower + 1)
        bin_maxs.append(upper)
    bin_keys.append(f"ge_{boundaries[-1] + 1}")
    bin_labels.append(f"≥{boundaries[-1] + 1}")
    bin_mins.append(boundaries[-1] + 1)
    bin_maxs.append(None)

    cohort["heavy_atom_stratum"] = pd.cut(
        cohort["heavy_atom_count"],
        bins=bin_edges,
        labels=bin_keys,
        right=True,
    )
    if cohort["heavy_atom_stratum"].isna().any():
        raise ValueError("Some molecules were not assigned to a heavy-atom stratum")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    builder = REPO_ROOT / "scripts/harmospec/build_full_ml_dataset.py"
    stratum_results = []

    for bin_key, bin_label, minimum, maximum in zip(
        bin_keys, bin_labels, bin_mins, bin_maxs
    ):
        subset = cohort[cohort["heavy_atom_stratum"] == bin_key].copy()
        if subset.empty:
            raise ValueError(f"Heavy-atom stratum {bin_label} is empty")
        cohort_path = args.output_dir / f"cohort_{bin_key}.csv"
        result_path = args.output_dir / f"eqv3_timing_{bin_key}.json"
        subset[
            ["canonical_smiles", "heavy_atom_count", "source", "source_record_id", "usable"]
        ].to_csv(cohort_path, index=False)

        command = [
            sys.executable,
            str(builder),
            "--energy-forces-ckpt", str(args.energy_forces_ckpt),
            "--Hi-ckpt", str(args.Hi_ckpt),
            "--Hij-ckpt", str(args.Hij_ckpt),
            "--dd-ckpt", str(args.dd_ckpt),
            "--dp-ckpt", str(args.dp_ckpt),
            "--ds", args.ds,
            "--output-ds", args.output_ds,
            "--data-root", str(args.data_root),
            "--device", args.device,
            "--batched-opt",
            "--opt-batch-size", str(args.opt_batch_size),
            "--batched-fire-steps", str(args.batched_fire_steps),
            "--benchmark-warm",
            "--harmonet-ckpt", str(args.harmonet_ckpt),
            "--benchmark-split", "test",
            "--benchmark-molecule-csv", str(cohort_path),
            "--benchmark-stage-b-batch-size", str(args.stage_b_batch_size),
            "--benchmark-warmup-steps", str(args.warmup_steps),
            "--benchmark-output", str(result_path),
        ]
        print(f"\n[{bin_label}] n={len(subset)}")
        print(" ".join(command))
        if args.dry_run:
            continue

        reuse = False
        if result_path.is_file() and not args.overwrite:
            previous = json.loads(result_path.read_text())
            previous_configuration = previous.get("configuration", {})
            previous_stage_a = previous_configuration.get(
                "stage_a_checkpoints", {}
            )
            expected_stage_a = {
                "energy_forces": args.energy_forces_ckpt,
                "Hi": args.Hi_ckpt,
                "Hij": args.Hij_ckpt,
                "dedipole": args.dd_ckpt,
                "depolar": args.dp_ckpt,
            }
            checkpoint_match = True
            for checkpoint_name, expected_path in expected_stage_a.items():
                previous_value = previous_stage_a.get(checkpoint_name, {})
                previous_path = (
                    previous_value.get("path", "")
                    if isinstance(previous_value, dict)
                    else previous_value
                )
                checkpoint_match &= bool(
                    previous_path
                    and Path(previous_path).resolve() == expected_path.resolve()
                )
            reuse = bool(
                int(previous.get("requested_molecules", -1)) == len(subset)
                and int(previous.get("completed_molecules", -1)) == len(subset)
                and int(previous.get("failed_molecules", -1)) == 0
                and Path(previous_configuration.get(
                    "benchmark_molecule_csv", ""
                )).resolve() == cohort_path.resolve()
                and int(previous_configuration.get("opt_batch_size", -1))
                == args.opt_batch_size
                and int(previous_configuration.get("stage_b_batch_size", -1))
                == args.stage_b_batch_size
                and Path(previous_configuration.get(
                    "harmonet_checkpoint", ""
                )).resolve() == args.harmonet_ckpt.resolve()
                and checkpoint_match
            )
        if reuse:
            print(f"Reusing complete stratum output: {result_path}")
        else:
            subprocess.run(command, cwd=REPO_ROOT, check=True)

        result = json.loads(result_path.read_text())
        if int(result["requested_molecules"]) != len(subset):
            raise ValueError(f"Cohort mismatch in {result_path}")
        if int(result["completed_molecules"]) != len(subset):
            raise RuntimeError(f"Incomplete heavy-atom stratum: {result_path}")
        stratum_results.append(
            {
                "key": bin_key,
                "label": bin_label,
                "minimum_heavy_atoms": minimum,
                "maximum_heavy_atoms": maximum,
                "requested_molecules": len(subset),
                "completed_molecules": int(result["completed_molecules"]),
                "failed_molecules": int(result["failed_molecules"]),
                "mean_heavy_atoms": float(subset["heavy_atom_count"].mean()),
                "median_heavy_atoms": float(subset["heavy_atom_count"].median()),
                "timing_seconds": result["timing_seconds"],
                "warm_end_to_end_seconds": float(result["warm_end_to_end_seconds"]),
                "seconds_per_molecule_for_both_modalities": float(
                    result["seconds_per_molecule_for_both_modalities"]
                ),
                "stage_a_peak_gpu_mib": float(result["stage_a_peak_gpu_mib"]),
                "stage_b_peak_gpu_mib": float(result["stage_b_peak_gpu_mib"]),
                "output": str(result_path.resolve()),
            }
        )

    if args.dry_run:
        print("Dry run complete; no benchmark or merged output was written")
        return

    timing_keys = list(stratum_results[0]["timing_seconds"])
    combined_timing = {
        key: float(sum(row["timing_seconds"][key] for row in stratum_results))
        for key in timing_keys
    }
    completed = int(sum(row["completed_molecules"] for row in stratum_results))
    requested = int(sum(row["requested_molecules"] for row in stratum_results))
    failed = int(sum(row["failed_molecules"] for row in stratum_results))
    combined = {
        "benchmark": "warm_smiles_to_experimental_ir_and_raman_stratified",
        "measurement_protocol": "single_molecule_serial_latency",
        "cold_start_included": False,
        "cache_used": False,
        "cohort_selection_lmdb_scan_included": False,
        "stage_b_source_record_read_included": True,
        "intermediate_theory_disk_io_included": False,
        "source_dataset": args.ds,
        "source_split": "test",
        "requested_molecules": requested,
        "completed_molecules": completed,
        "failed_molecules": failed,
        "experimental_spectra_emitted": 2 * completed,
        "timing_seconds": combined_timing,
        "warm_end_to_end_seconds": float(sum(combined_timing.values())),
        "seconds_per_molecule_for_both_modalities": float(
            sum(combined_timing.values()) / completed
        ),
        "molecules_per_second": float(completed / sum(combined_timing.values())),
        "experimental_spectra_per_second": float(
            2 * completed / sum(combined_timing.values())
        ),
        "stage_a_peak_gpu_mib": float(
            max(row["stage_a_peak_gpu_mib"] for row in stratum_results)
        ),
        "stage_b_peak_gpu_mib": float(
            max(row["stage_b_peak_gpu_mib"] for row in stratum_results)
        ),
        "heavy_atom_stratification": stratum_results,
        "configuration": {
            "opt_batch_size": args.opt_batch_size,
            "stage_b_batch_size": args.stage_b_batch_size,
            "warmup_steps_per_stratum": args.warmup_steps,
            "heavy_atom_boundaries": boundaries,
            "benchmark_molecule_csv": str(args.dft_timing_csv.resolve()),
            "cross_molecule_batching": False,
            "homogeneous_heavy_atom_strata": True,
            "stage_a_checkpoints": {
                "energy_forces": str(args.energy_forces_ckpt.resolve()),
                "Hi": str(args.Hi_ckpt.resolve()),
                "Hij": str(args.Hij_ckpt.resolve()),
                "dedipole": str(args.dd_ckpt.resolve()),
                "depolar": str(args.dp_ckpt.resolve()),
            },
            "harmonet_checkpoint": str(args.harmonet_ckpt.resolve()),
        },
        "hardware": json.loads(Path(stratum_results[0]["output"]).read_text()).get(
            "hardware", {}
        ),
        "failures": [],
    }
    args.combined_output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=args.combined_output.parent, delete=False
    ) as handle:
        json.dump(combined, handle, indent=2)
        handle.write("\n")
        temporary_path = Path(handle.name)
    os.replace(temporary_path, args.combined_output)

    scaling_rows = []
    for row in stratum_results:
        output = dict(row)
        timing = output.pop("timing_seconds")
        output.update(
            {
                f"{key}_per_molecule": float(value / row["completed_molecules"])
                for key, value in timing.items()
            }
        )
        scaling_rows.append(output)
    scaling_path = args.output_dir / "eqv3_heavy_atom_scaling.csv"
    pd.DataFrame(scaling_rows).to_csv(scaling_path, index=False)
    print(json.dumps(combined, indent=2))
    print(f"Combined benchmark: {args.combined_output}")
    print(f"Scaling table: {scaling_path}")


if __name__ == "__main__":
    main()
