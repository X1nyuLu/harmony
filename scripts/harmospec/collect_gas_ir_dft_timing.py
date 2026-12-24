#!/usr/bin/env python3
"""Match a gas-IR benchmark panel to Gaussian DFT opt+freq timings.

The historical NIST calculation directory uses ``NISTIR-<index>`` names and
stores the corresponding SMILES in ``nist_ir_label.json``.  A molecule may
occur more than once, so canonical SMILES alone is not always sufficient.  For
duplicate candidates this script compares the unscaled normal-mode frequencies
stored in HarmoSpec with the frequencies parsed from each Gaussian log and
selects the closest calculation.

Only exact molecular-graph matches are accepted.  Formula-only matches are
deliberately rejected because they can silently substitute another isomer.
Gaussian used a combined ``opt freq`` route whose internal Link1 frequency
step writes a second timing record.  The script therefore reports optimization,
frequency, and total wall times independently when that two-step signature is
present.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


DEFAULT_NIST_DIR = Path("datasets/gaussian/nist_ir")
TIME_PATTERN = re.compile(
    r"(?P<days>\d+)\s+days\s+(?P<hours>\d+)\s+hours\s+"
    r"(?P<minutes>\d+)\s+minutes\s+(?P<seconds>[\d.]+)\s+seconds",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect Gaussian DFT opt+freq timings for the gas IR panel"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("md_runs/gas_ir_ai2md_benchmark/manifest.csv"),
    )
    parser.add_argument("--ds", default="harmospec-v2")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--nist-dir", type=Path, default=DEFAULT_NIST_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("md_runs/gas_ir_ai2md_benchmark"),
    )
    parser.add_argument(
        "--max-mode-rmse",
        type=float,
        default=5.0,
        help="Reject duplicate-SMILES matches above this frequency RMSE (cm^-1)",
    )
    return parser.parse_args()


def canonical_smiles(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _seconds(match: re.Match) -> float:
    values = match.groupdict()
    return (
        float(values["days"]) * 86400.0
        + float(values["hours"]) * 3600.0
        + float(values["minutes"]) * 60.0
        + float(values["seconds"])
    )


def _timing_values(text: str, label: str) -> list[float]:
    pattern = re.compile(re.escape(label) + r":\s*" + TIME_PATTERN.pattern, re.I)
    return [_seconds(match) for match in pattern.finditer(text)]


def _float_blocks(text: str, label: str) -> np.ndarray:
    values = []
    pattern = re.compile(re.escape(label) + r"\s*--([^\n]+)")
    for block in pattern.findall(text):
        for value in block.split():
            try:
                values.append(float(value.replace("D", "E")))
            except ValueError:
                pass
    return np.asarray(values, dtype=np.float64)


def _route(text: str) -> str:
    match = re.search(r"^\s*(#[^\n]*(?:\n(?!\s*-{4})[^\n]*)*)", text, re.M)
    if match is None:
        return ""
    return " ".join(match.group(1).split())


def parse_gaussian_log(path: Path) -> dict:
    text = path.read_text(errors="ignore")
    frequencies = _float_blocks(text, "Frequencies")
    intensities = _float_blocks(text, "IR Inten")
    elapsed = _timing_values(text, "Elapsed time")
    cpu = _timing_values(text, "Job cpu time")
    route = _route(text)
    route_lower = route.lower()
    normal_positions = [m.start() for m in re.finditer("Normal termination", text)]
    error_positions = [m.start() for m in re.finditer("Error termination", text)]
    normal = bool(normal_positions) and (
        not error_positions or normal_positions[-1] > error_positions[-1]
    )
    nproc_match = re.search(r"%nprocshared\s*=\s*(\d+)", text, re.I)
    memory_match = re.search(r"%mem\s*=\s*([^\s]+)", text, re.I)
    internal_frequency_step = bool(
        re.search(r"Proceeding to internal job step number\s+2", text, re.I)
        and re.search(r"#P\s+Geom=AllCheck.*?\bFreq\b", text, re.I | re.S)
    )
    stage_timing_available = (
        internal_frequency_step and len(elapsed) >= 2 and len(cpu) >= 2
    )
    return {
        "path": str(path.resolve()),
        "route": route,
        "is_opt_freq": bool(re.search(r"\bopt(?:\b|=)", route_lower))
        and bool(re.search(r"\bfreq(?:\b|=)", route_lower)),
        "normal_termination": normal,
        "normal_termination_count": len(normal_positions),
        "optimization_completed": "Optimization completed" in text,
        "frequency_count": int(frequencies.size),
        "negative_frequency_count": int(np.sum(frequencies < 0)),
        "minimum_frequency_cm1": (
            float(frequencies.min()) if frequencies.size else float("nan")
        ),
        "frequencies": frequencies,
        "ir_intensities": intensities,
        # Summation supports concatenated/restarted logs and reflects all work
        # contained in the file. Ordinary one-job logs contain one entry.
        "elapsed_seconds": float(sum(elapsed)) if elapsed else float("nan"),
        "cpu_seconds": float(sum(cpu)) if cpu else float("nan"),
        "stage_timing_available": stage_timing_available,
        "opt_elapsed_seconds": (
            float(elapsed[0]) if stage_timing_available else float("nan")
        ),
        "freq_elapsed_seconds": (
            float(sum(elapsed[1:])) if stage_timing_available else float("nan")
        ),
        "opt_cpu_seconds": (
            float(cpu[0]) if stage_timing_available else float("nan")
        ),
        "freq_cpu_seconds": (
            float(sum(cpu[1:])) if stage_timing_available else float("nan")
        ),
        "elapsed_entries": len(elapsed),
        "cpu_entries": len(cpu),
        "nproc_shared": int(nproc_match.group(1)) if nproc_match else None,
        "memory": memory_match.group(1) if memory_match else "",
    }


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape or left.size == 0:
        return float("nan")
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0:
        return float("nan")
    return float(np.dot(left, right) / denominator)


def _mode_match(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.shape != candidate.shape or reference.size == 0:
        return float("inf")
    return float(np.sqrt(np.mean(np.square(reference - candidate))))


def load_reference_modes(
    manifest: pd.DataFrame, dataset_path: Path
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)
    references = {}
    env = lmdb.open(
        str(dataset_path), subdir=False, readonly=True, lock=False, readahead=False
    )
    with env.begin() as transaction:
        for index in sorted(set(manifest["record_index"].astype(int))):
            raw = transaction.get(str(index).encode())
            if raw is None:
                raise KeyError(f"record {index} is absent from {dataset_path}")
            record = pickle.loads(raw)
            frequencies = np.asarray(
                record.get("mode_frequency_raw", record.get("mode_frequency", [])),
                dtype=np.float64,
            )
            intensities = np.asarray(
                record.get("mode_ir_intensity", []), dtype=np.float64
            )
            references[index] = (frequencies, intensities)
    env.close()
    return references


def _finite_statistics(values: pd.Series) -> dict:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {"count": 0}
    return {
        "count": int(array.size),
        "sum_seconds": float(array.sum()),
        "mean_seconds": float(array.mean()),
        "std_seconds": float(array.std()),
        "median_seconds": float(np.median(array)),
        "min_seconds": float(array.min()),
        "max_seconds": float(array.max()),
        "p25_seconds": float(np.quantile(array, 0.25)),
        "p75_seconds": float(np.quantile(array, 0.75)),
    }


def collect(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    label_path = args.nist_dir / "nist_ir_label.json"
    log_dir = args.nist_dir / "nist_ir_log"
    if not label_path.is_file() or not log_dir.is_dir():
        raise FileNotFoundError(
            f"expected nist_ir_label.json and nist_ir_log under {args.nist_dir}"
        )

    manifest = pd.read_csv(args.manifest)
    required = {"panel_index", "record_index", "canonical_smiles"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    dataset_path = Path("datasets") / args.ds / f"{args.split}.lmdb"
    references = load_reference_modes(manifest, dataset_path)

    labels = json.loads(label_path.read_text())
    candidates_by_smiles: dict[str, list[str]] = defaultdict(list)
    for index, smiles in labels.items():
        canonical = canonical_smiles(smiles)
        if canonical is not None:
            candidates_by_smiles[canonical].append(str(index))

    parsed_cache = {}
    output_rows = []
    unmatched = []
    for record in manifest.to_dict("records"):
        canonical = canonical_smiles(record["canonical_smiles"])
        candidates = candidates_by_smiles.get(canonical, [])
        reference_frequency, reference_intensity = references[int(record["record_index"])]
        ranked = []
        for index in candidates:
            path = log_dir / f"NISTIR-{index}.log"
            if not path.is_file():
                continue
            parsed = parsed_cache.setdefault(index, parse_gaussian_log(path))
            frequency_rmse = _mode_match(
                reference_frequency, parsed["frequencies"]
            )
            intensity_cosine = _cosine(
                reference_intensity, parsed["ir_intensities"]
            )
            ranked.append((frequency_rmse, -np.nan_to_num(intensity_cosine), index))

        row = dict(record)
        row["dft_candidate_count"] = len(ranked)
        if not ranked:
            row.update(
                {
                    "dft_match_status": "no_exact_smiles_log",
                    "dft_nist_index": "",
                    "dft_usable_timing": False,
                }
            )
            unmatched.append(
                {
                    "panel_index": int(record["panel_index"]),
                    "canonical_smiles": record["canonical_smiles"],
                    "reason": "no_exact_smiles_log",
                }
            )
            output_rows.append(row)
            continue

        ranked.sort()
        best_rmse, negative_cosine, best_index = ranked[0]
        second_rmse = ranked[1][0] if len(ranked) > 1 else float("nan")
        parsed = parsed_cache[best_index]
        accepted = math.isfinite(best_rmse) and best_rmse <= args.max_mode_rmse
        usable = (
            accepted
            and parsed["normal_termination"]
            and parsed["is_opt_freq"]
            and math.isfinite(parsed["elapsed_seconds"])
        )
        if not accepted:
            status = "mode_mismatch"
        elif not parsed["normal_termination"]:
            status = "abnormal_termination"
        elif not parsed["is_opt_freq"]:
            status = "not_combined_opt_freq"
        elif not math.isfinite(parsed["elapsed_seconds"]):
            status = "missing_elapsed_time"
        else:
            status = "matched"

        row.update(
            {
                "dft_match_status": status,
                "dft_nist_index": int(best_index),
                "dft_log_path": parsed["path"],
                "dft_mode_frequency_rmse_cm1": best_rmse,
                "dft_second_candidate_rmse_cm1": second_rmse,
                "dft_mode_ir_intensity_cosine": -negative_cosine,
                "dft_usable_timing": usable,
                "dft_elapsed_seconds": parsed["elapsed_seconds"],
                "dft_cpu_seconds": parsed["cpu_seconds"],
                "dft_stage_timing_available": parsed["stage_timing_available"],
                "dft_opt_elapsed_seconds": parsed["opt_elapsed_seconds"],
                "dft_freq_elapsed_seconds": parsed["freq_elapsed_seconds"],
                "dft_opt_cpu_seconds": parsed["opt_cpu_seconds"],
                "dft_freq_cpu_seconds": parsed["freq_cpu_seconds"],
                "dft_elapsed_entries": parsed["elapsed_entries"],
                "dft_cpu_entries": parsed["cpu_entries"],
                "dft_nproc_shared": parsed["nproc_shared"],
                "dft_memory": parsed["memory"],
                "dft_route": parsed["route"],
                "dft_normal_termination": parsed["normal_termination"],
                "dft_optimization_completed": parsed["optimization_completed"],
                "dft_frequency_count": parsed["frequency_count"],
                "dft_negative_frequency_count": parsed["negative_frequency_count"],
                "dft_minimum_frequency_cm1": parsed["minimum_frequency_cm1"],
            }
        )
        if not usable:
            unmatched.append(
                {
                    "panel_index": int(record["panel_index"]),
                    "canonical_smiles": record["canonical_smiles"],
                    "reason": status,
                    "best_mode_rmse_cm1": best_rmse,
                }
            )
        output_rows.append(row)

    table = pd.DataFrame(output_rows).sort_values("panel_index")
    usable_table = table[table["dft_usable_timing"].fillna(False)].copy()
    by_stratum = {
        str(key): _finite_statistics(group["dft_elapsed_seconds"])
        for key, group in usable_table.groupby("stratum", sort=False)
    }
    by_heavy_atoms = {
        str(int(key)): _finite_statistics(group["dft_elapsed_seconds"])
        for key, group in usable_table.groupby("heavy_atom_count", sort=True)
    }
    summary = {
        "version": "gas-ir-dft-opt-freq-timing-v1",
        "manifest": str(args.manifest.resolve()),
        "dataset": args.ds,
        "split": args.split,
        "nist_calculation_directory": str(args.nist_dir.resolve()),
        "matching": {
            "method": "canonical_smiles_then_minimum_raw_mode_frequency_rmse",
            "max_mode_rmse_cm1": args.max_mode_rmse,
            "panel_records": int(len(table)),
            "exact_smiles_log_matches": int(
                (pd.to_numeric(table["dft_candidate_count"], errors="coerce") > 0).sum()
            ),
            "usable_normal_opt_freq_timings": int(len(usable_table)),
            "unmatched_or_unusable": unmatched,
        },
        "timing_definition": {
            "total": "sum of all Gaussian job-step elapsed-time records",
            "optimization": "first elapsed-time record of the combined opt+freq job",
            "frequency": "remaining internal Link1 frequency-step elapsed-time records",
        },
        "elapsed_time": _finite_statistics(usable_table["dft_elapsed_seconds"]),
        "optimization_elapsed_time": _finite_statistics(
            usable_table["dft_opt_elapsed_seconds"]
        ),
        "frequency_elapsed_time": _finite_statistics(
            usable_table["dft_freq_elapsed_seconds"]
        ),
        "cpu_time": _finite_statistics(usable_table["dft_cpu_seconds"]),
        "by_stratum": by_stratum,
        "by_heavy_atom_count": by_heavy_atoms,
        "resource_counts": {
            "nproc_shared": {
                str(key): int(value)
                for key, value in Counter(
                    usable_table["dft_nproc_shared"].dropna().astype(int)
                ).items()
            },
            "memory": {
                str(key): int(value)
                for key, value in Counter(usable_table["dft_memory"]).items()
            },
            "route": {
                str(key): int(value)
                for key, value in Counter(usable_table["dft_route"]).items()
            },
        },
    }
    return table, summary


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.warning")
    table, summary = collect(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "dft_timing.csv"
    summary_path = args.output_dir / "dft_timing_summary.json"
    table.to_csv(csv_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"DFT timing table: {csv_path}")
    print(f"DFT timing summary: {summary_path}")


if __name__ == "__main__":
    main()
