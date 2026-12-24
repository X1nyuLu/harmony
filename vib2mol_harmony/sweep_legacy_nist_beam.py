"""Select Vib2Mol-v1 NIST beam settings on validation top-10, then test once.

This script never chooses parameters using the test set. It reuses completed
candidate exports after interruption and ranks settings by formula-filtered
validation recall@10 (ties: recall@1, then smaller beam).
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from .utils import ROOT
from .utils import sha256
from .legacy_nist_export import DEFAULT_GENERATOR


def configuration_name(beam_size, temperature):
    return f"beam{beam_size}_temp{temperature:g}".replace(".", "p")


def checked_manifest(directory, checkpoint, beam_size, temperature, limit):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest.get("split") != "eval"
            or manifest.get("beam_size") != beam_size
            or manifest.get("rerank_topk") != 10
            or manifest.get("temperature") != temperature
            or manifest.get("generator_sha256") != sha256(checkpoint)
            or manifest.get("limit") != limit):
        raise ValueError(f"Incompatible existing candidate export: {directory}")
    return manifest


def export(args, split, beam_size, temperature, output):
    command = [
        sys.executable, "-m", "vib2mol_harmony.legacy_nist_export",
        "--split", split,
        "--generator", str(args.generator),
        "--beam-size", str(beam_size),
        "--topk", "10",
        "--temperature", str(temperature),
        "--batch-size", str(args.batch_size),
        "--device", args.device,
        "--output-dir", str(output),
    ]
    if args.limit is not None:
        command.extend(("--limit", str(args.limit)))
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--beam-sizes", type=int, nargs="+", default=(10, 20, 40))
    parser.add_argument("--temperatures", type=float, nargs="+",
                        default=(1.0, 2.0, 3.5, 5.0))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Smoke test only")
    parser.add_argument("--export-best-test", action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.export_best_test and args.limit is not None:
        raise ValueError("Cannot select a test configuration from a smoke subset")
    if any(value < 10 for value in args.beam_sizes):
        raise ValueError("Recall@10 needs beam size at least 10")
    if any(value <= 0 for value in args.temperatures):
        raise ValueError("Temperature must be positive")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    args.generator = args.generator.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for beam_size in args.beam_sizes:
        for temperature in args.temperatures:
            name = configuration_name(beam_size, temperature)
            directory = args.output_root / name
            if directory.exists():
                manifest = checked_manifest(
                    directory, args.generator, beam_size, temperature,
                    args.limit,
                )
            else:
                export(args, "eval", beam_size, temperature, directory)
                manifest = checked_manifest(
                    directory, args.generator, beam_size, temperature,
                    args.limit,
                )
            metrics = manifest["candidate_summary"]
            rows.append({
                "name": name,
                "beam_size": beam_size,
                "temperature": temperature,
                "records": manifest["records"],
                "top1": metrics["topk"]["1"],
                "top3": metrics["topk"]["3"],
                "top5": metrics["topk"]["5"],
                "top10": metrics["topk"]["10"],
                "zero_candidate_records": metrics["zero_candidate_records"],
                "mean_candidates_per_record": metrics["mean_candidates_per_record"],
                "candidate_dir": str(directory.resolve()),
            })
            rows.sort(key=lambda row: (
                -row["top10"], -row["top1"], row["beam_size"],
                row["temperature"],
            ))
            (args.output_root / "leaderboard.json").write_text(
                json.dumps(rows, indent=2) + "\n"
            )
            with (args.output_root / "leaderboard.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    best = rows[0]
    report = {"selected_on": "NIST eval formula-filtered recall@10",
              "validation_best": best, "evaluated_configurations": len(rows)}
    if args.export_best_test:
        destination = args.output_root / f"best_test_{best['name']}"
        if not destination.exists():
            export(args, "test", best["beam_size"], best["temperature"],
                   destination)
        manifest = json.loads((destination / "manifest.json").read_text())
        if (manifest.get("split") != "test"
                or manifest.get("beam_size") != best["beam_size"]
                or manifest.get("temperature") != best["temperature"]
                or manifest.get("rerank_topk") != 10
                or manifest.get("generator_sha256") != sha256(args.generator)
                or not manifest.get("full_cohort")):
            raise ValueError("Existing final-test export differs from selection")
        report["test_candidates"] = str(destination.resolve())
        report["test_top10"] = manifest["candidate_summary"]["topk"]["10"]
        report["test_top1"] = manifest["candidate_summary"]["topk"]["1"]
    (args.output_root / "selection.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
