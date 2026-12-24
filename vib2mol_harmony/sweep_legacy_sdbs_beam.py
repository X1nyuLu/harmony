"""Select old-SDBS beam settings on validation oracle@10, then export test.

Only formula-filtered candidate recall is used to choose the setting. The
legacy matching reranker and HARMONY are not run during the sweep. Completed
exports with matching provenance are reused after interruption.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from .utils import ROOT
from .utils import sha256
from .legacy_sdbs_rerank import DEFAULT_LEGACY


DEFAULT_GENERATOR = (
    "checkpoints/sdbs/ir-raman-kekule_smiles-formula/"
    "vib2mol_matching_shared_mask/2025-12-21-12-03-092b51/"
    "epoch665_acc73.pth"
)


def configuration_name(beam_size, temperature):
    return f"beam{beam_size}_temp{temperature:g}".replace(".", "p")


def checked_manifest(directory, args, split, beam_size, temperature):
    manifest = json.loads((directory / "manifest.json").read_text())
    source = (args.legacy_repo / "datasets/vibench/sdbs" /
              f"sdbs_{split}.lmdb")
    generator = (args.legacy_repo / args.generator).resolve()
    expected = {
        "split": split,
        "beam_size": beam_size,
        "batch_size": args.batch_size,
        "rerank_topk": 10,
        "temperature": temperature,
        "generator_sha256": sha256(generator),
        "legacy_test_sha256": sha256(source),
        "generator_model": args.generator_model,
        "limit": args.limit,
        "matching_skipped": True,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"Incompatible existing export {directory}: {key} differs")
    if split == "test" and not manifest.get("full_cohort"):
        raise ValueError("The selected test export is not a full cohort")
    return manifest


def export(args, split, beam_size, temperature, directory):
    command = [
        sys.executable, "-m", "vib2mol_harmony.legacy_sdbs_rerank",
        "export", "--split", split,
        "--legacy-repo", str(args.legacy_repo),
        "--generator", args.generator,
        "--generator-model", args.generator_model,
        "--beam-size", str(beam_size),
        "--batch-size", str(args.batch_size),
        "--topk", "10",
        "--temperature", str(temperature),
        "--skip-matching",
        "--device", args.device,
        "--output-dir", str(directory),
    ]
    if args.limit is not None:
        command.extend(("--limit", str(args.limit)))
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-repo", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--generator", default=DEFAULT_GENERATOR)
    parser.add_argument("--generator-model", default="vib2mol_matching_shared_mask",
                        choices=("vib2mol_matching_shared",
                                 "vib2mol_matching_shared_mask"))
    parser.add_argument("--beam-sizes", type=int, nargs="+", default=(10, 20, 40))
    parser.add_argument("--temperatures", type=float, nargs="+",
                        default=(1.0, 2.0, 3.5, 5.0))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Smoke test only")
    parser.add_argument("--export-best-test", action="store_true")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if args.export_best_test and args.limit is not None:
        raise ValueError("Cannot choose a final test setting from a smoke subset")
    if any(value < 10 for value in args.beam_sizes):
        raise ValueError("Recall@10 requires beam size >= 10")
    if any(value <= 0 for value in args.temperatures):
        raise ValueError("Temperatures must be positive")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    args.legacy_repo = args.legacy_repo.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for beam_size in args.beam_sizes:
        for temperature in args.temperatures:
            name = configuration_name(beam_size, temperature)
            directory = args.output_root / name
            if not directory.exists():
                export(args, "eval", beam_size, temperature, directory)
            manifest = checked_manifest(
                directory, args, "eval", beam_size, temperature)
            metric = manifest["candidate_summary"]
            recall = metric["oracle_at_k"]
            rows.append({
                "name": name,
                "beam_size": beam_size,
                "temperature": temperature,
                "records": manifest["records"],
                "top1": recall["1"],
                "top3": recall["3"],
                "top5": recall["5"],
                "top10": recall["10"],
                "zero_candidate_records": metric["zero_candidate_records"],
                "mean_candidates_per_record": metric["mean_candidates_per_record"],
                "candidate_dir": str(directory.resolve()),
            })
            rows.sort(key=lambda row: (
                -row["top10"], -row["top1"], row["beam_size"],
                row["temperature"]))
            (args.output_root / "leaderboard.json").write_text(
                json.dumps(rows, indent=2) + "\n")
            with (args.output_root / "leaderboard.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    best = rows[0]
    report = {
        "selected_on": "SDBS eval formula-filtered oracle@10",
        "validation_best": best,
        "evaluated_configurations": len(rows),
    }
    if args.export_best_test:
        directory = args.output_root / f"best_test_{best['name']}"
        if not directory.exists():
            export(args, "test", best["beam_size"], best["temperature"],
                   directory)
        manifest = checked_manifest(
            directory, args, "test", best["beam_size"], best["temperature"])
        report["test_candidates"] = str(directory.resolve())
        report["test_top10"] = manifest["candidate_summary"]["oracle_at_k"]["10"]
        report["test_top1"] = manifest["candidate_summary"]["oracle_at_k"]["1"]
    (args.output_root / "selection.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
