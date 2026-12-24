"""Run a fixed 2x2 SDBS beam/model-count comparison with epoch999 generators.

The two factors are one versus two generators and beam width 10 versus 40.
Temperature (3.5), formula filtering, and the top-10 candidates *per
generator* stay fixed. Existing exports are reused only when their recorded
provenance matches this protocol. Run this on a GPU-VPS from the HARMONY root.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from .utils import ROOT
from .utils import sha256


LEGACY = (ROOT / "../vib2mol-v1").resolve()
GENERATORS = {
    "shared": (
        "vib2mol_matching_shared",
        "checkpoints/sdbs/ir-raman-kekule_smiles-formula/"
        "vib2mol_matching_shared/2025-07-18-02-20-a2c37b/epoch999.pth",
    ),
    "mask": (
        "vib2mol_matching_shared_mask",
        "checkpoints/sdbs/ir-raman-kekule_smiles-formula/"
        "vib2mol_matching_shared_mask/2025-12-21-12-03-092b51/epoch999.pth",
    ),
}
HARMONET = (
    ROOT / "checkpoints/harmospec-legacy-nist-sdbs-joint-v1/"
    "exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/"
    "2026-09-24-06-34-2dbc61/epoch22.pth"
)
HARMONIC_CACHE = (
    ROOT / "results/vib2mol_legacy_sdbs/harmony_rerank_epoch68/harmonic_cache"
)
MATCHER = (
    "checkpoints/sdbs/ir-raman-kekule_smiles/"
    "vib2mol_matching_shared/2025-07-16-15-24-9a8d24/epoch999.pth"
)


def run(command, dry_run):
    print(" ".join(map(str, command)), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def read_json(path):
    return json.loads(path.read_text())


def check_export(directory, model_name, checkpoint, beam):
    manifest = read_json(directory / "manifest.json")
    expected = {
        "generator_model": model_name,
        "generator_sha256": sha256(LEGACY / checkpoint),
        "legacy_test_sha256": sha256(
            LEGACY / "datasets/vibench/sdbs/sdbs_test.lmdb"
        ),
        "split": "test",
        "beam_size": beam,
        "temperature": 3.5,
        "rerank_topk": 10,
        "matching_skipped": True,
        "full_cohort": True,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Incompatible export {directory}: {key}")
    if not (directory / "candidates.jsonl").is_file():
        raise FileNotFoundError(directory / "candidates.jsonl")


def check_merge(directory, left, right):
    manifest = read_json(directory / "manifest.json")
    source_pools = manifest.get("source_pools", [])
    expected = [
        sha256(source / "candidates.jsonl") for source in (left, right)
    ]
    actual = [source.get("candidate_sha256") for source in source_pools]
    if actual != expected or not manifest.get("full_cohort"):
        raise ValueError(f"Incompatible merged pool {directory}")
    if not (directory / "candidates.jsonl").is_file():
        raise FileNotFoundError(directory / "candidates.jsonl")


def check_rerank(directory, candidates):
    manifest = read_json(directory / "manifest.json")
    if (manifest.get("candidate_file_sha256") !=
            sha256(candidates / "candidates.jsonl") or
            manifest.get("harmonet_sha256") != sha256(HARMONET)):
        raise ValueError(f"Incompatible HARMONY result {directory}")


def result_row(name, candidates, rerank, matching):
    pool = read_json(candidates / "manifest.json")
    result = read_json(rerank / "summary.json")
    native = read_json(matching / "summary.json")
    metrics = result["complete_candidate_coverage_only"]
    if result["complete_record_fraction"] != 1.0:
        raise ValueError(f"Incomplete reranking: {rerank}")
    if metrics["records"] != 282:
        raise ValueError(f"Unexpected SDBS cohort: {rerank}")
    return {
        "arm": name,
        "beam_size": 10 if name.endswith("b10") else 40,
        "generators": 1 if name.startswith("single") else 2,
        "records": metrics["records"],
        "mean_candidates": pool["candidate_summary"][
            "mean_candidates_per_record"
        ],
        "top1_first": metrics["formula_filtered_beam_top1"],
        "top1_matching": native["matching_top1"],
        "top1_harmony": metrics["harmony_reranked_top1"],
        "oracle": metrics["oracle_at_k"],
        "harmony_only_correct": metrics["harmony_only_correct"],
        "base_only_correct": metrics["base_only_correct"],
        "candidate_sha256": sha256(candidates / "candidates.jsonl"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path,
        default=ROOT / "results/vib2mol_legacy_sdbs/factorial_999_b10_b40_t35_k10",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--beam40-batch-size", type=int, default=4,
        help="Reduce beam-40 decoding memory; beam-10 keeps batch size 128.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.beam40_batch_size < 1:
        parser.error("--beam40-batch-size must be positive")
    output_root = args.output_root.resolve()
    legacy_python = ROOT / ".venv-vib2mol-v1/bin/python"

    if not args.report_only:
        for beam in (10, 40):
            batch_size = 128 if beam == 10 else args.beam40_batch_size
            for key, (model_name, checkpoint) in GENERATORS.items():
                directory = output_root / f"candidates/{key}_b{beam}"
                if not (directory / "manifest.json").is_file():
                    run([
                        legacy_python, "-m",
                        "vib2mol_harmony.legacy_sdbs_rerank", "export",
                        "--generator-model", model_name,
                        "--generator", checkpoint,
                        "--split", "test", "--beam-size", str(beam),
                        "--batch-size", str(batch_size),
                        "--temperature", "3.5", "--topk", "10",
                        "--skip-matching", "--device", args.device,
                        "--output-dir", directory,
                    ], args.dry_run)
                if not args.dry_run:
                    check_export(directory, model_name, checkpoint, beam)

            left = output_root / f"candidates/shared_b{beam}"
            right = output_root / f"candidates/mask_b{beam}"
            merged = output_root / f"candidates/dual_b{beam}"
            if not (merged / "manifest.json").is_file():
                run([
                    sys.executable, "-m",
                    "vib2mol_harmony.legacy_sdbs_rerank", "merge",
                    "--candidates-dir", left, right,
                    "--output-dir", merged,
                ], args.dry_run)
            if not args.dry_run:
                check_merge(merged, left, right)

        for beam in (10, 40):
            for arm, pool in (("single", "mask"), ("dual", "dual")):
                name = f"{arm}_b{beam}"
                candidates = output_root / f"candidates/{pool}_b{beam}"
                rerank = output_root / f"scores/{name}"
                if not (rerank / "summary.json").is_file():
                    run([
                        sys.executable, "-m",
                        "vib2mol_harmony.legacy_clean_rerank",
                        "--dataset", "sdbs",
                        "--candidates-dir", candidates,
                        "--harmonet-ckpt", HARMONET,
                        "--harmonic-cache-dir", HARMONIC_CACHE,
                        "--device", args.device,
                        "--output-dir", rerank,
                    ], args.dry_run)
                if not args.dry_run:
                    check_rerank(rerank, candidates)
                matching = output_root / f"matching/{name}"
                if not (matching / "summary.json").is_file():
                    run([
                        legacy_python, "-m",
                        "vib2mol_harmony.legacy_sdbs_rerank",
                        "matching-rerank",
                        "--candidates-dir", candidates,
                        "--matcher-model", "vib2mol_matching_shared",
                        "--matcher", MATCHER,
                        "--device", args.device,
                        "--output-dir", matching,
                    ], args.dry_run)
                if not args.dry_run:
                    native = read_json(matching / "manifest.json")
                    if (native.get("candidate_file_sha256") !=
                            sha256(candidates / "candidates.jsonl") or
                            native.get("matcher_sha256") != sha256(LEGACY / MATCHER)):
                        raise ValueError(f"Incompatible matching result {matching}")

    if args.dry_run:
        return
    rows = []
    for beam in (10, 40):
        for arm, pool in (("single", "mask"), ("dual", "dual")):
            name = f"{arm}_b{beam}"
            rows.append(result_row(
                name,
                output_root / f"candidates/{pool}_b{beam}",
                output_root / f"scores/{name}",
                output_root / f"matching/{name}",
            ))
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    with (output_root / "summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
