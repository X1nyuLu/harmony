#!/usr/bin/env python3
"""Run the reproducible HarmoSpec build stages through one public CLI."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path,
                        default=Path("datasets/expspec/raw_sources"))
    parser.add_argument("--raw-dir", type=Path,
                        default=Path("datasets/harmospec-raw-v3"))
    parser.add_argument("--theory-lmdb", type=Path,
                        default=Path("datasets/expspec/staging/records.lmdb"))
    parser.add_argument("--dataset", type=Path,
                        default=Path("datasets/harmospec-v3"))
    parser.add_argument("--source", choices=("nist", "sdbs", "all"),
                        default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument(
        "--stages", nargs="+",
        choices=("preprocess", "build", "validate"),
        default=("preprocess", "build", "validate"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run(command, dry_run):
    print("+", " ".join(map(str, command)), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main():
    args = parse_args()
    python = sys.executable
    commands = {
        "preprocess": [
            python, "scripts/harmospec/preprocess_raw.py",
            "--source", args.source, "--raw-root", args.raw_root,
            "--output-dir", args.raw_dir, "--workers", args.workers,
        ],
        "build": [
            python, "scripts/harmospec/build_v3.py",
            "--raw-dir", args.raw_dir, "--theory-lmdb", args.theory_lmdb,
            "--output", args.dataset, "--seed", args.seed,
        ],
        "validate": [
            python, "scripts/harmospec/validate_dataset.py",
            "--dataset", args.dataset,
        ],
    }
    for stage in args.stages:
        run([str(value) for value in commands[stage]], args.dry_run)


if __name__ == "__main__":
    main()
