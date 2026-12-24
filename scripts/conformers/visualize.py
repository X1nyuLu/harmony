#!/usr/bin/env python3
"""Create summary and/or difference plots for a conformer-spectrum NPZ."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.conformers import _difference_view, _spectra_view


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument(
        "--view", choices=("summary", "differences", "all"), default="all")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Defaults to the NPZ parent directory.")
    parser.add_argument("--temperature", type=float, default=298.0)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = args.output_dir or args.npz.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.npz.stem
    if args.view in {"summary", "all"}:
        _spectra_view.main([
            str(args.npz), "--output", str(output_dir / f"{stem}_summary.png"),
            "--temperature", str(args.temperature),
        ])
    if args.view in {"differences", "all"}:
        _difference_view.main([
            str(args.npz), "--output",
            str(output_dir / f"{stem}_differences.png"),
        ])


if __name__ == "__main__":
    main()
