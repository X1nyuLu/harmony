#!/usr/bin/env python3
"""Check HARMONY per-record evaluation CSVs using the Python standard library.

Usage: python -m scripts.evaluation.check_harmospec_scores SAVE_DIR [--json [FILE]]
Checks the exported scores and cohort counts. Does not load weights or spectra.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# Record count, reference mean cosine and value printed in the manuscript.
REFERENCE = {
    "exp_ir": (3343, 0.9124811042798843, "0.912"),
    "exp_raman": (252, 0.9095014052523409, "0.910"),
}
TOLERANCE = 1e-5
TOTAL = sum(row[0] for row in REFERENCE.values())
GROUP_FIELDS = ("task", "sample_phase", "preparation", "matrix_high", "matrix_low")
REQUIRED = ("sample_index", "canonical_smiles", "cosine", *GROUP_FIELDS)


def _scores(folder, task):
    pattern = f"*harmonet_{task}_per_sample.csv"
    files = [path for path in folder.rglob(pattern) if path.is_file()]
    if len(files) != 1:
        raise ValueError(f"Expected exactly one {pattern}, found {len(files)}")
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields):
            raise ValueError(f"{task} CSV contains duplicate column names")
        missing = [name for name in REQUIRED if name not in fields]
        if missing:
            raise ValueError(f"{task} CSV lacks required columns: {', '.join(missing)}")
        for row in reader:
            location = f"{task} CSV line {reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{location} has a different field count from its header")
            for name in REQUIRED:
                row[name] = row[name].strip()
                if not row[name]:
                    raise ValueError(f"{location} has an empty {name}")
            if row["task"] != task:
                raise ValueError(f"{location} has the wrong task")
            index = row["sample_index"]
            if not index.isascii() or not index.isdecimal() or int(index) >= TOTAL:
                raise ValueError(f"{location} requires an integer sample_index in 0..{TOTAL - 1}")
            try:
                score = float(row["cosine"])
            except ValueError:
                raise ValueError(f"{location} has a nonnumeric cosine") from None
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"{location} requires a finite cosine in [0, 1]")
            group = tuple(row[name] for name in GROUP_FIELDS)
            yield int(index), row["canonical_smiles"], score, group


def check_scores(folder):
    """Return aggregate metrics, raising ValueError on a failed score or cohort check."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("Supply the directory passed to regression_eval.py --save-dir")
    seen, molecules = set(), set()
    grouped = defaultdict(list)
    tasks = {}
    for task, (count, target, paper) in REFERENCE.items():
        values = []
        for index, smiles, score, group in _scores(folder, task):
            if index in seen:
                raise ValueError("Duplicate sample_index within or across the task CSVs")
            seen.add(index)
            molecules.add(smiles)
            values.append(score)
            grouped[group].append(score)
        if len(values) != count:
            raise ValueError(f"{task}: expected {count} records, found {len(values)}")
        mean = math.fsum(values) / count
        delta = abs(mean - target)
        if delta > TOLERANCE or f"{mean:.3f}" != paper:
            raise ValueError(
                f"{task}: mean cosine {mean:.12f} must be within {TOLERANCE:g} "
                f"of {target:.12f} and round to {paper}"
            )
        tasks[task] = dict(records=count, mean_cosine=mean, reference_mean=target,
                           absolute_error=delta, manuscript=paper)
    if seen != set(range(TOTAL)):
        raise ValueError(f"Expected each sample_index in 0..{TOTAL - 1} exactly once")
    if len(molecules) != 1921:
        raise ValueError(f"Expected 1921 distinct canonical_smiles, found {len(molecules)}")
    if len(grouped) != 18:
        raise ValueError(f"Expected 18 condition groups, found {len(grouped)}")
    groups = [
        dict(zip(GROUP_FIELDS, key), records=len(scores),
             mean_cosine=math.fsum(scores) / len(scores))
        for key, scores in sorted(grouped.items())
    ]
    return dict(status="pass", records=len(seen), molecules=len(molecules),
                condition_groups=len(groups), tolerance=TOLERANCE, tasks=tasks, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="Root of a single regression_eval.py run")
    parser.add_argument("--json", nargs="?", const="-", metavar="FILE",
                        help="Print aggregate JSON instead of text, or save JSON to FILE")
    args = parser.parse_args()
    try:
        summary = check_scores(args.folder)
        if args.json is not None:
            payload = json.dumps(summary, indent=2, allow_nan=False)
            if args.json == "-":
                print(payload)
                return 0
            with Path(args.json).open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
    except (ValueError, OSError, csv.Error) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: {summary['records']} spectra, {summary['molecules']} molecules, "
          f"{summary['condition_groups']} condition groups")
    for task, metrics in summary["tasks"].items():
        print(f"{task}: n={metrics['records']}, mean cosine={metrics['mean_cosine']:.9f}, "
              f"absolute error={metrics['absolute_error']:.3g}, manuscript={metrics['manuscript']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
