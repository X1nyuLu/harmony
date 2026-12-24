#!/usr/bin/env python3
"""Audit SDBS metadata matching without changing legacy spectra or splits.

The legacy ``filename`` identifies an SDBS compound, not an individual image.
For multiple HarmoSpec images of the same compound and modality, this script
reports spectral-cosine evidence and only marks a match as *inferred* when both
an absolute-similarity and a runner-up-margin threshold are met. Such matches
are not source-verified metadata and must be evaluated separately.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import lmdb
import numpy as np
from rdkit import Chem


FIELDS = (
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1", "metadata_available", "metadata_inferred",
)


def read_lmdb(path):
    environment = lmdb.open(
        str(path), readonly=True, lock=False, subdir=False, readahead=False,
    )
    try:
        with environment.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            for index in range(length):
                yield pickle.loads(transaction.get(str(index).encode()))
    finally:
        environment.close()


def canonical(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid legacy SMILES: {smiles!r}")
    return Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True)


def candidate_ids(refresh):
    if refresh["status"] == "replaced":
        return [refresh["experimental_id"]]
    return refresh.get("candidate_ids", [])


def required_records(refresh_by_split, harmospec_dir):
    required = {
        identifier
        for rows in refresh_by_split.values()
        for row in rows
        for modality in ("ir", "raman")
        for identifier in candidate_ids(row["harmospec_refresh"][modality])
    }
    found = {}
    for split in ("train", "val", "test"):
        for record in read_lmdb(harmospec_dir / f"{split}.lmdb"):
            identifier = record.get("experimental_id")
            if identifier in required:
                if identifier in found:
                    raise ValueError(f"Duplicate HarmoSpec experimental ID: {identifier}")
                found[identifier] = record
    missing = required - found.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} HarmoSpec source records")
    return found


def spectral_cosine(legacy, candidate):
    first = np.asarray(legacy, dtype=np.float64).reshape(-1)
    second = np.asarray(candidate["experimental_spectrum"], dtype=np.float64)
    mask = np.asarray(candidate["valid_mask"], dtype=bool)
    if first.shape != (1024,) or second.shape != first.shape or mask.shape != first.shape:
        raise ValueError("Spectral grids or valid masks differ from 1024 points")
    if not mask.any():
        raise ValueError("Empty valid mask")
    denominator = np.linalg.norm(first[mask]) * np.linalg.norm(second[mask])
    return float(np.dot(first[mask], second[mask]) / denominator) if denominator else None


def metadata_of(record):
    values = {}
    for field in FIELDS:
        value = record.get(field)
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            value = None
        values[field] = value
    return values


def match_one(old, refresh_row, modality, lookup, min_cosine, min_margin):
    source = refresh_row["harmospec_refresh"][modality]
    entries = []
    for identifier in candidate_ids(source):
        record = lookup[identifier]
        if (
            record.get("source") != "sdbs"
            or record.get("modality") != modality
            or str(record.get("source_record_id")) != str(old["filename"])
            or canonical(record["canonical_smiles"])
            != canonical(old.get("norm_smiles") or old["smiles"])
        ):
            raise ValueError(f"SDBS provenance mismatch: {identifier}")
        entries.append({
            "experimental_id": identifier,
            "cosine": spectral_cosine(old[modality], record),
            "coverage": float(np.asarray(record["valid_mask"], dtype=bool).mean()),
            "metadata": metadata_of(record),
        })
    entries.sort(
        key=lambda item: item["cosine"] if item["cosine"] is not None else -1,
        reverse=True,
    )
    selected = None
    status = "unmatched"
    margin = None
    if len(entries) == 1:
        selected = entries[0]
        status = "source_unique"
    elif len(entries) > 1:
        first, second = entries[:2]
        if first["cosine"] is not None and second["cosine"] is not None:
            margin = first["cosine"] - second["cosine"]
            if (
                first["cosine"] >= min_cosine
                and margin >= min_margin
                and all(item["coverage"] == 1.0 for item in entries)
            ):
                selected = first
                status = "spectrum_inferred"
            else:
                status = "ambiguous"
    return {
        "source_status": source["status"],
        "match_status": status,
        "selected_experimental_id": (
            selected["experimental_id"] if selected else None
        ),
        "selected_metadata": selected["metadata"] if selected else None,
        "best_minus_second_cosine": margin,
        "candidates": entries,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-root", type=Path,
        default=Path("../vib2mol-v1/datasets/vibench"),
    )
    parser.add_argument(
        "--harmospec-dir", type=Path, default=Path("datasets/harmospec-v3"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/vib2mol_legacy_sdbs/metadata_match"),
    )
    parser.add_argument("--min-cosine", type=float, default=0.95)
    parser.add_argument("--min-margin", type=float, default=0.05)
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.min_cosine <= 1 or not 0 <= args.min_margin <= 1:
        raise ValueError("Cosine and margin thresholds must lie in [0, 1]")
    if args.output_dir.exists():
        raise FileExistsError(
            f"Output exists; choose a new --output-dir: {args.output_dir}"
        )
    refresh_by_split = {
        split: list(read_lmdb(
            args.legacy_root / "sdbs_harmospec_refresh"
            / f"sdbs_harmospec_refresh_{split}.lmdb"
        ))
        for split in ("train", "eval", "test")
    }
    lookup = required_records(refresh_by_split, args.harmospec_dir)
    output = {}
    summary = {
        "policy": (
            "Unique source-ID/molecule/modality matches are source_unique; "
            "multi-image matches are spectrum_inferred only if the best "
            "cosine and margin pass the fixed thresholds and all candidate "
            "spectra have full grid coverage. Original spectra are unchanged."
        ),
        "min_cosine": args.min_cosine,
        "min_margin": args.min_margin,
        "warning": (
            "Spectrum-inferred metadata is not image-ID verified. Do not pool "
            "it with source-unique matches or use it as independent test "
            "metadata without a separate audit."
        ),
        "splits": {},
    }
    for split, refreshed in refresh_by_split.items():
        legacy = list(read_lmdb(
            args.legacy_root / "sdbs" / f"sdbs_{split}.lmdb"
        ))
        if len(legacy) != len(refreshed):
            raise ValueError(f"Legacy/refresh counts differ in {split}")
        counts = Counter()
        lines = []
        for index, (old, refresh_row) in enumerate(zip(legacy, refreshed)):
            if (
                index != refresh_row["legacy_record_index"]
                or split != refresh_row["legacy_split"]
                or str(old["filename"]) != str(refresh_row["filename"])
            ):
                raise ValueError(f"Legacy/refresh alignment differs at {split}:{index}")
            row = {
                "split": split,
                "index": index,
                "filename": str(old["filename"]),
                "smiles": old.get("norm_smiles") or old["smiles"],
            }
            for modality in ("ir", "raman"):
                row[modality] = match_one(
                    old, refresh_row, modality, lookup,
                    args.min_cosine, args.min_margin,
                )
                counts[f"{modality}/{row[modality]['match_status']}"] += 1
            if all(row[name]["selected_metadata"] is not None for name in ("ir", "raman")):
                counts["both_metadata_mapped"] += 1
            lines.append(json.dumps(row, allow_nan=False))
        output[split] = "\n".join(lines) + "\n"
        summary["splits"][split] = {"records": len(lines), **counts}
    args.output_dir.mkdir(parents=True)
    for split, contents in output.items():
        (args.output_dir / f"{split}.jsonl").write_text(contents)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
