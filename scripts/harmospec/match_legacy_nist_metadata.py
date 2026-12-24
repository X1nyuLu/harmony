#!/usr/bin/env python3
"""Infer scientific metadata for old Vib2Mol NIST IR records.

The old LMDB has no spectrum filename. All candidate comparisons therefore
use the *same intersection* of valid wavenumbers. Assignments are explicitly
labelled as inferred, not source-image verified.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.harmospec.build_pseudo_experimental import records


FIELDS = (
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True)


def metadata(record):
    result = {field: record.get(field) for field in FIELDS}
    for field in FIELDS[:-1]:
        result[field] = str(result[field] or "unknown").lower()
    boundary = result["matrix_boundary_cm1"]
    result["matrix_boundary_cm1"] = (
        float(boundary) if boundary is not None and np.isfinite(boundary)
        else None
    )
    return result


def cosine(first, second, mask):
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if first.shape != (1024,) or second.shape != (1024,) or mask.shape != (1024,):
        raise ValueError("Expected three aligned 1024-point arrays")
    if not mask.any() or not np.isfinite(first[mask]).all() or not np.isfinite(second[mask]).all():
        return None
    norm = np.linalg.norm(first[mask]) * np.linalg.norm(second[mask])
    return float(np.dot(first[mask], second[mask]) / norm) if norm > 0 else None


def candidate_ids(refresh):
    if refresh["status"] == "replaced":
        return [refresh["experimental_id"]]
    return refresh.get("candidate_ids", [])


def match_one(old, refresh, lookup, min_unique_cosine, min_cosine,
              min_margin, min_coverage):
    ids = candidate_ids(refresh)
    selected = None
    status = "unmatched" if not ids else "unresolved"
    scored = []
    if ids:
        candidates = [lookup[identifier] for identifier in ids]
        old_smiles = canonical(old.get("norm_smiles") or old["smiles"])
        for identifier, record in zip(ids, candidates):
            if (record.get("source") != "nist"
                    or record.get("modality") != "ir"
                    or canonical(record["canonical_smiles"]) != old_smiles
                    or record.get("experimental_id") != identifier):
                raise ValueError(f"NIST candidate provenance mismatch: {identifier}")
        mask = np.logical_and.reduce([
            np.asarray(record["valid_mask"], dtype=bool)
            for record in candidates
        ])
        coverage = float(mask.mean())
        for identifier, record in zip(ids, candidates):
            scored.append({
                "experimental_id": identifier,
                "cosine_common_mask": cosine(
                    old["ir"], record["experimental_spectrum"], mask,
                ),
                "metadata": metadata(record),
            })
        scored.sort(key=lambda item: (
            item["cosine_common_mask"] if item["cosine_common_mask"] is not None else -1
        ), reverse=True)
        valid_scores = all(item["cosine_common_mask"] is not None for item in scored)
        if len(scored) == 1 and valid_scores and coverage >= min_coverage:
            if scored[0]["cosine_common_mask"] >= min_unique_cosine:
                selected = scored[0]
                status = "unique_spectrum_supported"
        elif len(scored) > 1 and valid_scores:
            best, runner_up = scored[:2]
            margin = best["cosine_common_mask"] - runner_up["cosine_common_mask"]
            if (coverage >= min_coverage
                    and best["cosine_common_mask"] >= min_cosine
                    and margin >= min_margin):
                selected = best
                status = "spectrum_inferred"
            elif len({json.dumps(item["metadata"], sort_keys=True) for item in scored}) == 1:
                selected = best
                status = "candidate_metadata_agree"
    else:
        coverage = None
    margin = (
        scored[0]["cosine_common_mask"] - scored[1]["cosine_common_mask"]
        if len(scored) > 1 and all(item["cosine_common_mask"] is not None
                                   for item in scored[:2]) else None
    )
    return {
        "match_status": status,
        "selected_experimental_id": (
            selected["experimental_id"] if selected and status != "candidate_metadata_agree"
            else None
        ),
        "selected_metadata": selected["metadata"] if selected else None,
        "common_coverage": coverage,
        "best_minus_second_cosine": margin,
        "candidates": scored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path,
                        default=ROOT / "../vib2mol-v1/datasets/vibench/nist")
    parser.add_argument("--refresh-root", type=Path,
                        default=ROOT / "datasets/vib2mol_legacy_refresh/nist_harmospec_refresh")
    parser.add_argument("--harmospec-dir", type=Path,
                        default=ROOT / "datasets/harmospec-v3")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "datasets/legacy-nist-vib2mol-v1/metadata")
    parser.add_argument("--min-unique-cosine", type=float, default=0.90)
    parser.add_argument("--min-cosine", type=float, default=0.95)
    parser.add_argument("--min-margin", type=float, default=0.05)
    parser.add_argument("--min-coverage", type=float, default=0.90)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    refresh = {}
    needed = set()
    for split in ("train", "eval", "test"):
        path = args.refresh_root / f"nist_harmospec_refresh_{split}.lmdb"
        refresh[split] = [record for _, record in records(path)]
        for row in refresh[split]:
            needed.update(candidate_ids(row["harmospec_refresh"]["ir"]))
    lookup = {}
    for split in ("train", "val", "test"):
        for _, record in records(args.harmospec_dir / f"{split}.lmdb"):
            identifier = record.get("experimental_id")
            if identifier in needed:
                if identifier in lookup:
                    raise ValueError(f"Duplicate candidate {identifier}")
                lookup[identifier] = record
    if needed != lookup.keys():
        raise ValueError(f"Missing {len(needed - lookup.keys())} NIST candidates")
    args.output.mkdir(parents=True)
    summary = {"thresholds": {
        "min_unique_cosine": args.min_unique_cosine,
        "min_cosine": args.min_cosine,
        "min_margin": args.min_margin,
        "min_coverage": args.min_coverage,
    }, "splits": {}, "source_sha256": {}}
    for split in ("train", "eval", "test"):
        legacy_path = args.legacy_root / f"nist_{split}.lmdb"
        legacy = [record for _, record in records(legacy_path)]
        if len(legacy) != len(refresh[split]):
            raise ValueError(f"Legacy/refresh length differs in {split}")
        counts = Counter()
        output_path = args.output / f"{split}.jsonl"
        with output_path.open("w") as destination:
            for index, (old, row) in enumerate(zip(legacy, refresh[split])):
                if row["legacy_record_index"] != index or row["legacy_split"] != split:
                    raise ValueError(f"Refresh order changed at {split}:{index}")
                result = match_one(
                    old, row["harmospec_refresh"]["ir"], lookup,
                    args.min_unique_cosine, args.min_cosine,
                    args.min_margin, args.min_coverage,
                )
                result.update(legacy_split=split, legacy_index=index,
                              canonical_smiles=canonical(old.get("norm_smiles") or old["smiles"]))
                destination.write(json.dumps(result, sort_keys=True) + "\n")
                counts[result["match_status"]] += 1
        summary["splits"][split] = dict(counts, records=len(legacy))
        summary["source_sha256"][split] = sha256(legacy_path)
    summary["status"] = "complete"
    summary["identity_claim"] = (
        "Metadata is inferred from molecule and spectral similarity; "
        "old NIST records lack an image identifier."
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
