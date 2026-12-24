#!/usr/bin/env python3
"""Clone HarmoNet/VB-Mols sources while excluding legacy SDBS held-out identities.

The original SDBS test is immutable. Its connectivity InChIKey first blocks
are excluded from every training/validation source, including HarmoSpec
pretraining and VB-Mols pseudo pretraining. SDBS validation identities are
also withheld from training. No source LMDB is modified.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile

import lmdb
from rdkit import Chem, rdBase
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SOURCES = {
    "base": "harmospec-v3-eqv3-fullml-direct-force",
    "legacy": "harmospec-legacy-sdbs-fullml-v1",
    "vbmols": "vbmols_g16_harmonic_v2",
}
DEFAULT_OUTPUTS = {
    "base": "harmospec-v3-fullml-sdbs-clean-v1",
    "legacy": "harmospec-legacy-sdbs-fullml-clean-v1",
    "vbmols": "vbmols-g16-sdbs-clean-v1",
}
METADATA_FILES = ("metadata_schema.json", "metadata_vocab.json")


def sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def records(path):
    environment = lmdb.open(
        str(path), readonly=True, lock=False, subdir=False, readahead=False,
    )
    try:
        with environment.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            for index in range(length):
                blob = transaction.get(str(index).encode())
                if blob is None:
                    raise ValueError(f"Missing LMDB record {path}:{index}")
                yield index, pickle.loads(blob)
    finally:
        environment.close()


def smiles_of(record):
    for field in ("canonical_smiles", "norm_smiles", "smiles", "kekule_smiles"):
        if record.get(field):
            return record[field]
    raise ValueError("Record has no SMILES")


def connectivity(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError(f"Invalid or multicomponent SMILES: {smiles!r}")
    with rdBase.BlockLogs():
        key = Chem.MolToInchiKey(molecule)
    if not key or "-" not in key:
        raise ValueError(f"Could not derive InChIKey: {smiles!r}")
    return key.split("-", 1)[0]


def record_identity(record):
    stored = record.get("molecule_id")
    if isinstance(stored, str) and "-" in stored:
        return stored.split("-", 1)[0]
    return connectivity(smiles_of(record))


def heldout_sets(legacy_root):
    result = {}
    for name in ("eval", "test"):
        path = legacy_root / f"sdbs_{name}.lmdb"
        result[name] = {connectivity(smiles_of(row)) for _, row in records(path)}
    return result


def scan_source(source, kind, protected):
    report = {}
    for split in ("train", "val", "test"):
        path = source / f"{split}.lmdb"
        counts = Counter()
        identities = set()
        for _, record in tqdm(
            records(path), desc=f"Audit {kind}/{split}",
            disable=not sys.stderr.isatty(), mininterval=5,
        ):
            identity = record_identity(record)
            identities.add(identity)
            counts["records"] += 1
            counts["test_identity_records"] += identity in protected["test"]
            counts["eval_identity_records"] += identity in protected["eval"]
        report[split] = {
            **counts,
            "molecules": len(identities),
            "test_identity_molecules": len(identities & protected["test"]),
            "eval_identity_molecules": len(identities & protected["eval"]),
            "sha256": sha256(path),
        }
    return report


def write_split(source, target, excluded, stats=None):
    source_size = source.stat().st_size
    environment = lmdb.open(
        str(target), subdir=False, map_size=max(1 << 30, source_size * 2),
        meminit=False,
    )
    counts = Counter()
    buffer = []
    try:
        for _, record in tqdm(
            records(source), desc=f"Filter {target.stem}",
            disable=not sys.stderr.isatty(), mininterval=5,
        ):
            identity = record_identity(record)
            counts["source_records"] += 1
            if identity in excluded:
                counts["excluded_records"] += 1
                continue
            if stats is not None:
                for field in stats:
                    value = record.get(field)
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        stats[field].append(value)
            buffer.append((
                str(counts["kept_records"]).encode(),
                pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL),
            ))
            counts["kept_records"] += 1
            if len(buffer) >= 256:
                with environment.begin(write=True) as transaction:
                    for key, blob in buffer:
                        transaction.put(key, blob)
                buffer.clear()
        with environment.begin(write=True) as transaction:
            for key, blob in buffer:
                transaction.put(key, blob)
            transaction.put(b"length", pickle.dumps(counts["kept_records"]))
        environment.sync()
    finally:
        environment.close()
    return dict(counts)


def make_stats(source_stats, values):
    import numpy as np

    result = json.loads(source_stats.read_text())
    for field, observations in values.items():
        if observations:
            numbers = np.asarray(observations, dtype=np.float64)
            result[field] = {
                "count": len(observations),
                "mean": float(numbers.mean()),
                "std": float(numbers.std()) or 1.0,
                "min": float(numbers.min()),
                "max": float(numbers.max()),
            }
        else:
            result[field] = {
                "count": 0, "mean": 0.0, "std": 1.0,
                "min": None, "max": None,
            }
    return result


def build_one(source, output, kind, protected, base_stats=None):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.incomplete.", dir=output.parent))
    try:
        stats_values = None
        if kind == "base":
            previous = json.loads((source / "metadata_train_stats.json").read_text())
            stats_values = {field: [] for field in previous}
        counts = {}
        for split in ("train", "val", "test"):
            excluded = protected["test"] | protected["eval"]
            if kind == "legacy":
                excluded = (
                    protected["test"] | protected["eval"]
                    if split == "train" else
                    protected["test"] if split == "val" else set()
                )
            counts[split] = write_split(
                source / f"{split}.lmdb", stage / f"{split}.lmdb",
                excluded, stats_values if split == "train" else None,
            )
            if counts[split]["kept_records"] == 0:
                raise ValueError(f"Clean {kind}/{split} would be empty")
        if kind in ("base", "legacy"):
            for name in METADATA_FILES:
                shutil.copy2(source / name, stage / name)
            stats = (
                make_stats(source / "metadata_train_stats.json", stats_values)
                if kind == "base" else base_stats
            )
            if stats is None:
                raise ValueError("Clean legacy data needs clean base metadata stats")
            (stage / "metadata_train_stats.json").write_text(
                json.dumps(stats, indent=2) + "\n"
            )
        manifest = {
            "schema": "sdbs-connectivity-clean-v1",
            "status": "complete",
            "source": str(source.resolve()),
            "kind": kind,
            "identity_policy": "InChIKey first block (connectivity)",
            "protected_eval_molecules": len(protected["eval"]),
            "protected_test_molecules": len(protected["test"]),
            "protected_overlap_molecules": len(
                protected["eval"] & protected["test"]
            ),
            "splits": counts,
            "source_lmdb_sha256": {
                split: sha256(source / f"{split}.lmdb")
                for split in ("train", "val", "test")
            },
            "policy": (
                "Exclude old SDBS eval/test from all pretraining and pseudo "
                "sources. Clean legacy train excludes eval/test, legacy val "
                "excludes test, and legacy test retains original membership."
            ),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_outputs(args, kinds, protected):
    report = {"identity_policy": "InChIKey first block (connectivity)",
              "datasets": {}}
    for kind in kinds:
        output = args.data_root / DEFAULT_OUTPUTS[kind]
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("status") != "complete" or manifest.get("kind") != kind:
            raise ValueError(f"Invalid clean-source manifest: {output}")
        scan = scan_source(output, kind, protected)
        for split, data in scan.items():
            expected = manifest["splits"][split]["kept_records"]
            if data["records"] != expected:
                raise ValueError(f"Count mismatch in {kind}/{split}")
            if kind != "legacy" or split == "train":
                if data["eval_identity_records"]:
                    raise ValueError(f"SDBS eval molecules remain in {kind}/{split}")
            if kind != "legacy" or split != "test":
                if data["test_identity_records"]:
                    raise ValueError(f"SDBS test molecules remain in {kind}/{split}")
        report["datasets"][kind] = scan
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("audit", "build", "verify"), required=True)
    parser.add_argument("--kind", choices=("base", "legacy", "vbmols", "all"),
                        default="all")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--legacy-root", type=Path,
                        default=ROOT / "datasets/legacy-sdbs-vib2mol-v1")
    parser.add_argument("--output-audit", type=Path,
                        default=ROOT / "results/sdbs_clean_sources/audit.json")
    args = parser.parse_args()
    kinds = ("base", "legacy", "vbmols") if args.kind == "all" else (args.kind,)
    protected = heldout_sets(args.legacy_root)
    if args.stage == "verify":
        verification = verify_outputs(args, kinds, protected)
        destination = args.output_audit.parent / "verification.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(verification, indent=2) + "\n")
        print(json.dumps(verification, indent=2))
        return
    audit = {
        "identity_policy": "InChIKey first block (connectivity)",
        "legacy_eval_sha256": sha256(args.legacy_root / "sdbs_eval.lmdb"),
        "legacy_test_sha256": sha256(args.legacy_root / "sdbs_test.lmdb"),
        "protected_eval_molecules": len(protected["eval"]),
        "protected_test_molecules": len(protected["test"]),
        "protected_eval_test_overlap": len(protected["eval"] & protected["test"]),
        "datasets": {},
    }
    for kind in kinds:
        source = args.data_root / DEFAULT_SOURCES[kind]
        audit["datasets"][kind] = scan_source(source, kind, protected)
    args.output_audit.parent.mkdir(parents=True, exist_ok=True)
    args.output_audit.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    if args.stage == "audit":
        return
    base_output = args.data_root / DEFAULT_OUTPUTS["base"]
    base_stats = None
    if "base" in kinds:
        base_stats = build_one(
            args.data_root / DEFAULT_SOURCES["base"], base_output,
            "base", protected,
        )
        base_stats = json.loads(
            (base_output / "metadata_train_stats.json").read_text()
        )
    if "legacy" in kinds and base_stats is None:
        base_stats = json.loads(
            (base_output / "metadata_train_stats.json").read_text()
        )
    for kind in kinds:
        if kind == "base":
            continue
        build_one(
            args.data_root / DEFAULT_SOURCES[kind],
            args.data_root / DEFAULT_OUTPUTS[kind],
            kind, protected, base_stats,
        )
    print(json.dumps({
        "built": [DEFAULT_OUTPUTS[kind] for kind in kinds],
        "audit": str(args.output_audit),
    }, indent=2))


if __name__ == "__main__":
    main()
