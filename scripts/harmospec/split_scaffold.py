#!/usr/bin/env python3
"""Create a scaffold-disjoint HarmoSpec split from one matched LMDB."""

import argparse
import hashlib
import json
import os
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

import lmdb
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm


def molecule_and_scaffold(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=molecule, includeChirality=True)
    return canonical, scaffold or f"ACYCLIC::{canonical}"


def index_records(source):
    env = lmdb.open(str(source), subdir=False, readonly=True, lock=False,
                    readahead=False, max_readers=8)
    groups = defaultdict(list)
    with env.begin() as txn:
        count = pickle.loads(txn.get(b"length"))
        for index in tqdm(range(count), desc="Index scaffolds"):
            key = str(index).encode("ascii")
            record = pickle.loads(txn.get(key))
            molecule, scaffold = molecule_and_scaffold(record["smiles"])
            groups[scaffold].append((key, molecule, scaffold, record["modality"]))
    return env, groups


def assign(groups, seed):
    rng = random.Random(seed)
    grouped = list(groups.values())
    rng.shuffle(grouped)
    grouped.sort(key=len, reverse=True)
    total = sum(map(len, grouped))
    targets = [0.8 * total, 0.1 * total, 0.1 * total]
    outputs, counts = [[], [], []], [0, 0, 0]
    for group in grouped:
        destination = max(range(3), key=lambda i: (targets[i] - counts[i]) / targets[i])
        outputs[destination].extend(group)
        counts[destination] += len(group)
    return outputs


def write_split(references, source_env, destination):
    temporary = Path(str(destination) + ".incomplete")
    output = lmdb.open(str(temporary), subdir=False, map_size=int(1e12),
                       meminit=False, map_async=True)
    try:
        with source_env.begin() as source, output.begin(write=True) as target:
            for index, reference in enumerate(tqdm(references, desc=destination.stem)):
                target.put(str(index).encode("ascii"), source.get(reference[0]))
            target.put(b"length", pickle.dumps(len(references)))
        output.sync()
    finally:
        output.close()
    os.replace(temporary, destination)
    temporary_lock = Path(str(temporary) + "-lock")
    if temporary_lock.exists():
        temporary_lock.unlink()


def summary(name, references):
    molecules = {item[1] for item in references}
    scaffolds = {item[2] for item in references}
    modalities = Counter(item[3] for item in references)
    return {
        "name": name, "records": len(references), "molecules": len(molecules),
        "scaffolds": len(scaffolds), "ir": modalities["ir"],
        "raman": modalities["raman"],
        "scaffold_sha256": hashlib.sha256(
            "\n".join(sorted(scaffolds)).encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=Path("datasets/harmospec-v2/matched.lmdb"))
    parser.add_argument("--output", type=Path,
                        default=Path("datasets/harmospec-v2"))
    parser.add_argument("--seed", type=int, default=624)
    args = parser.parse_args()
    destinations = [args.output / f"{name}.lmdb"
                    for name in ("train", "val", "test")]
    if any(path.exists() or Path(str(path) + ".incomplete").exists()
           for path in destinations):
        raise FileExistsError(f"Refusing to overwrite splits under {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    env, groups = index_records(args.source)
    named = dict(zip(("train", "val", "test"), assign(groups, args.seed)))
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if {x[2] for x in named[left]} & {x[2] for x in named[right]}:
            raise AssertionError(f"Scaffold leakage between {left} and {right}")
        if {x[1] for x in named[left]} & {x[1] for x in named[right]}:
            raise AssertionError(f"Molecule leakage between {left} and {right}")
    try:
        for name, references in named.items():
            write_split(references, env, args.output / f"{name}.lmdb")
    finally:
        env.close()
    manifest = {
        "dataset": "HarmoSpec", "version": "2.0", "source": str(args.source),
        "metadata_schema_version": "harmospec-metadata-v2",
        "seed": args.seed, "fractions": [0.8, 0.1, 0.1],
        "group_key": "Bemis-Murcko scaffold with chirality; canonical-SMILES fallback for acyclic molecules",
        "assignment": "seeded largest-first greedy balancing by record count",
        "total_records": sum(map(len, named.values())),
        "total_scaffolds": len(groups),
        "splits": {name: summary(name, refs) for name, refs in named.items()},
    }
    (args.output / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
