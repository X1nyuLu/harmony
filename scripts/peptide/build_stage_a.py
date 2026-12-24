#!/usr/bin/env python3
"""Build disjoint peptide Stage-A tensors, optimization traces and downstream splits.

Run --stage extract on CPU (resumable), then --stage assemble. Successful
per-log caches are reused only when source stat and parser settings match.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import lmdb
import numpy as np
from rdkit import Chem
from tqdm import tqdm

from utils.g16_stage_a import PARSER_VERSION, parse_stage_a_log

DEFAULT_LOG_ROOT = ROOT / "datasets/gaussian/peptide/peptide_log"
RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def atomic_pickle(path, value):
    tmp = path.with_suffix(path.suffix + ".incomplete")
    with tmp.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".incomplete")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def sequence_identity(sequence):
    molecule = Chem.MolFromSequence(sequence)
    if molecule is None:
        raise ValueError(f"Invalid peptide sequence: {sequence}")
    return Chem.MolToSmiles(molecule, isomericSmiles=True), Chem.MolToInchiKey(molecule).split("-")[0]


def make_plan(source, val_peptides, seed):
    with (source / "split.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len({row["sequence"] for row in rows}) != len(rows):
        raise ValueError("Experimental split has duplicate sequences")
    support = sorted(row["sequence"] for row in rows
                     if row["split"] == "train" and row["sample_class"] == "peptide")
    if not 0 < val_peptides < len(support):
        raise ValueError("Validation peptide count must be between 1 and support count - 1")
    validation = set(np.random.default_rng(seed).choice(support, val_peptides, replace=False))
    for row in rows:
        original = row["split"]
        if original not in {"train", "test", "heldout"}:
            raise ValueError(f"Unexpected original split: {original}")
        row["split"] = "test" if original in {"test", "heldout"} else (
            "val" if row["sequence"] in validation else "train")
        row["smiles"], row["identity"] = sequence_identity(row["sequence"])
    identity_splits = {}
    for row in rows:
        previous = identity_splits.setdefault(row["identity"], row["split"])
        if previous != row["split"]:
            raise ValueError("Experimental connectivity occurs in multiple splits")
    return rows


def index_logs(args, rows):
    assignments = {row["identity"]: row["split"] for row in rows}
    indexed, rejected = {}, []
    for path in sorted(args.log_root.glob("*.log")):
        tokens = path.stem.split("-")
        if any(len(token) != 1 or token not in RESIDUES for token in tokens):
            rejected.append(dict(path=str(path), reason="modified/protonated/unknown filename; no neutral sequence label"))
            continue
        indexed[str(path.resolve())] = "".join(tokens)
    # Include curated amino-acid and experimental peptide calculations too.
    for row in rows:
        path = Path(row["g16_log"])
        if not path.is_file():
            raise FileNotFoundError(path)
        indexed[str(path.resolve())] = row["sequence"]
    # Apply smoke limits before expensive RDKit/InChI work on the full corpus.
    real_sequences = {row["sequence"] for row in rows}
    candidates = sorted(indexed.items(), key=lambda pair: (pair[1] not in real_sequences, pair[0]))
    if args.limit is not None:
        candidates = candidates[:args.limit]
    items = []
    identities = {}
    for path, sequence in tqdm(candidates, desc="Index peptide identities", unit="log"):
        if sequence not in identities:
            identities[sequence] = sequence_identity(sequence)
        smiles, identity = identities[sequence]
        fraction = int(digest(f"{args.seed}:{identity}")[:16], 16) / 2**64
        split = assignments.get(identity, "train" if fraction < .9 else "val")
        items.append(dict(path=path, sequence=sequence, smiles=smiles, identity=identity, split=split))
    return items, rejected


def cached_extract(item, cache, max_frames):
    path = Path(item["path"])
    stat = path.stat()
    signature = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                     parser=PARSER_VERSION, max_frames=max_frames)
    key = digest(json.dumps(signature, sort_keys=True))
    target = cache / f"{key}.pkl"
    try:
        if target.is_file():
            with target.open("rb") as stream:
                payload = pickle.load(stream)
            if payload["signature"] != signature:
                raise ValueError("Cache signature differs")
        else:
            payload = parse_stage_a_log(path, max_frames=max_frames)
            # Filename labels must agree at least in elemental composition.
            expected = Counter(atom.GetAtomicNum() for atom in Chem.AddHs(Chem.MolFromSmiles(item["smiles"])).GetAtoms())
            if Counter(payload["final"]["z"].tolist()) != expected:
                raise ValueError("Archive atom composition differs from neutral filename sequence")
            payload["signature"] = signature
            payload["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            atomic_pickle(target, payload)
        return dict(item, status="success", cache=str(target),
                    frames=payload["trajectory_frames"], theory=payload["theory"],
                    trajectory_note=payload["trajectory_note"])
    except Exception as error:
        return dict(item, status="failed", error=f"{type(error).__name__}: {error}")


def extract(args, plan):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.output_dir / "cache"
    cache.mkdir(exist_ok=True)
    items, rejected = index_logs(args, plan)
    atomic_json(args.output_dir / "index.json", dict(items=items, rejected=rejected))
    signature = dict(parser=PARSER_VERSION, seed=args.seed, max_frames=args.max_frames,
                     limit=args.limit, source=str(args.source_dir.resolve()), plan=plan)
    signature_path = args.output_dir / "build_signature.json"
    if signature_path.is_file() and json.loads(signature_path.read_text()) != signature:
        raise ValueError("Build settings changed; use a different output directory")
    atomic_json(signature_path, signature)
    results = []
    progress = tqdm(total=len(items), desc="Peptide Gaussian archives", unit="log")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Bound in-flight arrays; never queue 40k loaded tensor payloads.
        for start in range(0, len(items), args.workers * 4):
            chunk = items[start:start + args.workers * 4]
            for result in pool.map(lambda item: cached_extract(item, cache, args.max_frames), chunk):
                results.append(result)
                progress.update(1)
            if start == 0 or (start // (args.workers * 4)) % 64 == 0:
                atomic_json(args.output_dir / "extraction.json", dict(
                    status="running", completed=len(results), requested=len(items), results=results,
                    filename_rejected=len(rejected)))
    progress.close()
    report = dict(status="complete", completed=len(results), requested=len(items), results=results,
                  filename_rejected=len(rejected), counts=dict(Counter(row["status"] for row in results)))
    atomic_json(args.output_dir / "extraction.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "results"}))


def read_cache(row):
    with Path(row["cache"]).open("rb") as stream:
        return pickle.load(stream)


def write_lmdb(path, records, build_signature):
    if path.exists():
        env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
        try:
            with env.begin() as transaction:
                raw = transaction.get(b"build_signature")
                if raw is None or raw.decode() != build_signature:
                    raise FileExistsError(f"Unrelated/changed dataset already exists: {path}")
                return pickle.loads(transaction.get(b"length"))
        finally:
            env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".lmdb.incomplete")
    if tmp.exists():
        archived = tmp.with_name(tmp.name + ".interrupted-" + uuid.uuid4().hex[:8])
        os.replace(tmp, archived)
        print(json.dumps(dict(interrupted_lmdb_preserved=str(archived))))
    env = lmdb.open(str(tmp), subdir=False, map_size=2**39, meminit=False, lock=False)
    count = 0
    try:
        transaction = env.begin(write=True)
        for record in records:
            transaction.put(str(count).encode(), pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
            count += 1
            if count % 256 == 0:
                transaction.commit()
                transaction = env.begin(write=True)
        transaction.put(b"length", pickle.dumps(count))
        transaction.put(b"build_signature", build_signature.encode())
        transaction.commit()
        env.sync()
    finally:
        env.close()
    os.replace(tmp, path)
    return count


def stage_a_records(rows, energy_offsets, tensor):
    for row in tqdm(rows, desc="Write tensors" if tensor else "Write E/F", unit="molecule"):
        payload = read_cache(row)
        values = [payload["final"]] if tensor else payload["frames"]
        for frame_index, frame in enumerate(values):
            record = dict(frame, sequence=row["sequence"], smiles=row["smiles"],
                          identity=row["identity"], source=row["path"],
                          source_sha256=payload["source_sha256"], frame_index=frame_index)
            record["energy"] = frame["energy_total_eV"] - sum(energy_offsets[str(int(z))] for z in frame["z"])
            for key, value in list(record.items()):
                if isinstance(value, np.ndarray):
                    record[key] = value.astype(np.int64 if key == "z" else np.float32)
            yield record


def experimental_records(source, plan, split):
    mapping = {row["sequence"]: row["split"] for row in plan}
    env = lmdb.open(str(source / "all.lmdb"), subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            for i in range(length):
                record = pickle.loads(transaction.get(str(i).encode()))
                if mapping[record["sequence"]] == split:
                    record["peptide_stage_a_split"] = split
                    yield record
    finally:
        env.close()


def assemble(args, plan):
    report = json.loads((args.output_dir / "extraction.json").read_text())
    if report["status"] != "complete":
        raise ValueError("Extraction is incomplete")
    signature = json.loads((args.output_dir / "build_signature.json").read_text())
    if signature["plan"] != plan or signature["max_frames"] != args.max_frames:
        raise ValueError("Assembly plan differs from extraction")
    rows = [row for row in report["results"] if row["status"] == "success"]
    assembly_signature = digest(json.dumps(dict(build=signature, results=report["results"]), sort_keys=True))
    if not rows:
        raise ValueError("No usable Gaussian archives")
    expected_test = {row["identity"] for row in plan if row["split"] == "test"}
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "val"]
    if not training or not validation:
        raise ValueError("Both training and validation archives are required; increase smoke limit")
    ids = {split: {row["identity"] for row in rows if row["split"] == split} for split in ("train", "val", "test")}
    if any(ids[a] & ids[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Stage-A identity leakage")
    if (ids["train"] | ids["val"]) & expected_test:
        raise ValueError("Experimental test identity leaked")
    elements = sorted({int(z) for row in training for z in read_cache(row)["final"]["z"]})
    composition, energies = [], []
    for row in tqdm(training, desc="Train-only energy reference"):
        final = read_cache(row)["final"]
        counts = Counter(final["z"].tolist())
        composition.append([counts[z] for z in elements])
        energies.append(final["energy_total_eV"])
    coefficients, _, rank, _ = np.linalg.lstsq(np.asarray(composition), np.asarray(energies), rcond=None)
    if rank != len(elements):
        raise ValueError("Element reference fit is rank-deficient; increase molecule coverage")
    offsets = {str(z): float(value) for z, value in zip(elements, coefficients)}
    if any(str(int(z)) not in offsets for row in rows for z in read_cache(row)["final"]["z"]):
        raise ValueError("An evaluation element is absent from training")
    atomic_json(args.output_dir / "energy_reference.json", dict(
        element_offsets_eV=offsets, fit="train-only terminal total energy least squares",
        targets="total energy minus fitted element baseline; not physical atomization energy",
        geometry_derivatives="unchanged by element baseline", rank=int(rank)))
    exports = {}
    for tensor, name in ((False, "peptide-stage-a-ef-v1"), (True, "peptide-stage-a-tensors-v1")):
        directory = args.output_dir / name
        for split in ("train", "val", "test"):
            selected = [row for row in rows if row["split"] == split]
            exports[f"{name}/{split}"] = write_lmdb(
                directory / f"{split}.lmdb", stage_a_records(selected, offsets, tensor), assembly_signature)
        shutil.copy2(args.output_dir / "energy_reference.json", directory / "energy_reference.json")
    experimental = args.output_dir / "peptide-raman-stage-a-v1"
    for split in ("train", "val", "test"):
        exports[f"{experimental.name}/{split}"] = write_lmdb(
            experimental / f"{split}.lmdb", experimental_records(args.source_dir, plan, split), assembly_signature)
    for path in args.source_dir.glob("metadata*.json"):
        shutil.copy2(path, experimental / path.name)
    shutil.copy2(args.source_dir / "grid.npy", experimental / "grid.npy")
    atomic_json(args.output_dir / "split_plan.json", plan)
    atomic_json(experimental / "split_plan.json", plan)
    summary = dict(status="complete", smoke_only=args.limit is not None,
                   exports=exports, extraction_counts=report["counts"], filename_rejected=report["filename_rejected"],
                   identity_counts={split: len(values) for split, values in ids.items()},
                   experimental_counts=dict(Counter(row["split"] for row in plan)),
                   missing_experimental_test_calculations=sorted(expected_test - ids["test"]),
                   theory_counts=dict(Counter("/".join(row["theory"]) for row in rows)),
                   units=dict(pos="Angstrom", energy="eV residual", force="eV/Angstrom",
                              hessian="eV/Angstrom^2", dedipole="Debye/Angstrom", depolar="a.u./Angstrom"),
                   caveats=["Equilibrium archives alone do not train nonzero forces; optimization frames are stored separately.",
                            "Modified/protonated filenames excluded explicitly; atom composition checked against neutral sequence.",
                            "Hessian retained complete in LMDB; model uses the QMe14S 5-A radius edges.",
                            "This is a new split: two original support peptides reserved for validation."])
    atomic_json(args.output_dir / "dataset_summary.json", summary)
    print(json.dumps(summary, indent=2))


def publish_aliases(args):
    if args.limit is not None:
        raise ValueError("Smoke datasets cannot be published as production training inputs")
    summary = json.loads((args.output_dir / "dataset_summary.json").read_text())
    if summary["status"] != "complete" or summary["smoke_only"]:
        raise ValueError("Production assembly must complete before publishing")
    for name in ("peptide-stage-a-ef-v1", "peptide-stage-a-tensors-v1", "peptide-raman-stage-a-v1"):
        target = (args.output_dir / name).resolve()
        link = ROOT / "datasets" / name
        if link.exists() or link.is_symlink():
            if link.resolve() != target:
                raise FileExistsError(f"Will not replace existing dataset: {link}")
        else:
            link.symlink_to(target, target_is_directory=True)
        print(json.dumps(dict(training_dataset=str(link), target=str(target))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("extract", "assemble", "all"), default="all")
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "datasets/peptide-raman-finetune-v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets/peptide-stage-a-v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--val-peptides", type=int, default=2)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--publish", action="store_true", help="Register non-destructive datasets/ aliases after full assembly")
    args = parser.parse_args()
    if args.workers < 1 or args.max_frames < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers, max-frames and limit must be positive")
    plan = make_plan(args.source_dir, args.val_peptides, args.seed)
    if args.stage in {"extract", "all"}:
        extract(args, plan)
    if args.stage in {"assemble", "all"}:
        assemble(args, plan)
        if args.publish:
            publish_aliases(args)


if __name__ == "__main__":
    main()
