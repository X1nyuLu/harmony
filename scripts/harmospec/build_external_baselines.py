#!/usr/bin/env python3
"""Build split-preserving external spectrum-baseline feature LMDBs.

The command preserves every HarmoSpec record and scaffold split, while adding
the graph contracts required by the selected external IR baselines.  It
does not resample spectra or change targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lmdb
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.external_baseline_features import (
    chemprop_ir_features,
    chemprop_phase_features,
    graphormer_phase_code,
    graphormer_ir_features,
    harmonet_graph_features,
    molspectra_features,
    pasgen_features,
)


METADATA_FILES = (
    "metadata_schema.json", "metadata_vocab.json", "metadata_train_stats.json",
    "metadata_schema_audit.csv", "split_summary.json",
)
PASGEN_EMBEDDING_URL = (
    "https://raw.githubusercontent.com/ngs00/PASGeN/main/"
    "res/matscholar-embedding.json")
PASGEN_EMBEDDING_SHA256 = (
    "a2fe38f38d23921ba46484579ca52bd3233e96786ee591e593c6be84bca74d58")
PASGEN_EMBEDDING_PATH = (
    ROOT / "datasets/external_resources/PASGeN/matscholar-embedding.json")
DEFAULT_BASELINES = ("chemprop", "graphormer", "pasgen")
DATASET_VERSION = "chemprop-graphormer-ir-pasgen-v8"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-ds", default="harmospec-v2")
    parser.add_argument("--output-ds", default="harmospec-v2-external-baselines")
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 1)))
    parser.add_argument("--max-hops", type=int, default=5)
    parser.add_argument(
        "--baselines", nargs="+",
        choices=(
            "harmonet_graph", "molspectra", "graphormer", "pasgen",
            "chemprop"),
        default=DEFAULT_BASELINES,
        help="feature families to add; select one name for a lightweight "
             "single-baseline dataset (default: chemprop graphormer pasgen)")
    parser.add_argument(
        "--pasgen-embedding", type=Path,
        default=PASGEN_EMBEDDING_PATH,
        help="PASGeN's official 200-D MatScholar element embedding JSON "
             f"(default: {PASGEN_EMBEDDING_PATH})")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _open_read(path):
    return lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                     readahead=False, max_readers=256)


def _length(env):
    with env.begin() as transaction:
        return int(pickle.loads(transaction.get(b"length")))


def _record_smiles(record):
    value = record.get("canonical_smiles") or record.get("smiles")
    if not value:
        raise KeyError("HarmoSpec record has no canonical molecular SMILES")
    return value


def _minimal_record(record):
    fields = (
        "smiles", "sample_phase", "phase", "preparation", "matrix_high",
        "matrix_low", "matrix_canonical",
    )
    output = {field: record.get(field) for field in fields}
    output["smiles"] = _record_smiles(record)
    return output


def _feature_key(record, baselines):
    if "graphormer" in baselines or "chemprop" in baselines:
        return _record_smiles(record), graphormer_phase_code(record)
    return _record_smiles(record)


def _worker(payload):
    (record, max_hops, pasgen_embedding, baselines,
     chemprop_phase_mean, chemprop_phase_std) = payload
    features = {}
    if "harmonet_graph" in baselines:
        features.update(harmonet_graph_features(record["smiles"]))
    if "molspectra" in baselines:
        features.update(molspectra_features(record["smiles"]))
    if "graphormer" in baselines:
        features.update(graphormer_ir_features(
            record["smiles"], record, max_hops=max_hops))
    if "pasgen" in baselines:
        features.update(pasgen_features(
            record["smiles"], pasgen_embedding))
    if "chemprop" in baselines:
        features.update(chemprop_ir_features(
            record["smiles"], record,
            phase_mean=chemprop_phase_mean,
            phase_std=chemprop_phase_std))
    features["external_baseline_version"] = DATASET_VERSION
    return _feature_key(record, baselines), features


def _build_split(
        source_path, output_path, workers, max_hops, pasgen_embedding,
        baselines, chemprop_phase_mean=None, chemprop_phase_std=None):
    source = _open_read(source_path)
    count = _length(source)
    representatives = {}
    with source.begin() as transaction:
        for index in tqdm(range(count), desc=f"Index {source_path.stem}"):
            record = pickle.loads(transaction.get(str(index).encode("ascii")))
            minimal = _minimal_record(record)
            representatives.setdefault(
                _feature_key(minimal, baselines), minimal)

    context = mp.get_context("spawn")
    payloads = ((
        record, max_hops, str(pasgen_embedding), tuple(baselines),
        chemprop_phase_mean, chemprop_phase_std)
                for record in representatives.values())
    features = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        iterator = pool.map(_worker, payloads, chunksize=8)
        for key, value in tqdm(
                iterator, total=len(representatives),
                desc=f"Features {source_path.stem} ({workers} workers)"):
            features[key] = value

    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    output = lmdb.open(str(temporary), subdir=False, map_size=max(1 << 30, count * 700_000),
                       meminit=False, map_async=True)
    with source.begin() as read_transaction, output.begin(write=True) as write_transaction:
        for index in tqdm(range(count), desc=f"Write {output_path.stem}"):
            key = str(index).encode("ascii")
            record = pickle.loads(read_transaction.get(key))
            record.update(features[_feature_key(record, baselines)])
            write_transaction.put(key, pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
        write_transaction.put(b"length", pickle.dumps(count))
    output.sync()
    output.close()
    source.close()
    temporary.replace(output_path)
    for lock_path in (
            Path(f"{temporary}-lock"), Path(f"{output_path}-lock")):
        if lock_path.exists():
            lock_path.unlink()
    return count, len(representatives)


def _chemprop_phase_stats(train_path):
    """Fit Chemprop's feature scaler on train records only."""
    source = _open_read(train_path)
    count = _length(source)
    rows = []
    with source.begin() as transaction:
        for index in range(count):
            record = pickle.loads(transaction.get(str(index).encode("ascii")))
            rows.append(chemprop_phase_features(record))
    source.close()
    values = np.asarray(rows, dtype=np.float32)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _prepare_pasgen_embedding(path):
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"PASGeN embedding not found: {path}\n"
            f"Expected the repository resource at {PASGEN_EMBEDDING_PATH}, "
            "or pass --pasgen-embedding /path/to/matscholar-embedding.json")
    checksum = _sha256(path)
    if checksum != PASGEN_EMBEDDING_SHA256:
        raise RuntimeError(
            f"Unexpected PASGeN embedding checksum for {path}: {checksum}")
    return path


def main():
    args = parse_args()
    baselines = tuple(dict.fromkeys(args.baselines))
    pasgen_embedding = None
    if "pasgen" in baselines:
        pasgen_embedding = _prepare_pasgen_embedding(args.pasgen_embedding)
    source_dir = args.data_root / args.source_ds
    output_dir = args.data_root / args.output_ds
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{output_dir} is not empty; pass --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    chemprop_phase_mean = chemprop_phase_std = None
    if "chemprop" in baselines:
        chemprop_phase_mean, chemprop_phase_std = _chemprop_phase_stats(
            source_dir / "train.lmdb")

    summary = {
        "version": DATASET_VERSION,
        "source_dataset": args.source_ds,
        "output_dataset": args.output_ds,
        "max_hops": args.max_hops,
        "baselines": list(baselines),
        "splits": {},
        "reference_repositories": {
            name: url for name, url in {
                "HarmoNet graph features": (
                    "https://github.com/lzjforyou/MolSpectra"),
                "MolSpectra": "https://github.com/lzjforyou/MolSpectra",
                "Graphormer-IR": "https://github.com/HopkinsLaboratory/Graphormer-IR",
                "PASGeN": "https://github.com/ngs00/PASGeN",
                "Chemprop-IR": "https://github.com/gfm-collab/chemprop-IR",
            }.items() if {
                "HarmoNet graph features": "harmonet_graph",
                "MolSpectra": "molspectra",
                "Graphormer-IR": "graphormer",
                "PASGeN": "pasgen",
                "Chemprop-IR": "chemprop",
            }[name] in baselines
        },
        "pasgen_embedding": {
            "path": str(pasgen_embedding) if pasgen_embedding else None,
            "source": PASGEN_EMBEDDING_URL,
            "sha256": PASGEN_EMBEDDING_SHA256,
        },
        "chemprop_phase_scaler": {
            "columns": ["gas", "liquid", "KBr", "nujol_mull", "CCl4"],
            "mean": (chemprop_phase_mean.tolist()
                     if chemprop_phase_mean is not None else None),
            "std": (chemprop_phase_std.tolist()
                    if chemprop_phase_std is not None else None),
            "fit_split": "train",
        },
        "compatibility_notes": [
            "Targets remain on HarmoSpec's 400-4000 cm^-1, 1024-point grid.",
            *([
                "HarmoNet graph ablations reuse MolSpectra's 62-D atom "
                "descriptors and 20-step RWSE, plus shortest-path distances; "
                "unused HDSE and bond features are intentionally omitted."
            ] if "harmonet_graph" in baselines else []),
            *([
                "MolSpectra features include its 62-D physicochemical atom "
                "contract, 21-D bond contract, 20-step RWSE, SPD/HDSE, and "
                "atomic numbers for verified heavy-atom alignment with "
                "HarmoNet's explicit-H graph."
            ] if "molspectra" in baselines else []),
            "Graphormer-IR uses the reference 96-class bond hash, directed "
            "phase-node edges, Floyd-Warshall paths, and collator index offsets.",
            "Graphormer-IR unknown phases use code 0; its five published phase "
            "codes remain unchanged.",
            "PASGeN uses explicit hydrogens, the official 200-D MatScholar "
            "element vectors, 23 bond classes including self loops, and a "
            "fourth unknown-state category only to preserve HarmoSpec records.",
            "Nine bondless HarmoSpec train records receive PASGeN SELF edges "
            "instead of being dropped, preserving the fixed scaffold split.",
            "Chemprop-IR uses explicit hydrogens, the published 133-D atom "
            "features and 14-D bond features, paired directed bonds, and "
            "train-only standardized five-way phase/solvent indicators.",
        ],
    }
    for split in ("train", "val", "test"):
        records, feature_groups = _build_split(
            source_dir / f"{split}.lmdb", output_dir / f"{split}.lmdb",
            args.workers, args.max_hops, pasgen_embedding, baselines,
            chemprop_phase_mean, chemprop_phase_std)
        summary["splits"][split] = {
            "records": records, "unique_smiles_phase_groups": feature_groups}
    for filename in METADATA_FILES:
        source = source_dir / filename
        if source.exists():
            shutil.copy2(source, output_dir / filename)
    (output_dir / "external_baseline_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
