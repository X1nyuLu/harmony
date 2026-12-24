#!/usr/bin/env python3
"""Assemble the deployment-faithful FullML HarmoSpec dataset.

The default ``fullml`` policy keeps every successful EqV3 result and drops
only molecules for which the learned pipeline failed to produce an output.
Selection never uses EqV3--DFT similarity or predicted-mode QC. Historical
diagnostic policies remain available only when requested explicitly:

* fullml: keep every successful EqV3 result exactly as predicted;
* clean: keep successful, single-component molecules without a deep imaginary
  mode;
* hybrid: keep all source records and use their DFT theory only when EqV3 is
  missing, the SMILES is multi-component, or a deep imaginary mode is present.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from collections import Counter
from pathlib import Path

import lmdb
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.harmospec.build_full_ml_dataset import (
    CACHE_VERSION,
    DFT_ONLY_KEYS,
    METADATA_FILES,
    canonical_smiles,
    load_cached,
    molecule_key,
    transformed_record,
)


SPLITS = ("train", "val", "test")
POLICIES = {
    "clean": "drop_missing_and_unstable",
    "fullml": "drop_missing_keep_every_successful_eqv3",
    "hybrid": "dft_fallback_for_missing_or_unstable",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-ds", default="harmospec-v2")
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path("datasets/harmospec-v2-eqv3-fullml-production-cache"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--clean-ds", default="harmospec-v2-eqv3-fullml-clean")
    parser.add_argument("--fullml-ds", default="harmospec-v2-eqv3-fullml")
    parser.add_argument("--hybrid-ds", default="harmospec-v2-eqv3-hybrid")
    parser.add_argument("--deep-imaginary-threshold", type=float, default=-200.0)
    parser.add_argument(
        "--variants", nargs="+", choices=tuple(POLICIES),
        default=("fullml",),
        help=("Datasets to assemble. The publication/deployment default is "
              "fullml; clean and hybrid are historical diagnostics."))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_signature(cache_dir):
    path = cache_dir / "pipeline_signature.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing cache signature: {path}")
    signature = json.loads(path.read_text())
    return signature, json.dumps(signature, sort_keys=True)


def eqv3_qc(cached, canonical, threshold):
    if cached is None:
        return ["missing_eqv3_cache"]
    reasons = []
    if "." in canonical:
        reasons.append("multi_component_smiles")
    minimum = float(cached["min_signed_frequency_cm1"].item())
    if minimum < threshold:
        reasons.append("deep_imaginary_mode")
    return reasons


def fallback_record(record, cached, key, reasons):
    """Return a compact record whose harmonic theory remains DFT-derived."""
    item = dict(record)
    for name in DFT_ONLY_KEYS:
        item.pop(name, None)
    item.update({
        "full_ml_valid": False,
        "theory_source": "dft_fallback",
        "predicted_spectrum_source": "dft_harmonic_fallback",
        "geometry_source": "dft_optimized_fallback",
        "full_ml_fallback_reason": list(reasons),
        "full_ml_molecule_key": key,
        "full_ml_pipeline_version": CACHE_VERSION,
    })
    if cached is not None:
        item.update({
            "eqv3_optimization_converged": bool(
                cached["optimization_converged"].item()),
            "eqv3_optimization_final_fmax_eV_A": float(
                cached["optimization_final_fmax_eV_A"].item()),
            "eqv3_optimization_fire_steps": int(
                cached["optimization_fire_steps"].item()),
            "eqv3_optimization_lbfgs_steps": int(
                cached["optimization_lbfgs_steps"].item()),
            "eqv3_frequency_n_imaginary": int(
                cached["n_imaginary"].item()),
            "eqv3_frequency_min_signed_cm1": float(
                cached["min_signed_frequency_cm1"].item()),
            "qme14s_heavy_atom_ood": bool(
                cached["qme14s_heavy_atom_ood"].item()),
        })
    return item


def predicted_record(record, cached, key):
    item = transformed_record(record, cached, key)
    item.update({
        "theory_source": "eqv3",
        "full_ml_fallback_reason": [],
    })
    return item


def choose_record(policy, record, cached, key, reasons):
    if policy == "clean":
        return None if reasons else predicted_record(record, cached, key)
    if policy == "fullml":
        return (None if cached is None
                else predicted_record(record, cached, key))
    if policy == "hybrid":
        return (fallback_record(record, cached, key, reasons) if reasons
                else predicted_record(record, cached, key))
    raise ValueError(policy)


def remove_path(path):
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def write_split(source, target, policy, cache_dir, signature_text,
                threshold, overwrite):
    incomplete = Path(str(target) + ".incomplete")
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {target}")
    remove_path(incomplete)
    if target.exists():
        remove_path(target)

    source_env = lmdb.open(
        str(source), subdir=False, readonly=True, lock=False,
        readahead=False, meminit=False)
    with source_env.begin() as transaction:
        source_length = int(pickle.loads(transaction.get(b"length")))
    output_env = lmdb.open(
        str(incomplete), subdir=False,
        map_size=max(1 << 30, source_length * 350_000), meminit=False)
    counters = Counter(source_records=source_length)
    molecule_sources = {}
    output_index = 0
    try:
        with (source_env.begin() as source_transaction,
              output_env.begin(write=True) as output_transaction):
            for source_index in tqdm(
                    range(source_length),
                    desc=f"Write {target.parent.name}/{target.stem}"):
                raw = source_transaction.get(str(source_index).encode("ascii"))
                if raw is None:
                    raise KeyError(f"Missing source record {source_index}")
                record = pickle.loads(raw)
                canonical = canonical_smiles(record)
                key = molecule_key(canonical)
                cached = load_cached(
                    cache_dir / f"{key}.npz", signature_text, canonical)
                reasons = eqv3_qc(cached, canonical, threshold)
                item = choose_record(
                    policy, record, cached, key, reasons)
                if item is None:
                    counters["dropped_records"] += 1
                    for reason in reasons:
                        counters[f"dropped_{reason}"] += 1
                    continue
                source_name = item["theory_source"]
                counters[f"{source_name}_records"] += 1
                molecule_sources[key] = source_name
                output_transaction.put(
                    str(output_index).encode("ascii"),
                    pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL))
                output_index += 1
            output_transaction.put(b"length", pickle.dumps(output_index))
        output_env.sync()
    finally:
        output_env.close()
        source_env.close()
    os.replace(incomplete, target)
    lock = Path(str(incomplete) + "-lock")
    if lock.exists():
        lock.unlink()
    counters["records"] = output_index
    counters["molecules"] = len(molecule_sources)
    counters["eqv3_molecules"] = sum(
        source == "eqv3" for source in molecule_sources.values())
    counters["dft_fallback_molecules"] = sum(
        source == "dft_fallback" for source in molecule_sources.values())
    return dict(counters)


def assemble_variant(source_dir, output_dir, policy, args,
                     signature, signature_text):
    if output_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output_dir} already exists; pass --overwrite to replace it")
    if output_dir.exists():
        remove_path(output_dir)
    output_dir.mkdir(parents=True)
    split_stats = {}
    try:
        for split in SPLITS:
            split_stats[split] = write_split(
                source_dir / f"{split}.lmdb",
                output_dir / f"{split}.lmdb",
                policy, args.cache_dir, signature_text,
                args.deep_imaginary_threshold, args.overwrite)
        for name in METADATA_FILES:
            source = source_dir / name
            if source.exists():
                shutil.copy2(source, output_dir / name)
        manifest = {
            "dataset": output_dir.name,
            "source_dataset": source_dir.name,
            "assembly_policy": POLICIES[policy],
            "deep_imaginary_threshold_cm1": args.deep_imaginary_threshold,
            "selection_uses_dft_similarity": False,
            "pipeline": signature,
            "splits": split_stats,
            "records": {
                split: split_stats[split]["records"] for split in SPLITS},
            "theory_source": {
                "eqv3": sum(x.get("eqv3_records", 0)
                            for x in split_stats.values()),
                "dft_fallback": sum(x.get("dft_fallback_records", 0)
                                    for x in split_stats.values()),
            },
        }
        (output_dir / "full_ml_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n")
        return manifest
    except Exception:
        remove_path(output_dir)
        raise


def main():
    args = parse_args()
    source_dir = args.data_root / args.source_ds
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    signature, signature_text = load_signature(args.cache_dir)
    output_names = {
        "clean": args.clean_ds,
        "fullml": args.fullml_ds,
        "hybrid": args.hybrid_ds,
    }
    variants = tuple(
        (policy, args.data_root / output_names[policy])
        for policy in args.variants)
    manifests = {}
    for policy, output_dir in variants:
        manifests[policy] = assemble_variant(
            source_dir, output_dir, policy, args, signature, signature_text)
    print(json.dumps(manifests, indent=2))


if __name__ == "__main__":
    main()
