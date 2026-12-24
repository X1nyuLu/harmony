#!/usr/bin/env python3
"""Build the HarmoSpec metadata-v2 tensorization contract from train only."""

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from tqdm import tqdm


SCHEMA_VERSION = "harmospec-metadata-v2"
CATEGORICAL_VOCABS = {
    "metadata_source": ["unknown", "nist", "sdbs"],
    "sample_phase": ["unknown", "gas", "liquid", "solid"],
    "preparation": [
        "unknown", "neat", "gas_cell", "film", "powder", "kbr_disc",
        "ki_disc", "nujol_mull", "split_mull", "solution_cell"],
    "matrix_high": [
        "unknown", "none", "kbr", "ki", "nujol", "fluorolube", "ccl4",
        "cs2", "water", "organic_solvent", "n2", "other"],
    "matrix_low": [
        "unknown", "none", "kbr", "ki", "nujol", "fluorolube", "ccl4",
        "cs2", "water", "organic_solvent", "n2", "other"],
    "measurement_mode": [
        "unknown", "transmission", "atr", "reflectance", "drifts"],
    "instrument_architecture": [
        "unknown", "ftir", "grating", "prism", "prism_grating", "other"],
    "coupled_technique": ["unknown", "none", "gc_ir", "other"],
    "apodization_type": [
        "unknown", "none", "strong", "triangular", "boxcar", "other"],
    "signal_origin": ["unknown", "digital_jcamp", "image_trace"],
    "collection": ["unknown", "coblentz", "nist", "epa", "pnnl", "other"],
    "concentration_unit": [
        "unknown", "percent", "mass_fraction", "g_per_l"],
}
CONTINUOUS_FIELDS = [
    "matrix_boundary_cm1", "resolution_cm1",
    "sampling_interval_high_cm1", "sampling_interval_low_cm1",
    "sampling_boundary_cm1", "laser_wavelength_nm", "concentration_value",
    "temperature_k", "pressure_mmhg", "flow_rate_l_min",
]
PROCESSING_FLAGS = [
    "digitized_hardcopy", "two_segment_digitization", "image_extracted"]
CORE_FIELDS = [
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1", "measurement_mode", "resolution_cm1",
    "laser_wavelength_nm",
]
ACQUISITION_FIELDS = [
    "instrument_architecture", "coupled_technique",
    "sampling_interval_high_cm1", "sampling_interval_low_cm1",
    "sampling_boundary_cm1", "apodization_type", "signal_origin",
]
PROVENANCE_FIELDS = ["metadata_source", "collection"]


def iter_lmdb(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                    readahead=False, max_readers=2)
    try:
        with env.begin() as txn:
            length = pickle.loads(txn.get(b"length"))
            for index in range(length):
                yield pickle.loads(txn.get(str(index).encode("ascii")))
    finally:
        env.close()


def finite(value):
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def build(dataset):
    records = list(tqdm(iter_lmdb(dataset / "train.lmdb"),
                        desc="Metadata schema (train)"))
    stats = {}
    for field in CONTINUOUS_FIELDS:
        values = np.asarray([
            float(record[field]) for record in records
            if finite(record.get(field))], dtype=np.float64)
        stats[field] = {
            "count": int(values.size),
            "mean": float(values.mean()) if values.size else 0.0,
            "std": float(values.std()) if values.size and values.std() > 0 else 1.0,
            "min": float(values.min()) if values.size else None,
            "max": float(values.max()) if values.size else None,
        }

    vocab = {
        field: {category: index for index, category in enumerate(categories)}
        for field, categories in CATEGORICAL_VOCABS.items()
    }
    schema = {
        "version": SCHEMA_VERSION,
        "categorical_fields": list(CATEGORICAL_VOCABS),
        "continuous_fields": CONTINUOUS_FIELDS,
        "processing_flags": PROCESSING_FLAGS,
        "field_groups": {
            "core": CORE_FIELDS,
            "acquisition": ACQUISITION_FIELDS,
            "provenance": PROVENANCE_FIELDS,
        },
        "normalization": "train-only z-score; missing values become zero with mask=false",
        "unknown_category_index": 0,
    }
    return records, schema, vocab, stats


def audit(dataset, vocab):
    rows = []
    for split in ("train", "val", "test"):
        counters = {field: Counter() for field in vocab}
        size = 0
        for record in tqdm(iter_lmdb(dataset / f"{split}.lmdb"),
                           desc=f"Metadata audit ({split})"):
            size += 1
            for field in vocab:
                value = str(record.get(field, "unknown") or "unknown").lower()
                counters[field][value] += 1
        for field, counts in counters.items():
            for category, count in sorted(counts.items()):
                rows.append({
                    "split": split,
                    "field": field,
                    "category": category,
                    "count": count,
                    "fraction": count / max(size, 1),
                    "in_vocab": category in vocab[field],
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=Path("datasets/harmospec-v2"))
    args = parser.parse_args()
    records, schema, vocab, stats = build(args.dataset)
    if not records:
        raise RuntimeError("The training split is empty")
    version_counts = Counter(record.get("metadata_version") for record in records)
    if set(version_counts) != {SCHEMA_VERSION}:
        raise ValueError(f"Unexpected train metadata versions: {version_counts}")

    args.dataset.mkdir(parents=True, exist_ok=True)
    (args.dataset / "metadata_schema.json").write_text(
        json.dumps(schema, indent=2) + "\n")
    (args.dataset / "metadata_vocab.json").write_text(
        json.dumps(vocab, indent=2) + "\n")
    (args.dataset / "metadata_train_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n")
    frame = audit(args.dataset, vocab)
    frame.to_csv(args.dataset / "metadata_schema_audit.csv", index=False)
    unseen = frame[(frame.split != "train") & ~frame.in_vocab]
    if len(unseen):
        raise ValueError(
            "Canonical categories outside the frozen vocabulary:\n"
            + unseen.to_string(index=False))
    print(f"Wrote metadata-v2 schema for {len(records)} train records")


if __name__ == "__main__":
    main()
