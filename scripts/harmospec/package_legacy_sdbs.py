#!/usr/bin/env python3
"""Join existing legacy SDBS artifacts into a portable, verified tar bundle.

No inference is performed and source LMDBs are opened read-only without locks.
Original paired records and split order are preserved. The bundle also includes
the existing single-modality HarmoNet view, metadata provenance and source hashes.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import tarfile
import tempfile

import lmdb
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SPLITS = {"train": "train", "eval": "val", "test": "test"}
METADATA_FIELDS = (
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1", "metadata_available", "metadata_inferred",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_lmdb(path):
    environment = lmdb.open(
        str(path), subdir=False, readonly=True, lock=False, readahead=False,
    )
    try:
        with environment.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            return [pickle.loads(transaction.get(str(i).encode()))
                    for i in range(length)]
    finally:
        environment.close()


def write_lmdb(path, records):
    environment = lmdb.open(
        str(path), subdir=False, map_size=1 << 30, lock=False,
    )
    try:
        with environment.begin(write=True) as transaction:
            for index, record in enumerate(records):
                transaction.put(str(index).encode(), pickle.dumps(record))
            transaction.put(b"length", pickle.dumps(len(records)))
        environment.sync()
    finally:
        environment.close()


def validate_spectrum(values, context):
    array = np.asarray(values)
    if array.shape != (1024,) or not np.isfinite(array).all():
        raise ValueError(f"Invalid 1024-point spectrum: {context}")
    return array


def build_paired_records(legacy, harmonic, sidecars, split, harmonic_split):
    if len(harmonic) != 2 * len(legacy) or len(sidecars) != len(legacy):
        raise ValueError(f"Incomplete sources: {split}")
    lookup = {}
    for record in harmonic:
        key = (record["legacy_record_index"], record["modality"])
        if key in lookup or record["legacy_split"] != harmonic_split:
            raise ValueError(f"Duplicate or wrong-split harmonic record: {key}")
        lookup[key] = record
    records = []
    for index, (original, sidecar) in enumerate(zip(legacy, sidecars)):
        filename = str(original["filename"])
        if (sidecar["index"] != index or sidecar["filename"] != filename
                or sidecar["split"] != split):
            raise ValueError(f"Provenance mismatch: {split}:{index}")
        item = dict(original)
        item.update({
            "bundle_schema": "legacy-sdbs-comprehensive-v1",
            "legacy_split": split,
            "legacy_record_index": index,
            "metadata": {},
            "spectrum_context": {},
        })
        for modality in ("ir", "raman"):
            record = lookup[index, modality]
            if str(record["source_record_id"]) != filename:
                raise ValueError(f"Source identity mismatch: {split}:{index}")
            experimental = validate_spectrum(original[modality], filename)
            if not np.array_equal(experimental, record["experimental_spectrum"]):
                raise ValueError(f"Experimental spectrum changed: {split}:{index}")
            if not record["full_ml_valid"]:
                raise ValueError(f"Invalid harmonic route: {split}:{index}")
            values = validate_spectrum(record["harmonic_spectrum"], filename)
            item[f"harmonic_{modality}"] = values.copy()
            item["metadata"][modality] = {
                field: record[field] for field in METADATA_FIELDS
            }
            for field in METADATA_FIELDS:
                if record[field] != sidecar[modality]["selected_metadata"][field]:
                    raise ValueError(f"Metadata mismatch: {split}:{index}:{field}")
            item["spectrum_context"][modality] = {
                field: value for field, value in record.items()
                if field not in METADATA_FIELDS
                and field not in ("experimental_spectrum", "harmonic_spectrum")
            }
        if item["spectrum_context"]["ir"]["molecule_id"] != item["spectrum_context"]["raman"]["molecule_id"]:
            raise ValueError(f"IR/Raman molecular identity mismatch: {split}:{index}")
        records.append(item)
    return records


def verify_roundtrip(path, expected):
    actual = read_lmdb(path)
    if len(actual) != len(expected):
        raise ValueError(f"Read-back length mismatch: {path}")
    for index, (written, source) in enumerate(zip(actual, expected)):
        if pickle.dumps(written) != pickle.dumps(source):
            raise ValueError(f"Read-back changed record: {path}:{index}")


def build_bundle(args):
    output = args.output.resolve()
    archive = args.archive.resolve() if args.archive else output.with_suffix(".tar")
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    for target in (output, archive, checksum):
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite: {target}")
    source_manifest = json.loads((args.harmonic_root / "build_manifest.json").read_text())
    if source_manifest["status"] != "complete":
        raise ValueError("Harmonic source is not a complete dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    identities, counts, source_hashes = {}, {}, {}
    (staging / "paired").mkdir()
    (staging / "harmonet").mkdir()
    shutil.copytree(args.legacy_root / "provenance", staging / "provenance")
    (staging / "source_manifests").mkdir()
    shutil.copy2(args.legacy_root / "manifest.json", staging / "source_manifests/legacy.json")
    shutil.copy2(args.harmonic_root / "build_manifest.json", staging / "source_manifests/harmonic.json")
    for name in ("metadata_schema.json", "metadata_vocab.json", "metadata_train_stats.json"):
        shutil.copy2(args.harmonic_root / name, staging / "harmonet" / name)
    for split, harmonic_split in SPLITS.items():
        original_path = args.legacy_root / f"sdbs_{split}.lmdb"
        harmonic_path = args.harmonic_root / f"{harmonic_split}.lmdb"
        sidecar_path = args.legacy_root / "provenance" / f"{split}.jsonl"
        originals = read_lmdb(original_path)
        harmonic = read_lmdb(harmonic_path)
        sidecars = [json.loads(line) for line in sidecar_path.read_text().splitlines() if line.strip()]
        source_hashes[split] = {
            "legacy": sha256(original_path),
            "harmonic": sha256(harmonic_path),
            "provenance": sha256(sidecar_path),
        }
        if source_hashes[split]["legacy"] != source_manifest["source_sha256"][harmonic_split]:
            raise ValueError(f"Legacy source hash differs from harmonic build: {split}")
        if source_hashes[split]["provenance"] != source_manifest["metadata_sidecar_sha256"][harmonic_split]:
            raise ValueError(f"Provenance hash differs from harmonic build: {split}")
        paired = build_paired_records(originals, harmonic, sidecars, split, harmonic_split)
        paired_path = staging / "paired" / f"sdbs_{split}.lmdb"
        write_lmdb(paired_path, paired)
        verify_roundtrip(paired_path, paired)
        single_path = staging / "harmonet" / f"{harmonic_split}.lmdb"
        shutil.copy2(harmonic_path, single_path)
        if sha256(single_path) != source_hashes[split]["harmonic"]:
            raise ValueError(f"Harmonic copy hash mismatch: {split}")
        identities[split] = {
            item["spectrum_context"]["ir"]["molecule_id"].split("-")[0]
            for item in paired
        }
        counts[split] = {
            "paired_records": len(paired), "single_modality_records": len(harmonic),
            "unique_connectivities": len(identities[split]),
            "force_source_paired_records": dict(Counter(
                item["spectrum_context"]["ir"]["eqv3_force_source"] for item in paired
            )),
        }
        print(json.dumps({"split": split, **counts[split], "readback": "passed"}), flush=True)
    overlaps = {
        f"{left}_{right}": sorted(identities[left] & identities[right])
        for left, right in (("train", "eval"), ("train", "test"), ("eval", "test"))
    }
    manifest = {
        "schema": "legacy-sdbs-comprehensive-v1", "status": "complete",
        "grid": [400, 4000, 1024], "counts": counts,
        "source_sha256": source_hashes,
        "harmonic_kind": "EqV3 FullML harmonic spectra, direct-force with marked gradient fallback; not Gaussian DFT",
        "split_policy": "Exact original legacy membership and record order; no filtering",
        "connectivity_overlap": overlaps,
        "transform": "No resampling, normalization, frequency rescaling or SG added by packaging",
        "metadata_policy": "Separate IR/Raman metadata; unknown and none retained verbatim",
        "caveats": [
            "Original splits are not strictly molecule-disjoint; inspect connectivity_overlap before training.",
            "Unknown metadata means unrecorded, not absent; none means no matrix.",
            "Harmonic metadata_train_stats.json is the frozen source file, not recomputed on legacy SDBS.",
            "LMDB records use Python pickle; only load trusted archives.",
        ],
    }
    (staging / "README.md").write_text(
        "# Comprehensive legacy SDBS\n\n"
        "`paired/sdbs_{train,eval,test}.lmdb` preserves every original Vib2Mol field "
        "and adds `harmonic_ir`, `harmonic_raman`, modality-keyed `metadata`, "
        "and `spectrum_context` (valid masks, identities, force route and image provenance).\n\n"
        "`harmonet/{train,val,test}.lmdb` is the unchanged single-modality source view; "
        "its `val` corresponds to paired `eval`. Metadata schema/vocabulary/source statistics "
        "are included. `provenance/` contains complete original image-matching sidecars.\n\n"
        "Train/eval/test: 2393/140/282 paired records, or 4786/280/564 single-modality records. "
        "Each spectrum has 1024 points over 400–4000 cm^-1. No spectra are changed. "
        "Harmonic spectra are learned EqV3 outputs, not Gaussian DFT.\n\n"
        "IR and Raman conditions can differ. `unknown` is unrecorded; `none` is no matrix. "
        "Do not overwrite unknown with none. Existing force fallback and OOD flags are preserved.\n\n"
        "This package preserves legacy splits for reproduction; it is NOT a new leakage-clean "
        "training dataset. See manifest.json for connectivity overlaps and all file hashes.\n\n"
        "LMDB convention: `subdir=False`; key `length` and decimal index keys are pickle-encoded. "
        "For read-only loading use `readonly=True, lock=False`. Only unpickle trusted files.\n",
    )
    manifest["files_sha256"] = {
        str(path.relative_to(staging)): sha256(path)
        for path in sorted(staging.rglob("*")) if path.is_file()
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2))
    os.replace(staging, output)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{archive.name}.", dir=archive.parent, delete=False) as handle:
        temporary_archive = Path(handle.name)
    with tarfile.open(temporary_archive, "w") as bundle:
        bundle.add(output, arcname=output.name, recursive=True)
    with tarfile.open(temporary_archive, "r") as bundle:
        if any(not (member.isfile() or member.isdir()) for member in bundle.getmembers()):
            raise ValueError("Archive must not contain symlinks or special files")
        for relative, expected_hash in manifest["files_sha256"].items():
            stream = bundle.extractfile(f"{output.name}/{relative}")
            digest = hashlib.sha256()
            with stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected_hash:
                raise ValueError(f"Tar member checksum mismatch: {relative}")
    os.replace(temporary_archive, archive)
    checksum.write_text(f"{sha256(archive)}  {archive.name}\n")
    print(json.dumps({"output": str(output), "archive": str(archive),
                      "bytes": archive.stat().st_size, "checksum": str(checksum),
                      "overlap_counts": {key: len(value) for key, value in overlaps.items()},
                      "archive_verification": "passed"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, default=ROOT / "datasets/legacy-sdbs-vib2mol-v1")
    parser.add_argument("--harmonic-root", type=Path, default=ROOT / "datasets/harmospec-legacy-sdbs-fullml-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/legacy-sdbs-comprehensive-v1")
    parser.add_argument("--archive", type=Path)
    build_bundle(parser.parse_args())


if __name__ == "__main__":
    main()
