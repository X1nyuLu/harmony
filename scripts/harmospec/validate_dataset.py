#!/usr/bin/env python3
"""Validate HarmoSpec LMDB schemas, release artifacts, and split isolation."""

import argparse
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def molecule_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def verify_checksums(dataset):
    checksum_path = dataset / "checksums.sha256"
    if not checksum_path.exists():
        return
    for line in checksum_path.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        path = dataset / filename.strip()
        if not path.is_file():
            raise FileNotFoundError(f"Checksum target is missing: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def _v3_scalar(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return str(value)
    return round(parsed, 3) if np.isfinite(parsed) else None


def _v3_metadata_signature(record):
    fields = (
        "sample_phase", "preparation", "matrix_high", "matrix_low",
        "matrix_boundary_cm1", "laser_wavelength_nm",
    )
    values = tuple(_v3_scalar(record[field]) for field in fields)
    status = tuple(
        (field, bool(record["metadata_available"].get(field, False)),
         bool(record["metadata_inferred"].get(field, False)))
        for field in fields
    )
    return values + status


def _v3_target_digest(record):
    mask = np.asarray(record["valid_mask"], dtype=bool)
    spectrum = np.asarray(record["experimental_spectrum"], dtype=np.float32)
    digest = hashlib.sha256()
    digest.update(np.packbits(mask).tobytes())
    digest.update(spectrum[mask].tobytes())
    return record["modality"], digest.hexdigest()


def _v3_similarity(left, right):
    left_mask = np.asarray(left["valid_mask"], dtype=bool)
    right_mask = np.asarray(right["valid_mask"], dtype=bool)
    overlap = left_mask & right_mask
    overlap_points = int(overlap.sum())
    smaller = min(int(left_mask.sum()), int(right_mask.sum()))
    overlap_fraction = overlap_points / smaller if smaller else 0.0
    if overlap_points < 512 or overlap_fraction < 0.98:
        return None
    left_values = np.asarray(
        left["experimental_spectrum"], dtype=np.float64)[overlap]
    right_values = np.asarray(
        right["experimental_spectrum"], dtype=np.float64)[overlap]
    denominator = np.linalg.norm(left_values) * np.linalg.norm(right_values)
    cosine = (float(np.dot(left_values, right_values) / denominator)
              if denominator else 0.0)
    rmse = float(np.sqrt(np.mean((left_values - right_values) ** 2)))
    return cosine, rmse


def validate_v3_target_uniqueness(dataset):
    """Reject target-level leakage and residual strict near-duplicates."""
    target_owners = {}
    for split in ("train", "val", "test"):
        path = dataset / f"{split}.lmdb"
        env = lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                        readahead=False, max_readers=16)
        groups = defaultdict(dict)
        try:
            with env.begin() as transaction:
                length = int(pickle.loads(transaction.get(b"length")))
                for index in range(length):
                    record = pickle.loads(transaction.get(
                        str(index).encode("ascii")))
                    if not str(record.get("schema_version", "")).startswith(
                            "harmospec-v3."):
                        continue
                    fingerprint = _v3_target_digest(record)
                    owner = target_owners.get(fingerprint)
                    if owner is not None and owner[0] != record["molecule_id"]:
                        raise ValueError(
                            "Cross-molecule identical target: "
                            f"{owner[1]} ({owner[2]}) vs "
                            f"{record['record_id']} ({split})")
                    target_owners.setdefault(
                        fingerprint,
                        (record["molecule_id"], record["record_id"], split))
                    key = (
                        record["molecule_id"], record["modality"],
                        _v3_metadata_signature(record),
                    )
                    experimental_id = str(
                        record.get("experimental_id") or record["record_id"])
                    groups[key].setdefault(experimental_id, index)

                for representatives in groups.values():
                    indices = list(representatives.values())
                    if len(indices) < 2:
                        continue
                    records = [pickle.loads(transaction.get(
                        str(index).encode("ascii"))) for index in indices]
                    for right_index, right in enumerate(records):
                        for left in records[:right_index]:
                            similarity = _v3_similarity(left, right)
                            if similarity is None:
                                continue
                            cosine, rmse = similarity
                            if cosine >= 0.9999 and rmse <= 0.003:
                                raise ValueError(
                                    "Residual v3 near-duplicate: "
                                    f"{left['record_id']} vs "
                                    f"{right['record_id']} "
                                    f"(cosine={cosine:.8f}, rmse={rmse:.6f})")
        finally:
            env.close()


def validate_v3_theory_relations(dataset, manifest):
    """Validate the one-experiment/one-theory-medoid v3 contract."""
    records = {}
    for split in ("train", "val", "test"):
        env = lmdb.open(
            str(dataset / f"{split}.lmdb"), subdir=False, readonly=True,
            lock=False, readahead=False, max_readers=4)
        try:
            with env.begin() as transaction:
                length = int(pickle.loads(transaction.get(b"length")))
                for index in range(length):
                    record = pickle.loads(transaction.get(
                        str(index).encode("ascii")))
                    if record.get("schema_version") != "harmospec-v3.0":
                        continue
                    record_id = str(record["record_id"])
                    if record_id in records:
                        raise ValueError(
                            f"Duplicate v3 record across splits: {record_id}")
                    records[record_id] = (record, split)
        finally:
            env.close()

    selections = pd.read_parquet(
        dataset / "theory_selection_report.parquet")
    required_columns = {
        "record_id", "experimental_id", "molecule_id", "modality",
        "theory_id", "medoid_mean_cosine",
        "match_method", "identity_ambiguous", "candidate_pool_size",
        "split",
    }
    missing_columns = sorted(required_columns - set(selections.columns))
    if missing_columns:
        raise KeyError(
            "theory_selection_report.parquet missing columns "
            f"{missing_columns}")
    if selections["record_id"].astype(str).duplicated().any():
        raise ValueError("Theory selection report has duplicate record IDs")
    if set(selections["record_id"].astype(str)) != set(records):
        raise ValueError(
            "Theory selection report record IDs do not match split LMDBs")

    expected_theory_ids = set()
    molecule_theories = {}
    molecule_pool_sizes = {}
    for row in selections.to_dict("records"):
        record_id = str(row["record_id"])
        record, split = records[record_id]
        if (str(row["experimental_id"]) != record["experimental_id"]
                or record["experimental_id"] != record_id
                or str(row["molecule_id"]) != record["molecule_id"]
                or str(row["modality"]) != record["modality"]
                or str(row["theory_id"]) != record["theory_id"]
                or str(row["split"]) != split):
            raise ValueError(f"{record_id}: LMDB/selection-report mismatch")
        if int(row["candidate_pool_size"]) < 1:
            raise ValueError(f"{record_id}: invalid candidate pool size")
        score = float(row["medoid_mean_cosine"])
        if not np.isfinite(score) or score < -1.0 or score > 1.0:
            raise ValueError(f"{record_id}: invalid medoid mean cosine")
        molecule_id = record["molecule_id"]
        previous = molecule_theories.setdefault(
            molecule_id, record["theory_id"])
        if previous != record["theory_id"]:
            raise ValueError(
                f"{record_id}: molecule does not use one global theory medoid")
        previous_pool = molecule_pool_sizes.setdefault(
            molecule_id, int(row["candidate_pool_size"]))
        if previous_pool != int(row["candidate_pool_size"]):
            raise ValueError(
                f"{record_id}: inconsistent molecule candidate pool size")
        expected_theory_ids.add(record["theory_id"])

    if manifest["theory_selection"].get("theory_sidecar", False):
        sidecar = {}
        env = lmdb.open(
            str(dataset / "theory_records.lmdb"), subdir=False,
            readonly=True, lock=False, readahead=False, max_readers=4)
        try:
            with env.begin() as transaction:
                length = int(pickle.loads(transaction.get(b"length")))
                for index in range(length):
                    record = pickle.loads(transaction.get(
                        str(index).encode("ascii")))
                    theory_id = str(record.get("theory_id", ""))
                    if not theory_id or theory_id in sidecar:
                        raise ValueError("Invalid or duplicate theory sidecar ID")
                    frequencies = np.asarray(
                        record.get("mode_frequency", []), dtype=np.float64)
                    if (not frequencies.size
                            or not np.isfinite(frequencies).all()
                            or float(frequencies.min()) < 0.0):
                        raise ValueError(
                            f"{theory_id}: imaginary/non-finite theory retained")
                    sidecar[theory_id] = record
        finally:
            env.close()
        if set(sidecar) != expected_theory_ids:
            raise ValueError(
                "Theory sidecar IDs do not exactly match materialized pairs")
        for record, _ in records.values():
            theory = sidecar[record["theory_id"]]
            spectrum = np.asarray(
                theory[record["modality"]], dtype=np.float32).reshape(-1)
            spectrum = np.maximum(spectrum, 0)
            spectrum /= max(float(spectrum.max()), 1e-12)
            if not np.allclose(
                    spectrum, record["harmonic_spectrum"], atol=1e-6, rtol=0):
                raise ValueError(
                    f"{record['record_id']}: harmonic/sidecar mismatch")


def validate_split(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                    readahead=False, max_readers=16)
    molecules, scaffolds, record_ids, modalities = set(), set(), set(), Counter()
    try:
        with env.begin() as txn:
            raw_length = txn.get(b"length")
            if raw_length is None:
                raise KeyError(f"{path} has no length key")
            length = int(pickle.loads(raw_length))
            if txn.stat()["entries"] != length + 1:
                raise ValueError(f"{path}: non-contiguous or extra LMDB entries")
            for index in range(length):
                payload = txn.get(str(index).encode("ascii"))
                if payload is None:
                    raise KeyError(f"{path}: missing record {index}")
                record = pickle.loads(payload)
                schema_version = str(record.get("schema_version", ""))
                if schema_version.startswith("harmospec-v3."):
                    if schema_version != "harmospec-v3.0":
                        raise ValueError(
                            f"{path}:{index}: unsupported historical schema "
                            f"{schema_version!r}")
                    if record.get("metadata_version") != "harmospec-metadata-v3":
                        raise ValueError(
                            f"{path}:{index}: invalid v3 metadata version "
                            f"{record.get('metadata_version')!r}")
                    required = (
                        "record_id", "molecule_id", "canonical_smiles",
                        "source", "source_record_id", "modality",
                        "harmonic_spectrum", "experimental_spectrum",
                        "valid_mask", "sample_phase", "preparation",
                        "matrix_high", "matrix_low", "matrix_boundary_cm1",
                        "laser_wavelength_nm", "metadata_available",
                        "metadata_inferred", "snr_db", "grid_coverage",
                        "baseline_method", "baseline_strength",
                        "replicate_count",
                    )
                    if schema_version == "harmospec-v3.0":
                        required += (
                            "experimental_id", "theory_id",
                        )
                    missing = [key for key in required if key not in record]
                    if missing:
                        raise KeyError(f"{path}:{index}: missing v3 fields {missing}")
                    forbidden = {
                        "smiles", "kekule_smiles", "exp_spectrum", "exp_ir",
                        "exp_raman", "ir", "raman", "mask", "hessian",
                        "dipole_derivative", "polarizability_derivative",
                        "mode_displacements", "phase_raw", "condition_raw",
                        "instrument_family", "physical_state_canonical",
                        "preparation_canonical", "matrix_canonical", "score",
                        "dft_wasserstein_cm1", "qc_flags",
                    }
                    leaked = sorted(forbidden & set(record))
                    if leaked:
                        raise ValueError(
                            f"{path}:{index}: legacy/heavy v3 fields {leaked}")
                    if record["record_id"] in record_ids:
                        raise ValueError(
                            f"{path}:{index}: duplicate record_id "
                            f"{record['record_id']}")
                    record_ids.add(record["record_id"])
                    modality = record["modality"]
                    if modality not in {"ir", "raman"}:
                        raise ValueError(
                            f"{path}:{index}: invalid modality {modality!r}")
                    harmonic = np.asarray(record["harmonic_spectrum"]).reshape(-1)
                    experiment = np.asarray(record["experimental_spectrum"]).reshape(-1)
                    mask = np.asarray(record["valid_mask"], dtype=bool).reshape(-1)
                    if harmonic.shape != (1024,) or not np.isfinite(harmonic).all():
                        raise ValueError(f"{path}:{index}: invalid harmonic spectrum")
                    if schema_version == "harmospec-v3.0":
                        if not str(record["experimental_id"]):
                            raise ValueError(
                                f"{path}:{index}: empty experimental_id")
                        if not str(record["theory_id"]):
                            raise ValueError(f"{path}:{index}: empty theory_id")
                        if record["experimental_id"] != record["record_id"]:
                            raise ValueError(
                                f"{path}:{index}: experiment/record ID mismatch")
                    if experiment.shape != (1024,) or mask.shape != (1024,):
                        raise ValueError(f"{path}:{index}: invalid experiment schema")
                    if not np.isfinite(experiment[mask]).all() or mask.sum() < 2:
                        raise ValueError(f"{path}:{index}: invalid measured region")
                    if not np.isnan(experiment[~mask]).all():
                        raise ValueError(
                            f"{path}:{index}: unmeasured region must be NaN")
                    if record["sample_phase"] not in {
                            "unknown", "gas", "liquid", "solid"}:
                        raise ValueError(f"{path}:{index}: invalid sample phase")
                    if not isinstance(record["metadata_available"], dict):
                        raise TypeError(f"{path}:{index}: invalid availability map")
                    if not isinstance(record["metadata_inferred"], dict):
                        raise TypeError(f"{path}:{index}: invalid inference map")
                    molecule = molecule_key(record["canonical_smiles"])
                    mol = Chem.MolFromSmiles(molecule)
                    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                        mol=mol, includeChirality=True)
                    scaffolds.add(scaffold or f"ACYCLIC::{molecule}")
                    molecules.add(molecule)
                    modalities[modality] += 1
                    continue
                if record.get("metadata_version") == "harmospec-metadata-v2":
                    required_metadata = (
                        "sample_phase", "preparation", "matrix_high",
                        "matrix_low", "measurement_mode",
                        "instrument_architecture", "coupled_technique",
                        "collection", "signal_origin", "processing_flags",
                        "metadata_availability", "metadata_inferred")
                    missing = [key for key in required_metadata if key not in record]
                    if missing:
                        raise KeyError(
                            f"{path}:{index}: missing metadata-v2 fields {missing}")
                    if record["sample_phase"] not in {
                            "unknown", "gas", "liquid", "solid"}:
                        raise ValueError(
                            f"{path}:{index}: invalid explicit phase "
                            f"{record['sample_phase']!r}")
                    if not isinstance(record["processing_flags"], dict):
                        raise TypeError(
                            f"{path}:{index}: processing_flags must be a dict")
                modality = "ir" if "exp_ir" in record else "raman" if "exp_raman" in record else None
                if modality is None or ("exp_ir" in record and "exp_raman" in record):
                    raise ValueError(f"{path}:{index}: expected exactly one experimental modality")
                modalities[modality] += 1
                molecules.add(molecule_key(record["smiles"]))
                if "full_ml_valid" in record:
                    theory_source = record.get(
                        "theory_source",
                        "eqv3" if record["full_ml_valid"] else "unknown")
                    expected_provenance = {
                        "eqv3": "eqv3_from_eqv3_optimized_geometry",
                        "dft_fallback": "dft_harmonic_fallback",
                    }
                    if theory_source not in expected_provenance:
                        raise ValueError(
                            f"{path}:{index}: invalid theory source "
                            f"{theory_source!r}")
                    if record.get("predicted_spectrum_source") != (
                            expected_provenance[theory_source]):
                        raise ValueError(
                            f"{path}:{index}: invalid full-ML provenance")
                    for spectrum_key in ("ir", "raman"):
                        spectrum = np.asarray(record[spectrum_key]).reshape(-1)
                        if spectrum.shape != (1024,) or not np.isfinite(spectrum).all():
                            raise ValueError(
                                f"{path}:{index}: invalid {spectrum_key} spectrum")
                    if theory_source == "dft_fallback":
                        if record["full_ml_valid"]:
                            raise ValueError(
                                f"{path}:{index}: DFT fallback marked full-ML")
                        if not record.get("full_ml_fallback_reason"):
                            raise ValueError(
                                f"{path}:{index}: fallback has no reason")
                        continue
                    if not record["full_ml_valid"]:
                        continue
                    required = (
                        "atomic_numbers", "atomic_masses", "coordinates",
                        "mode_frequency", "mode_ir_intensity",
                        "mode_raman_activity", "mode_id",
                        "eqv3_optimization_final_fmax_eV_A",
                        "eqv3_frequency_n_imaginary",
                        "qme14s_heavy_atom_ood")
                    missing = [name for name in required if name not in record]
                    if missing:
                        raise KeyError(
                            f"{path}:{index}: incomplete full-ML schema {missing}")
                    n = len(np.asarray(record["atomic_numbers"]).reshape(-1))
                    if np.asarray(record["atomic_masses"]).reshape(-1).shape != (n,):
                        raise ValueError(f"{path}:{index}: invalid atomic masses")
                    if np.asarray(record["coordinates"]).shape != (n, 3):
                        raise ValueError(f"{path}:{index}: invalid coordinates")
                    lengths = {
                        len(np.asarray(record[name]).reshape(-1))
                        for name in (
                            "mode_frequency", "mode_ir_intensity",
                            "mode_raman_activity", "mode_id")}
                    if len(lengths) != 1 or next(iter(lengths)) == 0:
                        raise ValueError(
                            f"{path}:{index}: inconsistent full-ML mode arrays")
                    leaked = [name for name in (
                        "dft_wasserstein_cm1", "hessian", "dipole_derivative",
                        "polarizability_derivative",
                        "polarizability_derivative_6",
                        "equilibrium_coordinates", "pos",
                        "mode_frequency_raw", "mode_displacements",
                        "mode_displacements_normalized") if name in record]
                    if leaked:
                        raise ValueError(
                            f"{path}:{index}: retained DFT-only fields {leaked}")
                    continue
                n = len(np.asarray(record["atomic_numbers"]).reshape(-1))
                frequencies = np.asarray(record["mode_frequency"]).reshape(-1)
                k = len(frequencies)
                if np.asarray(record["coordinates"]).shape != (n, 3):
                    raise ValueError(f"{path}:{index}: invalid coordinates")
                if np.asarray(record["hessian"]).shape != (3 * n, 3 * n):
                    raise ValueError(f"{path}:{index}: invalid Hessian")
                modes = np.asarray(record["mode_displacements_normalized"])
                if modes.shape != (k, n, 3):
                    raise ValueError(f"{path}:{index}: invalid mode displacements")
                if not np.isfinite(modes).all():
                    raise ValueError(f"{path}:{index}: non-finite mode displacements")
    finally:
        env.close()
    digest = hashlib.sha256("\n".join(sorted(molecules)).encode()).hexdigest()
    return {"records": length, "molecules": len(molecules), "ir": modalities["ir"],
            "raman": modalities["raman"], "molecule_sha256": digest}, molecules, scaffolds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path,
                        default=Path("datasets/harmospec-v3"))
    args = parser.parse_args()
    artifacts = [path for path in args.dataset.iterdir()
                 if path.name.endswith("-lock") or ".incomplete" in path.name]
    if artifacts:
        raise ValueError(f"Unreleased temporary artifacts: {artifacts}")
    manifest_path = args.dataset / "dataset_manifest.json"
    is_v3_release = False
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        schema_version = str(manifest.get("schema_version", ""))
        if schema_version.startswith("harmospec-v3."):
            is_v3_release = True
            required_sidecars = [
                "record_schema.json", "metadata_schema.json", "metadata_vocab.json",
                "metadata_train_stats.json", "split_manifest.json",
                "qc_report.parquet", "dedup_report.parquet",
                "rejected_records.parquet", "provenance.parquet",
                "checksums.sha256",
            ]
            if schema_version == "harmospec-v3.0":
                required_sidecars.append("theory_selection_report.parquet")
                theory_contract = manifest.get("theory_selection", {})
                if theory_contract.get("theory_sidecar", False):
                    required_sidecars.append("theory_records.lmdb")
            else:
                raise ValueError(
                    f"Unsupported historical HarmoSpec schema: "
                    f"{schema_version!r}")
            missing = [name for name in required_sidecars
                       if not (args.dataset / name).is_file()]
            if missing:
                raise FileNotFoundError(f"Missing v3 release artifacts: {missing}")
            verify_checksums(args.dataset)
    summaries, molecule_sets, scaffold_sets = {}, {}, {}
    for split in ("train", "val", "test"):
        (summaries[split], molecule_sets[split], scaffold_sets[split]) = (
            validate_split(args.dataset / f"{split}.lmdb"))
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = molecule_sets[left] & molecule_sets[right]
        if overlap:
            raise ValueError(f"Molecule leakage between {left}/{right}: {len(overlap)}")
        scaffold_overlap = scaffold_sets[left] & scaffold_sets[right]
        if scaffold_overlap:
            raise ValueError(
                f"Scaffold leakage between {left}/{right}: "
                f"{len(scaffold_overlap)}")
    if is_v3_release:
        validate_v3_target_uniqueness(args.dataset)
        if schema_version == "harmospec-v3.0":
            validate_v3_theory_relations(args.dataset, manifest)
    print(json.dumps({"splits": summaries,
                      "total_records": sum(x["records"] for x in summaries.values()),
                      "total_molecules": sum(x["molecules"] for x in summaries.values())},
                     indent=2))


if __name__ == "__main__":
    main()
