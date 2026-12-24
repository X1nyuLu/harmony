#!/usr/bin/env python3
"""Build publication-ready HarmoSpec-v3 from preprocessed experiments.

The builder deliberately performs filtering and deduplication before a fresh
scaffold split.  Main split records contain only training-time fields; raw
provenance, detailed QC, duplicate membership, and optional mode-level theory
are stored once in sidecars.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm


SCHEMA_VERSION = "harmospec-v3.0"
METADATA_VERSION = "harmospec-metadata-v3"
BUILD_VERSION = "3.0.0"
GRID = np.linspace(400.0, 4000.0, 1024, dtype=np.float32)
SPLIT_NAMES = ("train", "val", "test")
SPLIT_FRACTIONS = (0.8, 0.1, 0.1)
CORE_METADATA = (
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1",
)
MAIN_METADATA = CORE_METADATA + ("laser_wavelength_nm",)
HARD_SIGNAL_FLAGS = {
    "low_trace_coverage", "trace_too_flat", "low_trace_confidence",
    "low_grid_coverage", "low_dynamic_range", "right_edge_discontinuity",
}
THEORY_SIDECAR_KEYS = (
    "atomic_numbers", "atomic_masses", "coordinates", "mode_id",
    "mode_frequency", "mode_ir_intensity", "mode_raman_activity",
    "mode_displacements_normalized", "ir", "raman",
)
PROVENANCE_KEYS = (
    "experimental_id", "source", "source_record_id", "file_id", "image_hash", "phase_raw",
    "condition_raw", "spectrometer_raw", "resolution_raw",
    "data_processing_raw", "collection_raw", "instrument_parameters_raw",
    "raw_x_units", "raw_y_units", "raw_points", "raman_setting_raw",
    "signal_origin", "collection", "instrument_architecture",
    "coupled_technique", "resolution_cm1", "sampling_interval_high_cm1",
    "sampling_interval_low_cm1", "sampling_boundary_cm1",
    "measurement_mode", "processing_flags", "apodization_type",
)
CATEGORICAL_VOCABS = {
    "sample_phase": ["unknown", "gas", "liquid", "solid"],
    "preparation": [
        "unknown", "neat", "gas_cell", "film", "powder", "kbr_disc",
        "ki_disc", "nujol_mull", "split_mull", "solution_cell",
    ],
    "matrix_high": [
        "unknown", "none", "kbr", "ki", "nujol", "fluorolube", "ccl4",
        "cs2", "water", "organic_solvent", "n2", "other",
    ],
    "matrix_low": [
        "unknown", "none", "kbr", "ki", "nujol", "fluorolube", "ccl4",
        "cs2", "water", "organic_solvent", "n2", "other",
    ],
}
CONTINUOUS_FIELDS = ("matrix_boundary_cm1", "laser_wavelength_nm")
RDLogger.DisableLog("rdApp.*")


def _open_lmdb(path):
    return lmdb.open(
        str(path), subdir=False, readonly=True, lock=False, readahead=False,
        max_readers=4,
    )


def _lmdb_length(transaction):
    raw = transaction.get(b"length")
    if raw is None:
        raise KeyError("LMDB has no length key")
    return int(pickle.loads(raw))


def _iter_lmdb(path):
    env = _open_lmdb(path)
    try:
        with env.begin() as transaction:
            for index in range(_lmdb_length(transaction)):
                payload = transaction.get(str(index).encode("ascii"))
                if payload is None:
                    raise KeyError(f"{path}: missing record {index}")
                yield pickle.loads(payload)
    finally:
        env.close()


def _experimental_records(raw_dir):
    nist_path = raw_dir / "nist_exp.parquet"
    if nist_path.exists():
        yield from pd.read_parquet(nist_path).to_dict("records")
    sdbs_path = raw_dir / "sdbs_exp.lmdb"
    if sdbs_path.exists():
        yield from _iter_lmdb(sdbs_path)


def _molecule_from_record(record):
    inchi = record.get("inchi")
    molecule = Chem.MolFromInchi(str(inchi)) if inchi else None
    if molecule is None:
        value = (record.get("canonical_smiles") or record.get("smiles")
                 or record.get("kekule_smiles"))
        molecule = Chem.MolFromSmiles(str(value)) if value else None
    return molecule


def _identity(record):
    molecule = _molecule_from_record(record)
    if molecule is None:
        raise ValueError("invalid_molecule")
    fragments = Chem.GetMolFrags(molecule)
    if len(fragments) != 1:
        raise ValueError("multi_component")
    canonical = Chem.MolToSmiles(
        molecule, canonical=True, isomericSmiles=True)
    inchi = Chem.MolToInchi(molecule)
    inchi_key = Chem.InchiToInchiKey(inchi)
    charge = int(sum(atom.GetFormalCharge() for atom in molecule.GetAtoms()))
    explicit = Chem.AddHs(Chem.Mol(molecule))
    composition = tuple(sorted(Counter(
        atom.GetAtomicNum() for atom in explicit.GetAtoms()).items()))
    return molecule, canonical, inchi, inchi_key, charge, composition


def _theory_id(record):
    """Return a stable content identifier for one theoretical calculation."""
    digest = hashlib.sha256()
    try:
        _, canonical, inchi, _, charge, composition = _identity(record)
    except ValueError:
        canonical = inchi = "invalid"
        charge, composition = 0, ()
    for value in (canonical, inchi, charge, composition):
        digest.update(repr(value).encode("utf-8"))
        digest.update(b"\0")
    for field in THEORY_SIDECAR_KEYS:
        value = record.get(field)
        if value is None:
            digest.update(f"{field}:missing".encode("utf-8"))
            continue
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(field.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _theory_index(path):
    env = _open_lmdb(path)
    index = defaultdict(list)
    with env.begin() as transaction:
        count = _lmdb_length(transaction)
        for record_index in tqdm(range(count), desc="Index theory"):
            record = pickle.loads(transaction.get(
                str(record_index).encode("ascii")))
            try:
                _, canonical, inchi, _, _, _ = _identity(record)
            except ValueError:
                continue
            source = str(record.get("source", ""))
            index[inchi].append({
                "index": record_index,
                "theory_id": _theory_id(record),
                "canonical_smiles": canonical,
                "source": source,
                "source_record_id": str(
                    record.get("source_record_id")
                    or record.get("file_id") or ""),
                "modality": str(record.get("modality") or ""),
            })
    for candidates in index.values():
        candidates.sort(key=lambda item: (item["theory_id"], item["index"]))
    return env, dict(index)


def _harmonic_spectrum(theory, modality):
    spectrum = np.asarray(theory.get(modality), dtype=np.float32).reshape(-1)
    if spectrum.shape != (1024,) or not np.isfinite(spectrum).all():
        raise ValueError("invalid_harmonic_spectrum")
    spectrum = np.maximum(spectrum, 0).astype(np.float32)
    peak = float(spectrum.max())
    if peak <= 0:
        raise ValueError("empty_harmonic_spectrum")
    return spectrum / peak


def _spectrum_cosine(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def _has_unassigned_stereo(molecule):
    return any(label == "?" for _, label in Chem.FindMolChiralCenters(
        molecule, includeUnassigned=True, useLegacyImplementation=False))


def _is_stable_theory(theory):
    """Require a finite harmonic minimum with no imaginary frequencies."""
    frequencies = np.asarray(
        theory.get("mode_frequency", []), dtype=np.float64).reshape(-1)
    return bool(
        frequencies.size
        and np.isfinite(frequencies).all()
        and float(frequencies.min()) >= 0.0
    )


def _select_theory_medoid(identity, candidate_refs, transaction):
    """Select one stable, target-free representative theory calculation.

    Each candidate is represented by both its normalized harmonic IR and Raman
    spectra.  Its medoid score is the mean pairwise cosine similarity to all
    other candidates, averaged across the two modalities.  Maximizing this
    score selects the calculation closest to the centre of the theory-only
    candidate set without inspecting an experimental spectrum or metadata.
    """
    valid_candidates = []
    for reference in candidate_refs:
        theory = pickle.loads(transaction.get(
            str(reference["index"]).encode("ascii")))
        valid, _ = _validate_theory_identity(
            theory, (identity[4], identity[5]))
        if not valid:
            continue
        if not _is_stable_theory(theory):
            continue
        try:
            spectra = {
                modality: _harmonic_spectrum(theory, modality)
                for modality in ("ir", "raman")
            }
        except ValueError:
            continue
        valid_candidates.append({
            **reference,
            "theory": theory,
            "spectra": spectra,
            "identity_ambiguous": reference["canonical_smiles"] != identity[1],
        })
    # Content-identical staging rows are not distinct theory anchors.
    unique = {}
    for candidate in sorted(
            valid_candidates,
            key=lambda item: (item["theory_id"], item["index"])):
        unique.setdefault(candidate["theory_id"], candidate)
    valid_candidates = sorted(
        unique.values(), key=lambda item: (item["theory_id"], item["index"]))
    if not valid_candidates:
        raise ValueError("no_stable_theory_candidate")

    if len(valid_candidates) == 1:
        mean_similarities = [1.0]
    else:
        pairwise = np.eye(len(valid_candidates), dtype=np.float64)
        for right, right_candidate in enumerate(valid_candidates[1:], start=1):
            for left, left_candidate in enumerate(valid_candidates[:right]):
                similarity = float(np.mean([
                    _spectrum_cosine(
                        left_candidate["spectra"][modality],
                        right_candidate["spectra"][modality],
                    )
                    for modality in ("ir", "raman")
                ]))
                pairwise[left, right] = pairwise[right, left] = similarity
        mean_similarities = (
            (pairwise.sum(axis=1) - 1.0) / (len(valid_candidates) - 1)
        ).tolist()

    # A lexical theory-id tie break makes selection reproducible even when
    # several calculations are numerically indistinguishable.
    _, _, selected = min(
        (-score, candidate["theory_id"], candidate)
        for score, candidate in zip(mean_similarities, valid_candidates)
    )
    selected = dict(selected)
    selected["medoid_mean_cosine"] = float(max(mean_similarities))
    selected["match_method"] = "stable_identity_bimodal_theory_medoid"
    selected["identity_ambiguous"] = bool(
        any(candidate["identity_ambiguous"] for candidate in valid_candidates)
        or (_has_unassigned_stereo(identity[0]) and len(valid_candidates) > 1)
    )
    return selected, len(valid_candidates)


def _qualifies(record):
    if not bool(record.get("ai_read_pass", False)):
        return False
    if record.get("source") != "nist":
        return bool(record.get("signal_pass", False))
    flags = _as_list(record.get("qc_flags"))
    return not bool(set(flags) & HARD_SIGNAL_FLAGS)


def _finite_float(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    return parsed if np.isfinite(parsed) else math.nan


def _as_list(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _sidecar_value(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, sort_keys=True, default=str)
    return value


def _rejection_row(record, reason):
    """Keep rejected-record provenance useful without copying raw payloads."""
    return {
        "record_id": str(record.get("experimental_id", "")),
        "source": str(record.get("source", "")),
        "source_record_id": str(
            record.get("source_record_id") or record.get("file_id", "")),
        "modality": str(
            record.get("modality") or record.get("spec_type", "")),
        "reason": str(reason),
    }


def _metadata_maps(record):
    available = record.get("metadata_availability") or {}
    inferred = record.get("metadata_inferred") or {}
    values = {
        "sample_phase": str(record.get("sample_phase") or "unknown").lower(),
        "preparation": str(record.get("preparation") or "unknown").lower(),
        "matrix_high": str(record.get("matrix_high") or "unknown").lower(),
        "matrix_low": str(record.get("matrix_low") or "unknown").lower(),
        "matrix_boundary_cm1": _finite_float(
            record.get("matrix_boundary_cm1")),
        "laser_wavelength_nm": _finite_float(
            record.get("laser_wavelength_nm")),
    }
    availability = {
        field: bool(available.get(field, (
            np.isfinite(values[field]) if isinstance(values[field], float)
            else values[field] != "unknown")))
        for field in MAIN_METADATA
    }
    inference = {field: bool(inferred.get(field, False))
                 for field in MAIN_METADATA}
    return values, availability, inference


def _validate_theory_identity(theory, expected):
    charge, composition = expected
    theory_molecule = _molecule_from_record(theory)
    if theory_molecule is None:
        return False, "invalid_theory_molecule"
    theory_charge = int(sum(
        atom.GetFormalCharge() for atom in theory_molecule.GetAtoms()))
    atomic_numbers = np.asarray(
        theory.get("atomic_numbers", []), dtype=np.int64).reshape(-1)
    theory_composition = tuple(sorted(Counter(atomic_numbers.tolist()).items()))
    if theory_charge != charge:
        return False, "formal_charge_mismatch"
    if theory_composition != composition:
        return False, "atom_composition_mismatch"
    return True, None


def _quality_rank(record):
    return (
        int(bool(record.get("signal_pass", False))),
        _finite_float(record.get("snr_db")) if np.isfinite(
            _finite_float(record.get("snr_db"))) else -1e9,
        _finite_float(record.get("grid_coverage")) if np.isfinite(
            _finite_float(record.get("grid_coverage"))) else -1e9,
        _finite_float(record.get("trace_confidence")) if np.isfinite(
            _finite_float(record.get("trace_confidence"))) else -1e9,
        int(record.get("signal_origin") == "digital_jcamp"),
        str(record.get("experimental_id", "")),
    )


def _compact_record(experiment, theory_candidate, identity,
                    theory_candidate_pool_size):
    _, canonical, _, inchi_key, charge, _ = identity
    modality = str(experiment.get("modality") or experiment.get("spec_type"))
    if modality not in {"ir", "raman"}:
        raise ValueError("invalid_modality")
    if not theory_candidate:
        raise ValueError("no_valid_theory_candidate")
    experimental = np.asarray(
        experiment.get("spectrum"), dtype=np.float32).reshape(-1)
    mask = np.asarray(
        experiment.get("mask", np.isfinite(experimental)), dtype=bool).reshape(-1)
    if experimental.shape != (1024,) or mask.shape != (1024,):
        raise ValueError("invalid_experimental_spectrum")
    mask &= np.isfinite(experimental)
    if mask.sum() < 2:
        raise ValueError("empty_valid_mask")
    experimental = experimental.copy()
    experimental[~mask] = np.nan
    metadata, available, inferred = _metadata_maps(experiment)
    record_id = str(experiment.get("experimental_id"))
    output = {
        "schema_version": SCHEMA_VERSION,
        "metadata_version": METADATA_VERSION,
        "record_id": record_id,
        "experimental_id": record_id,
        "molecule_id": inchi_key,
        "canonical_smiles": canonical,
        "formal_charge": charge,
        "source": str(experiment.get("source")),
        "source_record_id": str(
            experiment.get("source_record_id") or experiment.get("file_id", "")),
        "modality": modality,
        "harmonic_spectrum": theory_candidate["spectra"][modality].astype(
            np.float32),
        "theory_id": theory_candidate["theory_id"],
        "experimental_spectrum": experimental.astype(np.float32),
        "valid_mask": mask,
        **metadata,
        "metadata_available": available,
        "metadata_inferred": inferred,
        "snr_db": _finite_float(experiment.get("snr_db")),
        "grid_coverage": float(mask.mean()),
        "baseline_method": str(
            experiment.get("baseline_method") or "unknown"),
        "baseline_strength": _finite_float(
            experiment.get("baseline_strength")),
        "replicate_count": 1,
        "_quality_rank": _quality_rank(experiment),
        "_experiment": experiment,
        "_theory": theory_candidate["theory"],
        "_theory_candidate": theory_candidate,
        "_theory_candidate_pool_size": int(theory_candidate_pool_size),
    }
    return output


def _dedup_key(record):
    status = tuple(
        (field, bool(record["metadata_available"].get(field, False)),
         bool(record["metadata_inferred"].get(field, False)))
        for field in MAIN_METADATA)
    boundary = record["matrix_boundary_cm1"]
    boundary = round(float(boundary), 3) if np.isfinite(boundary) else None
    laser = record["laser_wavelength_nm"]
    laser = round(float(laser), 3) if np.isfinite(laser) else None
    return (
        record["molecule_id"], record["modality"], record["sample_phase"],
        record["preparation"], record["matrix_high"], record["matrix_low"],
        boundary, laser, status,
    )


def _signal_similarity(left, right, min_overlap_points=512,
                       min_overlap_fraction=0.98):
    mask = left["valid_mask"] & right["valid_mask"]
    overlap_points = int(mask.sum())
    smaller_coverage = min(
        int(left["valid_mask"].sum()), int(right["valid_mask"].sum()))
    overlap_fraction = (
        overlap_points / smaller_coverage if smaller_coverage else 0.0)
    if (overlap_points < min_overlap_points
            or overlap_fraction < min_overlap_fraction):
        return None
    x = left["experimental_spectrum"][mask].astype(np.float64)
    y = right["experimental_spectrum"][mask].astype(np.float64)
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    cosine = float(np.dot(x, y) / denominator) if denominator else 0.0
    rmse = float(np.sqrt(np.mean((x - y) ** 2))) if len(x) else np.inf
    return cosine, rmse, overlap_points, overlap_fraction


def _target_digest(record):
    """Fingerprint the complete observed target, including its valid range."""
    mask = np.asarray(record["valid_mask"], dtype=bool)
    spectrum = np.asarray(record["experimental_spectrum"], dtype=np.float32)
    digest = hashlib.sha256()
    digest.update(np.packbits(mask).tobytes())
    digest.update(spectrum[mask].tobytes())
    return record["modality"], digest.hexdigest()


def _remove_cross_molecule_target_conflicts(records):
    """Reject exact target copies assigned to different molecules.

    These are source-data association conflicts rather than legitimate
    replicates.  Retaining any member would require guessing which molecule
    owns the spectrum, so the complete conflicting group is removed.
    """
    groups = defaultdict(list)
    for record in records:
        groups[_target_digest(record)].append(record)
    conflicts = {
        key for key, group in groups.items()
        if len({record["molecule_id"] for record in group}) > 1
    }
    clean = [record for record in records
             if _target_digest(record) not in conflicts]
    removed = [record for key in conflicts for record in groups[key]]
    rows = []
    for key in sorted(conflicts):
        group = groups[key]
        group_id = key[1]
        molecule_ids = sorted({record["molecule_id"] for record in group})
        record_ids = sorted(record["record_id"] for record in group)
        for record in group:
            rows.append({
                "record_id": record["record_id"],
                "source": record["source"],
                "source_record_id": record["source_record_id"],
                "modality": record["modality"],
                "reason": "cross_molecule_identical_spectrum",
                "conflict_group_sha256": group_id,
                "conflict_molecule_ids": json.dumps(molecule_ids),
                "conflict_record_ids": json.dumps(record_ids),
            })
    return clean, removed, rows


def _deduplicate(records, cosine_threshold, rmse_threshold):
    groups = defaultdict(list)
    for record in records:
        groups[_dedup_key(record)].append(record)
    kept, rows = [], []
    for group in tqdm(groups.values(), desc="Deduplicate spectra"):
        candidates = sorted(group, key=lambda item: item["_quality_rank"],
                            reverse=True)
        clusters = []
        for candidate in candidates:
            matched = None
            for cluster in clusters:
                similarity = _signal_similarity(cluster[0], candidate)
                if similarity is None:
                    continue
                cosine, rmse, _, _ = similarity
                if cosine >= cosine_threshold and rmse <= rmse_threshold:
                    matched = (cluster, cosine, rmse)
                    break
            if matched is None:
                clusters.append([candidate])
            else:
                matched[0].append(candidate)
        for cluster in clusters:
            representative = cluster[0]
            representative["replicate_count"] = len(cluster)
            ids = [item["record_id"] for item in cluster]
            rows.append({
                "kept_record_id": representative["record_id"],
                "replicate_count": len(cluster),
                "replicate_record_ids": json.dumps(ids),
                "removed_record_ids": json.dumps(ids[1:]),
                "molecule_id": representative["molecule_id"],
                "modality": representative["modality"],
            })
            kept.append(representative)
    kept.sort(key=lambda item: item["record_id"])
    return kept, pd.DataFrame(rows)


def _scaffold(record):
    molecule = Chem.MolFromSmiles(record["canonical_smiles"])
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=molecule, includeChirality=True)
    return scaffold or f"ACYCLIC::{record['canonical_smiles']}"


def _balance_features(record):
    matrix_known = not (
        record["matrix_high"] == "unknown"
        and record["matrix_low"] == "unknown")
    return (
        "total",
        f"modality={record['modality']}",
        f"source={record['source']}",
        f"phase={record['sample_phase']}",
        f"preparation={record['preparation']}",
        f"matrix_known={matrix_known}",
        f"modality_phase={record['modality']}:{record['sample_phase']}",
    )


def _weighted_scaffold_split(records, seed):
    groups = defaultdict(list)
    for record in records:
        groups[_scaffold(record)].append(record)
    global_counts = Counter()
    group_counts = {}
    for scaffold, group in groups.items():
        counts = Counter(feature for record in group
                         for feature in _balance_features(record))
        group_counts[scaffold] = counts
        global_counts.update(counts)
    targets = [
        {feature: count * fraction for feature, count in global_counts.items()}
        for fraction in SPLIT_FRACTIONS
    ]
    rng = random.Random(seed)
    ordered = list(groups)
    rng.shuffle(ordered)
    ordered.sort(key=lambda key: len(groups[key]), reverse=True)
    assigned = [[], [], []]
    counts = [Counter(), Counter(), Counter()]
    weights = {
        "total": 4.0, "modality": 3.0, "source": 1.0, "phase": 2.0,
        "preparation": 1.5, "matrix_known": 1.0,
        "modality_phase": 3.0,
    }

    def feature_weight(feature):
        prefix = feature.split("=", 1)[0]
        return weights.get(prefix, 1.0)

    for scaffold in ordered:
        additions = group_counts[scaffold]
        costs = []
        for split_index in range(3):
            delta = 0.0
            for feature, amount in additions.items():
                current = counts[split_index][feature]
                target = targets[split_index][feature]
                delta += feature_weight(feature) * (
                    (current + amount - target) ** 2
                    - (current - target) ** 2
                ) / max(target, 1.0)
            costs.append(delta)
        destination = min(range(3), key=lambda index: (costs[index], index))
        assigned[destination].extend(groups[scaffold])
        counts[destination].update(additions)
    return {
        name: sorted(split, key=lambda item: item["record_id"])
        for name, split in zip(SPLIT_NAMES, assigned)
    }


def _public_record(record):
    return {key: value for key, value in record.items()
            if not key.startswith("_")}


def _atomic_write_lmdb(records, destination):
    temporary = Path(f"{destination}.incomplete")
    if destination.exists() or temporary.exists():
        raise FileExistsError(
            f"Refusing to overwrite {destination} or {temporary}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(
        str(temporary), subdir=False, map_size=int(1e12), meminit=False,
        map_async=True, lock=True,
    )
    try:
        with env.begin(write=True) as transaction:
            for index, record in enumerate(records):
                transaction.put(
                    str(index).encode("ascii"),
                    pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL),
                )
            transaction.put(b"length", pickle.dumps(len(records)))
        env.sync()
    finally:
        env.close()
    os.replace(temporary, destination)
    for lock_path in (Path(f"{temporary}-lock"), Path(f"{destination}-lock")):
        if lock_path.exists():
            lock_path.unlink()


def _atomic_parquet(frame, destination):
    temporary = destination.with_suffix(destination.suffix + ".incomplete")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, destination)


def _write_metadata_contract(output, train_records):
    vocabulary = {
        field: {category: index for index, category in enumerate(categories)}
        for field, categories in CATEGORICAL_VOCABS.items()
    }
    statistics = {}
    for field in CONTINUOUS_FIELDS:
        values = np.asarray([
            record[field] for record in train_records
            if np.isfinite(record[field])
        ], dtype=np.float64)
        statistics[field] = {
            "count": int(len(values)),
            "mean": float(values.mean()) if len(values) else 0.0,
            "std": float(values.std()) if len(values) and values.std() > 0 else 1.0,
            "min": float(values.min()) if len(values) else None,
            "max": float(values.max()) if len(values) else None,
        }
    schema = {
        "version": METADATA_VERSION,
        "categorical_fields": list(CATEGORICAL_VOCABS),
        "continuous_fields": list(CONTINUOUS_FIELDS),
        "processing_flags": [],
        "field_groups": {
            "core": list(CORE_METADATA),
            "acquisition": ["laser_wavelength_nm"],
            "provenance": [],
        },
        "status_contract": "metadata_available + metadata_inferred",
        "normalization": "train-only z-score; missing continuous values map to zero",
        "unknown_category_index": 0,
    }
    for name, payload in (
        ("metadata_schema.json", schema),
        ("metadata_vocab.json", vocabulary),
        ("metadata_train_stats.json", statistics),
    ):
        (output / name).write_text(json.dumps(payload, indent=2) + "\n")


def _write_record_schema(output):
    """Write the compact, publication-facing split-record contract."""
    fields = {
        "schema_version": {"type": "string", "constant": SCHEMA_VERSION},
        "metadata_version": {"type": "string", "constant": METADATA_VERSION},
        "record_id": {
            "type": "string",
            "description": "unique deduplicated experimental record",
        },
        "experimental_id": {
            "type": "string",
            "description": "stable source-derived experimental identifier",
        },
        "molecule_id": {"type": "string", "description": "standard InChIKey"},
        "canonical_smiles": {"type": "string", "description": "canonical isomeric SMILES"},
        "formal_charge": {"type": "int"},
        "source": {"type": "category", "values": ["nist", "sdbs"]},
        "source_record_id": {"type": "string"},
        "modality": {"type": "category", "values": ["ir", "raman"]},
        "harmonic_spectrum": {"type": "float32", "shape": [1024]},
        "theory_id": {
            "type": "string",
            "description": "content hash of the stable theory-only medoid",
        },
        "experimental_spectrum": {
            "type": "float32", "shape": [1024],
            "missing": "NaN outside valid_mask",
        },
        "valid_mask": {"type": "bool", "shape": [1024]},
        "sample_phase": {"type": "category"},
        "preparation": {"type": "category"},
        "matrix_high": {"type": "category"},
        "matrix_low": {"type": "category"},
        "matrix_boundary_cm1": {"type": "float", "missing": "NaN"},
        "laser_wavelength_nm": {"type": "float", "missing": "NaN"},
        "metadata_available": {
            "type": "dict[str,bool]", "fields": list(MAIN_METADATA)},
        "metadata_inferred": {
            "type": "dict[str,bool]", "fields": list(MAIN_METADATA)},
        "snr_db": {"type": "float"},
        "grid_coverage": {"type": "float", "range": [0.0, 1.0]},
        "baseline_method": {"type": "string"},
        "baseline_strength": {"type": "float", "missing": "NaN"},
        "replicate_count": {"type": "int", "minimum": 1},
    }
    payload = {
        "version": SCHEMA_VERSION,
        "storage": "LMDB with integer ASCII keys and pickled Python dict values",
        "grid": {"min_cm1": 400.0, "max_cm1": 4000.0, "points": 1024},
        "fields": fields,
        "excluded_from_split_records": [
            "raw spectra and text", "detailed provenance", "QC flags",
            "Hessian and tensor derivatives", "mode displacement arrays",
            "raw theory tensors and mode displacement arrays",
        ],
    }
    (output / "record_schema.json").write_text(
        json.dumps(payload, indent=2) + "\n")


def _split_summary(records):
    return {
        "records": len(records),
        "molecules": len({record["molecule_id"] for record in records}),
        "scaffolds": len({_scaffold(record) for record in records}),
        "modalities": dict(Counter(record["modality"] for record in records)),
        "sources": dict(Counter(record["source"] for record in records)),
        "phases": dict(Counter(record["sample_phase"] for record in records)),
    }


def _write_checksums(output):
    rows = []
    for path in sorted(output.iterdir()):
        if (not path.is_file() or path.name == "checksums.sha256"
                or path.name.endswith("-lock")
                or ".incomplete" in path.name):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        rows.append(f"{digest.hexdigest()}  {path.name}")
    (output / "checksums.sha256").write_text("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path,
                        default=Path("datasets/harmospec-raw-v3"))
    parser.add_argument("--theory-lmdb", type=Path,
                        default=Path("datasets/expspec/staging/records.lmdb"))
    parser.add_argument("--output", type=Path,
                        default=Path("datasets/harmospec-v3"))
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--dedup-cosine", type=float, default=0.9999)
    parser.add_argument("--dedup-rmse", type=float, default=0.003)
    parser.add_argument("--no-theory-sidecar", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"{args.output} is not empty")
    args.output.mkdir(parents=True, exist_ok=True)

    theory_env, theory_index = _theory_index(args.theory_lmdb)
    accepted, rejected, provenance, qc_rows = [], [], [], []
    theory_selection_cache = {}
    try:
        with theory_env.begin() as theory_transaction:
            experiments = _experimental_records(args.raw_dir)
            for experiment in tqdm(experiments, desc="Match and compact v3"):
                record_id = str(experiment.get("experimental_id", ""))
                if not _qualifies(experiment):
                    rejected.append(_rejection_row(
                        experiment, "signal_qc_failed"))
                    continue
                try:
                    identity = _identity(experiment)
                except ValueError as error:
                    rejected.append(_rejection_row(experiment, error))
                    continue
                theory_references = theory_index.get(identity[2])
                source = str(experiment.get("source", ""))
                if (not theory_references or not any(
                        reference["source"] == source
                        for reference in theory_references)):
                    rejected.append(_rejection_row(
                        experiment, "no_matched_theory"))
                    continue
                modality = str(
                    experiment.get("modality") or experiment.get("spec_type"))
                if modality not in {"ir", "raman"}:
                    rejected.append(_rejection_row(
                        experiment, "invalid_modality"))
                    continue
                try:
                    selection_key = identity[2]
                    if selection_key not in theory_selection_cache:
                        theory_selection_cache[selection_key] = (
                            _select_theory_medoid(
                                identity, theory_references,
                                theory_transaction))
                    theory_candidate, candidate_pool_size = (
                        theory_selection_cache[selection_key])
                    compact = _compact_record(
                        experiment, theory_candidate, identity,
                        candidate_pool_size)
                except ValueError as error:
                    rejected.append(_rejection_row(experiment, error))
                    continue
                accepted.append(compact)
                provenance.append({
                    "record_id": record_id,
                    **{field: _sidecar_value(experiment.get(field))
                       for field in PROVENANCE_KEYS},
                })
                qc_rows.append({
                    "record_id": record_id,
                    "snr_db": compact["snr_db"],
                    "grid_coverage": compact["grid_coverage"],
                    "baseline_method": compact["baseline_method"],
                    "baseline_strength": compact["baseline_strength"],
                    "trace_confidence": experiment.get("trace_confidence"),
                    "qc_flags": json.dumps(
                        _as_list(experiment.get("qc_flags")), default=str),
                })
    finally:
        theory_env.close()

    conflict_clean, conflict_records, conflict_rows = (
        _remove_cross_molecule_target_conflicts(accepted))
    rejected.extend(conflict_rows)
    deduplicated, dedup_report = _deduplicate(
        conflict_clean, args.dedup_cosine, args.dedup_rmse)
    splits = _weighted_scaffold_split(deduplicated, args.seed)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        left_molecules = {record["molecule_id"] for record in splits[left]}
        right_molecules = {record["molecule_id"] for record in splits[right]}
        left_scaffolds = {_scaffold(record) for record in splits[left]}
        right_scaffolds = {_scaffold(record) for record in splits[right]}
        if left_molecules & right_molecules or left_scaffolds & right_scaffolds:
            raise AssertionError(f"Split leakage between {left} and {right}")

    for name, records in splits.items():
        _atomic_write_lmdb(
            [_public_record(record) for record in sorted(
                records, key=lambda item: item["record_id"])],
            args.output / f"{name}.lmdb",
        )

    theory_records = {}
    selection_rows = []
    for split_name, records in splits.items():
        for record in records:
            candidate = record["_theory_candidate"]
            theory = record["_theory"]
            theory_id = record["theory_id"]
            theory_records.setdefault(theory_id, {
                "schema_version": SCHEMA_VERSION,
                "theory_id": theory_id,
                "molecule_id": record["molecule_id"],
                "canonical_smiles": record["canonical_smiles"],
                "source": str(theory.get("source", "")),
                "source_record_id": str(
                    theory.get("source_record_id")
                    or theory.get("file_id") or ""),
                **{key: theory[key] for key in THEORY_SIDECAR_KEYS
                   if key in theory},
            })
            selection_rows.append({
                "record_id": record["record_id"],
                "experimental_id": record["experimental_id"],
                "molecule_id": record["molecule_id"],
                "modality": record["modality"],
                "theory_id": theory_id,
                "medoid_mean_cosine": candidate["medoid_mean_cosine"],
                "match_method": candidate["match_method"],
                "identity_ambiguous": candidate["identity_ambiguous"],
                "candidate_pool_size": record["_theory_candidate_pool_size"],
                "split": split_name,
            })

    if not args.no_theory_sidecar:
        missing = {
            record["theory_id"]
            for records in splits.values() for record in records
        } - set(theory_records)
        if missing:
            raise AssertionError(
                f"Missing theory sidecar records: {sorted(missing)}")
        _atomic_write_lmdb(
            [theory_records[key] for key in sorted(theory_records)],
            args.output / "theory_records.lmdb",
        )

    _atomic_parquet(
        pd.DataFrame(selection_rows),
        args.output / "theory_selection_report.parquet")
    _atomic_parquet(pd.DataFrame(provenance), args.output / "provenance.parquet")
    _atomic_parquet(pd.DataFrame(qc_rows), args.output / "qc_report.parquet")
    _atomic_parquet(dedup_report, args.output / "dedup_report.parquet")
    _atomic_parquet(pd.DataFrame(rejected), args.output / "rejected_records.parquet")
    _write_metadata_contract(args.output, splits["train"])
    _write_record_schema(args.output)

    manifest = {
        "dataset": "HarmoSpec",
        "version": BUILD_VERSION,
        "schema_version": SCHEMA_VERSION,
        "metadata_schema_version": METADATA_VERSION,
        "source_raw_dir": str(args.raw_dir),
        "source_theory_lmdb": str(args.theory_lmdb),
        "grid": {"min_cm1": 400.0, "max_cm1": 4000.0, "points": 1024},
        "preprocessing": {
            "savgol_window": 9, "savgol_order": 2,
            "baseline": "adaptive Zhang 100 -> 500 -> 1000 -> SG-only",
            "normalization": "single p0.5/p99.5 robust min-max after baseline QC",
            "outside_coverage": "NaN with explicit valid_mask",
        },
        "filtering": {
            "single_component_only": True,
            "theory_identity_validation": True,
            "imaginary_frequency_policy": (
                "exclude theory calculations with any mode_frequency < 0 cm^-1"),
        },
        "deduplication": {
            "cosine_threshold": args.dedup_cosine,
            "rmse_threshold": args.dedup_rmse,
            "minimum_overlap_points": 512,
            "minimum_overlap_fraction_of_smaller_mask": 0.98,
            "representative": "signal_pass, SNR, coverage, trace confidence, digital source",
            "comparison": "each candidate directly against a quality-ranked representative",
            "mask_policy": "different masks may match when their measured regions sufficiently overlap",
            "cross_molecule_exact_targets": "reject every member of the conflicting group",
        },
        "split": {
            "seed": args.seed, "fractions": SPLIT_FRACTIONS,
            "group": "chiral Bemis-Murcko scaffold; canonical-SMILES fallback for acyclic molecules",
            "balancing": "modality/source/phase/preparation/matrix-knownness",
        },
        "counts": {
            "matched_before_target_conflict_filter": len(accepted),
            "cross_molecule_target_conflicts_removed": len(conflict_records),
            "accepted_before_dedup": len(conflict_clean),
            "after_dedup": len(deduplicated),
            "duplicates_removed": len(conflict_clean) - len(deduplicated),
            "rejected": len(rejected),
            "records": len(selection_rows),
            "unique_theories": len(theory_records),
            "records_with_multiple_theory_candidates": sum(
                record["_theory_candidate_pool_size"] > 1
                for record in deduplicated),
        },
        "splits": {name: _split_summary(records)
                   for name, records in splits.items()},
        "theory_rendering": {
            "source": "pre-rendered staging harmonic spectrum",
            "frequency_scaling": 0.965,
            "grid": "400-4000 cm^-1 / 1024 points",
            "note": "line shape and linewidth must match the staging manifest",
        },
        "theory_selection": {
            "selected_per_molecule": 1,
            "selection": (
                "theory-only medoid maximizing mean pairwise cosine averaged "
                "over harmonic IR and Raman"),
            "candidate_pool": "all theory records with the same standard InChI across sources",
            "stability_filter": "all finite mode frequencies and minimum >= 0 cm^-1",
            "modalities": "one calculation selected jointly from its IR and Raman spectra",
            "tie_break": "stable lexical theory_id",
            "record_contract": "one deduplicated experimental spectrum per LMDB record",
            "training_and_evaluation": "the same fixed molecule-level theory medoid",
            "uses_experimental_intensity_for_selection": False,
            "theory_sidecar": not args.no_theory_sidecar,
        },
    }
    (args.output / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    (args.output / "split_manifest.json").write_text(json.dumps({
        "seed": args.seed,
        "splits": manifest["splits"],
    }, indent=2) + "\n")
    _write_checksums(args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
