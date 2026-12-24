#!/usr/bin/env python3
"""Build the QC-qualified HarmoSpec matched LMDB from canonical raw records."""

import argparse
import os
import pickle
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from tqdm import tqdm


GRID = np.linspace(400.0, 4000.0, 1024)
THEORY_KEYS = (
    "atomic_numbers", "coordinates", "atomic_masses", "hessian",
    "dipole_derivative", "polarizability_derivative",
    "polarizability_derivative_6", "mode_id", "mode_frequency_raw",
    "mode_frequency", "mode_displacements", "mode_displacements_normalized",
    "mode_ir_intensity", "mode_raman_activity", "ir", "raman", "smiles",
    "kekule_smiles",
)
EXPERIMENT_KEYS = (
    "experimental_id", "image_hash", "raw_x_units", "raw_y_units", "phase",
    "condition", "spectrometer", "resolution", "data_processing", "raw_points",
    "grid_coverage", "trace_confidence", "image_shape", "qc_flags",
    "preprocessing_version", "sg_window", "sg_order", "baseline_method",
    "crop_shape", "dynamic_range", "edge_amplitude", "left_edge_excursion",
    "right_edge_excursion", "peak_count", "active_block_count",
    "observed_fraction", "large_jump_fraction", "flat_fraction",
    "ai_read_pass", "signal_pass", "metadata_source", "metadata_version",
    "physical_state_canonical", "preparation_canonical", "matrix_canonical",
    "instrument_family", "resolution_cm1", "resolution_bin", "processing_origin",
    "laser_wavelength_nm", "laser_bin",
    # HarmoSpec metadata-v2 semantic schema.
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1", "measurement_mode", "instrument_architecture",
    "coupled_technique", "instrument_model_canonical", "collection",
    "signal_origin", "sampling_interval_high_cm1",
    "sampling_interval_low_cm1", "sampling_boundary_cm1",
    "sampling_interval_raw", "raman_setting_raw", "processing_flags",
    "apodization_type", "metadata_availability", "metadata_inferred",
    "phase_raw", "condition_raw", "spectrometer_raw", "resolution_raw",
    "data_processing_raw", "collection_raw", "instrument_parameters_raw",
    "concentration_value", "concentration_unit", "temperature_k",
    "pressure_mmhg", "flow_rate_l_min",
)
HARD_SIGNAL_FLAGS = {
    "low_trace_coverage", "trace_too_flat", "low_trace_confidence",
    "low_grid_coverage", "low_dynamic_range", "right_edge_discontinuity",
}
RDLogger.DisableLog("rdApp.*")


def canonical_inchi(record):
    if record.get("inchi"):
        return record["inchi"]
    value = record.get("smiles") or record.get("kekule_smiles")
    try:
        molecule = Chem.MolFromSmiles(value) if value else None
        return Chem.MolToInchi(molecule) if molecule is not None else None
    except Exception:
        return None


def open_read(path):
    return lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                     readahead=False, max_readers=4)


def length(transaction):
    value = transaction.get(b"length")
    return pickle.loads(value) if value is not None else transaction.stat()["entries"]


def theory_index(path):
    env = open_read(path)
    index = {}
    with env.begin() as txn:
        for record_index in tqdm(range(length(txn)), desc="Index matched DFT"):
            record = pickle.loads(txn.get(str(record_index).encode("ascii")))
            inchi = canonical_inchi(record)
            if inchi and record.get("source"):
                index.setdefault((record["source"], inchi), record_index)
    return env, index


def experimental_records(raw_dir):
    nist = pd.read_parquet(raw_dir / "nist_exp.parquet")
    for record in nist.to_dict("records"):
        yield record
    env = open_read(raw_dir / "sdbs_exp.lmdb")
    try:
        with env.begin() as txn:
            for index in range(length(txn)):
                yield pickle.loads(txn.get(str(index).encode("ascii")))
    finally:
        env.close()


def qualifies(record):
    if not bool(record.get("ai_read_pass", False)):
        return False
    if record.get("source") != "nist":
        return bool(record.get("signal_pass", False))
    # Sparse structured NIST spectra can be physically legitimate, especially
    # for gas-phase/simple molecules. Keep sparse_ir as a warning only.
    raw_flags = record.get("qc_flags")
    if raw_flags is None or (isinstance(raw_flags, float) and np.isnan(raw_flags)):
        raw_flags = []
    flags = set(raw_flags)
    return not bool(flags & HARD_SIGNAL_FLAGS)


def normalized_mass(values, mask):
    values = np.maximum(np.nan_to_num(np.asarray(values, dtype=np.float64)), 0.0)
    values *= mask
    total = values.sum()
    return values / total if total else values


def similarity(theory, experiment, mask):
    valid = np.asarray(mask, dtype=bool)
    left = np.nan_to_num(np.asarray(theory, dtype=np.float64))
    right = np.nan_to_num(np.asarray(experiment, dtype=np.float64))
    denominator = np.linalg.norm(left[valid]) * np.linalg.norm(right[valid])
    cosine = float(np.dot(left[valid], right[valid]) / denominator) if denominator else np.nan
    p, q = normalized_mass(left, valid), normalized_mass(right, valid)
    w1 = float(np.abs(np.cumsum(p) - np.cumsum(q)).sum() * (GRID[1] - GRID[0]))
    return cosine, w1


def merge_record(theory, experiment):
    modality = experiment.get("modality") or experiment.get("spec_type")
    spectrum = np.asarray(experiment["spectrum"], dtype=np.float32)
    mask = np.asarray(experiment.get("mask", np.isfinite(spectrum)), dtype=bool)
    score, w1 = similarity(theory[modality], spectrum, mask)
    output = {key: theory[key] for key in THEORY_KEYS if key in theory}
    output.update({key: experiment[key] for key in EXPERIMENT_KEYS
                   if key in experiment and experiment[key] is not None})
    output.update({
        "source": experiment["source"],
        "file_id": experiment.get("file_id"),
        "modality": modality,
        "exp_spectrum": spectrum,
        "mask": mask,
        "score": score,
        "dft_wasserstein_cm1": w1,
        "harmospec_version": "2.0",
    })
    output[f"exp_{modality}"] = spectrum
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/expspec/raw_v7"))
    parser.add_argument("--theory-lmdb", type=Path,
                        default=Path("datasets/expspec/staging/records.lmdb"))
    parser.add_argument("--output", type=Path,
                        default=Path("datasets/harmospec-v2/matched.lmdb"))
    args = parser.parse_args()
    temporary = Path(str(args.output) + ".incomplete")
    if args.output.exists() or temporary.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output} or {temporary}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    theory_env, index = theory_index(args.theory_lmdb)
    output_env = lmdb.open(str(temporary), subdir=False, map_size=int(1e12),
                           meminit=False, map_async=True)
    report, written = [], 0
    try:
        with theory_env.begin() as theory_txn, output_env.begin(write=True) as output_txn:
            for experiment in tqdm(experimental_records(args.raw_dir), total=60958,
                                   desc="Build HarmoSpec"):
                if not qualifies(experiment):
                    continue
                key = (experiment.get("source"), experiment.get("inchi"))
                if key not in index:
                    continue
                theory = pickle.loads(theory_txn.get(str(index[key]).encode("ascii")))
                modality = experiment.get("modality") or experiment.get("spec_type")
                if modality not in {"ir", "raman"}:
                    continue
                record = merge_record(theory, experiment)
                output_txn.put(str(written).encode("ascii"), pickle.dumps(
                    record, protocol=pickle.HIGHEST_PROTOCOL))
                report.append({key: record.get(key) for key in (
                    "experimental_id", "source", "modality", "score",
                    "dft_wasserstein_cm1", "signal_pass", "qc_flags")})
                written += 1
            output_txn.put(b"length", pickle.dumps(written))
        output_env.sync()
    finally:
        output_env.close()
        theory_env.close()
    os.replace(temporary, args.output)
    temporary_lock = Path(str(temporary) + "-lock")
    if temporary_lock.exists():
        temporary_lock.unlink()
    frame = pd.DataFrame(report)
    frame.to_csv(args.output.parent / "quality_report.csv", index=False)
    print(frame.groupby(["source", "modality"])[
        ["score", "dft_wasserstein_cm1"]].agg(["count", "mean", "median"]).round(4))
    print(f"Wrote {written} records to {args.output}")


if __name__ == "__main__":
    main()
