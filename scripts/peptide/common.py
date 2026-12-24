"""Shared peptide Raman sample construction for evaluation and fine-tuning."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from torch_geometric.data import Data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pred_spectrum import get_raman_intensity, lorenz_broadening
from utils.functions import smile2graph
from utils.g16_vibration import parse_g16_frequency_log


DEFAULT_G16_DIRS = (
    PROJECT_ROOT / "datasets/peptide-dft-supplement/g16_logs",
    PROJECT_ROOT / "datasets/gaussian/harmo_pep/harmo_pep_log",
    PROJECT_ROOT / "datasets/gaussian/peptide/peptide_log",
)


def gaussian_log_directories(args):
    """Return ordered Gaussian-log roots, preserving the legacy CLI API."""
    directories = getattr(args, "g16_dirs", None)
    if directories is None:
        directories = getattr(args, "g16_dir", None)
    if directories is None:
        directories = DEFAULT_G16_DIRS
    elif isinstance(directories, (str, Path)):
        directories = (directories,)
    directories = tuple(Path(path) for path in directories)
    if not directories:
        raise ValueError("At least one Gaussian log directory is required")
    return directories


def add_gaussian_log_arguments(parser):
    parser.add_argument(
        "--g16-dir", dest="g16_dirs", action="append", default=None,
        help=("Gaussian frequency-log directory. Repeat this option to add "
              "fallback roots. By default curated retry logs are checked "
              "first, followed by harmo_pep and the legacy collection."),
    )
    return parser


def metadata_payload(schema):
    """Build the fixed 785-nm powder metadata used by the peptide pilot."""
    payload = {field: "unknown" for field in schema["categorical_fields"]}
    payload.update({field: math.nan for field in schema["continuous_fields"]})
    payload.update({
        "sample_phase": "solid",
        "preparation": "powder",
        "matrix_high": "none",
        "matrix_low": "none",
        "laser_wavelength_nm": 785.0,
        "processing_flags": {
            field: False for field in schema["processing_flags"]},
    })
    observed = {
        "sample_phase", "preparation", "matrix_high", "matrix_low",
        "laser_wavelength_nm",
    }
    semantic = schema["categorical_fields"] + schema["continuous_fields"]
    payload["metadata_availability"] = {
        field: field in observed for field in semantic}
    payload["metadata_availability"]["processing_flags"] = False
    payload["metadata_inferred"] = {field: False for field in semantic}
    payload["metadata_inferred"]["processing_flags"] = False
    return payload


def sequence_smiles(sequence):
    molecule = Chem.MolFromSequence(sequence)
    if molecule is None:
        raise ValueError(f"RDKit MolFromSequence failed for {sequence}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _fingerprints(rows):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048)
    fingerprints = []
    for row in rows:
        molecule = Chem.MolFromSequence(row["sequence"])
        if molecule is None:
            raise ValueError(f"Could not parse peptide {row['sequence']!r}")
        fingerprints.append(generator.GetFingerprint(molecule))
    return fingerprints


def _split_groups(rows):
    controls = np.asarray([
        index for index, row in enumerate(rows)
        if row["sample_class"] == "amino_acid_control"], dtype=np.int64)
    peptides = np.asarray([
        index for index, row in enumerate(rows)
        if row["sample_class"] == "peptide"], dtype=np.int64)
    if not len(controls):
        raise ValueError("No usable amino-acid control spectra were found")
    if not len(peptides):
        raise ValueError("No usable peptide spectra were found")
    return controls, peptides


def _nearest_train(rows, fingerprints, train, heldout):
    neighbors = {}
    for index in heldout:
        nearest_train = max(
            train,
            key=lambda other: DataStructs.TanimotoSimilarity(
                fingerprints[index], fingerprints[other]))
        neighbors[int(index)] = {
            "nearest_train_sequence": rows[nearest_train]["sequence"],
            "max_train_tanimoto": DataStructs.TanimotoSimilarity(
                fingerprints[index], fingerprints[nearest_train]),
        }
    return neighbors


def structure_aware_split(rows, shots, seed):
    """Train on all valid controls plus structurally diverse peptide shots."""
    controls, peptides = _split_groups(rows)
    if not 0 < shots < len(peptides):
        raise ValueError(
            f"--shots must be in [1, {len(peptides) - 1}] for the "
            f"{len(peptides)} usable peptide spectra")
    fingerprints = _fingerprints(rows)
    rng = np.random.default_rng(seed)
    tie_rank = {
        int(index): rank for rank, index in enumerate(rng.permutation(peptides))}
    selected = []
    covered_residues = set(
        "".join(rows[index]["sequence"] for index in controls))
    reference = list(controls)
    while len(selected) < shots:
        choices = []
        for index in peptides:
            index = int(index)
            if index in selected:
                continue
            residues = set(rows[index]["sequence"])
            new_residues = len(residues - covered_residues)
            max_similarity = max(
                DataStructs.TanimotoSimilarity(
                    fingerprints[index], fingerprints[other])
                for other in reference)
            choices.append((
                new_residues, -max_similarity, -tie_rank[index], index))
        _, _, _, chosen = max(choices)
        selected.append(chosen)
        reference.append(chosen)
        covered_residues.update(rows[chosen]["sequence"])

    train = np.asarray([*controls.tolist(), *selected], dtype=np.int64)
    selected_set = set(selected)
    heldout = np.asarray([
        int(index) for index in peptides if int(index) not in selected_set],
        dtype=np.int64)
    all_residues = set("".join(row["sequence"] for row in rows))
    train_residues = set("".join(rows[index]["sequence"] for index in train))
    if not all_residues.issubset(train_residues):
        raise ValueError(
            "Peptide support selection left unseen residues: "
            f"{sorted(all_residues - train_residues)}")
    return train, heldout, _nearest_train(
        rows, fingerprints, train, heldout)


def make_split(rows, shots, strategy, seed):
    if strategy == "structure":
        return structure_aware_split(rows, shots, seed)
    controls, peptides = _split_groups(rows)
    if not 0 < shots < len(peptides):
        raise ValueError(
            f"--shots must be in [1, {len(peptides) - 1}] for the "
            f"{len(peptides)} usable peptide spectra")
    rng = np.random.default_rng(seed)
    peptide_train = np.sort(rng.choice(peptides, shots, replace=False))
    peptide_train_set = set(peptide_train.tolist())
    train = np.asarray([*controls.tolist(), *peptide_train.tolist()])
    heldout = np.asarray([
        int(index) for index in peptides
        if int(index) not in peptide_train_set])
    return train, heldout, _nearest_train(
        rows, _fingerprints(rows), train, heldout)


def build_sample(sequence, dft_raman, experiment, mask, payload, index):
    smiles = sequence_smiles(sequence)
    node, edge_index, edge = smile2graph(smiles)
    atomic_numbers = node[:, :54].argmax(dim=-1).long() + 1
    return Data(
        x=node,
        edge_index=edge_index,
        edge_attr=edge,
        graph_atomic_numbers=atomic_numbers,
        ir=torch.zeros(1, len(dft_raman), dtype=torch.float32),
        raman=torch.as_tensor(dft_raman, dtype=torch.float32).unsqueeze(0),
        exp_raman=torch.as_tensor(experiment, dtype=torch.float32).unsqueeze(0),
        mask=torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0),
        modality=torch.tensor(1, dtype=torch.long),
        sample_index=torch.tensor(index, dtype=torch.long),
        metadata_record=payload,
    ), smiles


def prepare_samples(args):
    """Load selected peptide spectra and match them to Gaussian logs."""
    peptide_dir = Path(args.peptide_dir)
    g16_dirs = gaussian_log_directories(args)
    manifest = pd.read_csv(peptide_dir / "manifest_selected.csv")
    with np.load(peptide_dir / "spectra_selected.npz") as payload:
        grid = payload["grid"].astype(np.float32)
        spectra = payload["spectra"].astype(np.float32)
        masks = payload["masks"].astype(bool)
        sample_ids = payload["sample_ids"].astype(str)
        sequences = payload["sequences"].astype(str)
    if not np.array_equal(sample_ids, manifest["sample_id"].astype(str).to_numpy()):
        raise ValueError("manifest_selected.csv and spectra_selected.npz are misaligned")

    schema = json.loads(
        (Path(args.metadata_dir) / "metadata_schema.json").read_text())
    scientific_metadata = metadata_payload(schema)
    samples, rows, coverage = [], [], []
    for index, (sample_id, sequence) in enumerate(zip(sample_ids, sequences)):
        sample_class = str(manifest.iloc[index]["sample_class"])
        if args.sample_class != "all" and sample_class != args.sample_class:
            continue
        log_stem = "-".join(sequence)
        # Gaussian retries are deliberately kept instead of overwriting a
        # failed first attempt.  Prefer the canonical log when both parse,
        # then try deterministic retry suffixes in every configured root.
        log_names = (f"{log_stem}.log", f"{log_stem}_retry.log")
        candidates = [
            directory / log_name
            for directory in g16_dirs
            for log_name in log_names
        ]
        log_path = None
        status, error = "missing", ""
        parse_errors = []
        for candidate in candidates:
            if not candidate.exists():
                continue
            try:
                vibration = parse_g16_frequency_log(candidate)
                frequency = torch.as_tensor(vibration["mode_frequency"])
                activity = torch.as_tensor(vibration["mode_raman_activity"])
                valid = (torch.isfinite(frequency) & torch.isfinite(activity)
                         & frequency.gt(0))
                if not valid.any():
                    raise ValueError("no positive finite vibrational modes")
                log_path = candidate
                intensity = get_raman_intensity(
                    frequency[valid], activity[valid],
                    init_wl=args.theory_wavelength_nm)
                theory = lorenz_broadening(
                    frequency[valid], intensity, torch.as_tensor(grid),
                    sigma=args.raman_fwhm).numpy().astype(np.float32)
                theory /= max(float(theory.max()), 1e-8)
                sample, smiles = build_sample(
                    sequence, theory, spectra[index], masks[index],
                    scientific_metadata, index)
                samples.append(sample)
                rows.append({
                    "sample_index": index,
                    "sample_id": sample_id,
                    "sequence": sequence,
                    "sequence_length": len(sequence),
                    "sample_class": sample_class,
                    "smiles": smiles,
                    "g16_log": str(log_path),
                    "g16_source": log_path.parent.name,
                    "num_atoms_g16": len(vibration["atomic_numbers"]),
                    "num_heavy_atoms_graph": int(
                        sample.graph_atomic_numbers.gt(1).sum()),
                    "num_modes": int(valid.sum()),
                    "num_imaginary_modes": int(
                        (vibration["mode_frequency_raw"] < 0).sum()),
                    "dft_raman": theory,
                    "experiment": spectra[index],
                    "mask": masks[index],
                })
                status = "usable"
                break
            except Exception as exc:
                parse_errors.append(
                    f"{candidate}: {type(exc).__name__}: {exc}")
        if log_path is None and parse_errors:
            status, error = "failed", " | ".join(parse_errors)
        coverage.append({
            "sample_id": sample_id, "sequence": sequence,
            "sample_class": sample_class,
            "g16_log": str(log_path) if log_path is not None else "",
            "g16_candidates": " | ".join(str(path) for path in candidates),
            "status": status, "error": error,
        })
    return grid, samples, rows, pd.DataFrame(coverage)
