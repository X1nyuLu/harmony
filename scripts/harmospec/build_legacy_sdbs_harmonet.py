#!/usr/bin/env python3
"""Build a split-preserving legacy-SDBS dataset for HarmoNet fine-tuning.

Old Vib2Mol spectra remain unchanged. Exact image-level metadata comes from
the SDBS provenance sidecar. Harmonic spectra use the direct-force FullML
production cache; missing molecules are generated with the same Stage-A
checkpoints and rendering protocol in a separate, resumable cache.

Run ``audit``, ``generate`` (on a GPU), then ``assemble``. ``assemble`` refuses
to publish a partial training dataset when any harmonic spectrum is missing.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import traceback
from types import SimpleNamespace

import lmdb
import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.harmospec.build_full_ml_dataset import (
    atomic_savez, conformer_args, make_batch_evaluator, make_relaxation_calculator,
    normalize_spectrum, optimize_single_molecule_strict, pipeline_signature,
)
from scripts.harmospec.predict_smiles import DEFAULT_CHECKPOINTS


OLD_SPLITS = {"train": "train", "eval": "val", "test": "test"}
METADATA_FILES = (
    "metadata_schema.json", "metadata_vocab.json", "metadata_train_stats.json",
)
SEMANTIC_FIELDS = (
    "sample_phase", "preparation", "matrix_high", "matrix_low",
    "matrix_boundary_cm1",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_lmdb(path):
    environment = lmdb.open(
        str(path), readonly=True, lock=False, subdir=False, readahead=False,
    )
    try:
        with environment.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            return [
                pickle.loads(transaction.get(str(index).encode()))
                for index in range(length)
            ]
    finally:
        environment.close()


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def canonical(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid legacy SMILES: {smiles!r}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def molecule_key(smiles):
    return hashlib.sha256(smiles.encode()).hexdigest()[:24]


def load_index(args):
    old, provenance, molecules = {}, {}, {}
    split_molecules = {}
    for old_split, new_split in OLD_SPLITS.items():
        legacy_file = args.legacy_root / f"sdbs_{old_split}.lmdb"
        provenance_file = args.provenance_dir / f"{old_split}.jsonl"
        old[new_split] = read_lmdb(legacy_file)
        provenance[new_split] = read_jsonl(provenance_file)
        if len(old[new_split]) != len(provenance[new_split]):
            raise ValueError(f"Legacy/provenance lengths differ: {old_split}")
        if args.limit_records is not None:
            old[new_split] = old[new_split][:args.limit_records]
            provenance[new_split] = provenance[new_split][:args.limit_records]
        split_molecules[new_split] = set()
        for index, (record, sidecar) in enumerate(
            zip(old[new_split], provenance[new_split])
        ):
            identifier = str(record["filename"])
            if sidecar["index"] != index or sidecar["filename"] != identifier:
                raise ValueError(f"Provenance order changed at {old_split}:{index}")
            for modality in ("ir", "raman"):
                if sidecar[modality]["match_status"] != "image_provenance_unique":
                    raise ValueError(f"Missing exact {modality} image for {identifier}")
                spectrum = np.asarray(record[modality])
                if (
                    spectrum.shape != (1024,)
                    or not np.isfinite(spectrum).all()
                    or spectrum.min() < -1e-5
                    or spectrum.max() > 1.00001
                ):
                    raise ValueError(
                        f"Invalid legacy {modality} spectrum at {old_split}:{index}"
                    )
            smiles = canonical(record.get("norm_smiles") or record["smiles"])
            molecules[smiles] = Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()
            split_molecules[new_split].add(smiles)
    return old, provenance, molecules, split_molecules


def source_signature(args, molecules):
    for smiles in molecules:
        path = args.source_cache / f"{molecule_key(smiles)}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            text = str(data["signature"].item())
        signature = json.loads(text)
        if signature.get("force_protocol") != "independent-direct-force-terminal-energy-v1":
            raise ValueError("Source cache is not the direct-force production route")
        if signature.get("grid") != [400.0, 4000.0, 1024]:
            raise ValueError("Source cache uses another spectral grid")
        for name in ("energy", "forces", "Hi", "Hij", "dedipole", "depolar"):
            checkpoint = (ROOT / DEFAULT_CHECKPOINTS[name]).resolve()
            recorded = signature["checkpoints"][name]
            stat = checkpoint.stat()
            if (
                recorded["path"] != str(checkpoint)
                or recorded["size"] != stat.st_size
                or recorded["mtime_ns"] != stat.st_mtime_ns
            ):
                raise ValueError(f"Stage-A checkpoint differs from cache: {name}")
        return text, hashlib.sha256(text.encode()).hexdigest()
    raise FileNotFoundError("No existing direct-force cache to establish protocol")


def load_harmonic(smiles, args, signature_text, signature_hash):
    key = molecule_key(smiles)
    source = args.source_cache / f"{key}.npz"
    delta = args.delta_cache / f"{key}.npz"
    if source.is_file():
        with np.load(source, allow_pickle=False) as data:
            if (
                str(data["signature"].item()) != signature_text
                or str(data["canonical_smiles"].item()) != smiles
                or not bool(data["valid"].item())
            ):
                raise ValueError(f"Incompatible production harmonic cache: {source}")
            spectra = {name: data[name].copy() for name in ("ir", "raman")}
    elif delta.is_file():
        with np.load(delta, allow_pickle=False) as data:
            if (
                str(data["signature_sha256"].item()) != signature_hash
                or str(data["canonical_smiles"].item()) != smiles
            ):
                raise ValueError(f"Incompatible generated harmonic cache: {delta}")
            spectra = {name: data[name].copy() for name in ("ir", "raman")}
    else:
        return None
    for name, spectrum in spectra.items():
        if spectrum.shape != (1024,) or not np.isfinite(spectrum).all():
            raise ValueError(f"Invalid {name} harmonic spectrum for {smiles}")
    return spectra


def gradient_signature(args, direct_signature):
    path = args.gradient_source_cache / "pipeline_signature.json"
    signature = json.loads(path.read_text())
    expected = pipeline_signature(stage_a_args(args.device, "gradient"))
    if signature != expected:
        raise ValueError(f"Gradient cache protocol differs from current models: {path}")
    for field in (
        "pipeline", "grid", "frequency_scale", "ir_fwhm_cm1",
        "raman_fwhm_cm1", "temperature_k", "raman_wavelength_nm",
        "stage_a_graph_cutoff_A", "fmax_eV_A",
    ):
        if signature[field] != direct_signature[field]:
            raise ValueError(f"Direct/gradient protocol mismatch: {field}")
    for task in ("Hi", "Hij", "dedipole", "depolar"):
        if signature["checkpoints"][task] != direct_signature["checkpoints"][task]:
            raise ValueError(f"Direct/gradient tensor checkpoint mismatch: {task}")
    text = json.dumps(signature, sort_keys=True)
    return text, hashlib.sha256(text.encode()).hexdigest()


def load_gradient_harmonic(smiles, args, signature_text, signature_hash):
    key = molecule_key(smiles)
    source = args.gradient_source_cache / f"{key}.npz"
    delta = args.gradient_delta_cache / f"{key}.npz"
    path = source if source.is_file() else delta
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["canonical_smiles"].item()) != smiles:
            raise ValueError(f"Gradient cache molecule mismatch: {path}")
        if path == source:
            valid = (str(data["signature"].item()) == signature_text
                     and bool(data["valid"].item()))
        else:
            valid = str(data["signature_sha256"].item()) == signature_hash
        fmax = float(data["optimization_final_fmax_eV_A"].item())
        converged = bool(data["optimization_converged"].item())
        if not valid or not converged or not np.isfinite(fmax) or fmax > 0.02:
            raise ValueError(f"Gradient cache invalid or unconverged: {path}")
        spectra = {name: data[name].copy() for name in ("ir", "raman")}
    for name, spectrum in spectra.items():
        if spectrum.shape != (1024,) or not np.isfinite(spectrum).all():
            raise ValueError(f"Invalid gradient {name} spectrum for {smiles}")
    return spectra


def direct_failure_path(smiles, args):
    return args.delta_cache / f"{molecule_key(smiles)}.failure.json"


def stage_a_args(device, force_route="direct"):
    if force_route not in {"direct", "gradient"}:
        raise ValueError(f"Unknown force route: {force_route}")
    return SimpleNamespace(
        device=device,
        energy_ckpt=(str(ROOT / DEFAULT_CHECKPOINTS["energy"])
                     if force_route == "direct" else None),
        force_ckpt=(str(ROOT / DEFAULT_CHECKPOINTS["forces"])
                    if force_route == "direct" else None),
        energy_forces_ckpt=(str(ROOT / DEFAULT_CHECKPOINTS["energy_forces"])
                            if force_route == "gradient" else None),
        Hi_ckpt=str(ROOT / DEFAULT_CHECKPOINTS["Hi"]),
        Hij_ckpt=str(ROOT / DEFAULT_CHECKPOINTS["Hij"]),
        dd_ckpt=str(ROOT / DEFAULT_CHECKPOINTS["dedipole"]),
        dp_ckpt=str(ROOT / DEFAULT_CHECKPOINTS["depolar"]),
        seed=624,
        num_conformers=8,
        max_opt_conformers=1,
        etkdg_prune_rms=0.25,
        ff_energy_window=15.0,
        rdkit_max_iters=1000,
        fire_fmax=0.05,
        fire_steps=100,
        fmax=0.02,
        max_steps=300,
        batched_fire_steps=200,
        batched_opt=True,
        opt_batch_size=16,
        allow_unconverged=False,
        soft_mode_rounds=0,
        soft_imag_threshold=50.0,
        soft_mode_amplitude=0.10,
        stage_a_cutoff=5.0,
        scale=0.965,
        ir_fwhm=20.0,
        raman_fwhm=12.0,
        temperature=298.0,
        raman_wavelength=532.0,
    )


class StageAGenerator:
    """Keep the selected force model and tensor models loaded across molecules."""

    def __init__(self, device, signature_text, force_route="direct"):
        import torch
        from scripts.conformers.batched_fire import BatchedFIREOptimizer
        from scripts.conformers.generate import SpectrumPredictor

        self.args = stage_a_args(device, force_route)
        expected = json.dumps(pipeline_signature(self.args), sort_keys=True)
        if expected != signature_text:
            raise ValueError(
                "New Stage-A settings differ from the production harmonic cache"
            )
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; run harmonic generation on a GPU host")
        torch_device = torch.device(device)
        self.worker_args = conformer_args(self.args)
        calculator = make_relaxation_calculator(self.args, torch_device)
        evaluator = make_batch_evaluator(calculator, self.args, torch_device)
        self.optimizer = BatchedFIREOptimizer(
            evaluator=evaluator, device=torch_device,
            fmax=self.args.fmax, max_steps=self.args.batched_fire_steps,
        )
        self.calculator = calculator
        self.predictor = SpectrumPredictor(self.worker_args, torch_device)

    def __call__(self, smiles):
        prepared, optimized, trace = optimize_single_molecule_strict(
            smiles, self.worker_args, self.optimizer, self.calculator, self.args,
        )
        predicted = self.predictor(prepared["numbers"], optimized.positions)
        return {
            "ir": normalize_spectrum(predicted["ir_spectrum"]),
            "raman": normalize_spectrum(predicted["raman_spectrum"]),
            "optimization_final_fmax_eV_A": float(optimized.final_fmax),
            "optimization_converged": bool(optimized.converged),
            "optimization_trace": json.dumps(trace, sort_keys=True),
        }


def cache_manifest(directory, signature_hash, force_route):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    expected = {
        "source_signature_sha256": signature_hash,
        "protocol": f"{force_route}-force FullML Stage A, 400-4000 cm-1, 1024 points",
    }
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Generated cache has another protocol: {path}")
    else:
        try:
            with path.open("x") as destination:
                json.dump(expected, destination, indent=2)
        except FileExistsError:
            if json.loads(path.read_text()) != expected:
                raise ValueError(f"Generated cache has another protocol: {path}")


def generate(args, molecules, signature_text, signature_hash):
    cache_manifest(args.delta_cache, signature_hash, "direct")
    assigned = [
        smiles for index, smiles in enumerate(sorted(molecules))
        if index % args.num_shards == args.shard_index
    ]
    missing = [
        smiles for smiles in assigned
        if not (args.source_cache / f"{molecule_key(smiles)}.npz").is_file()
        and not (args.delta_cache / f"{molecule_key(smiles)}.npz").is_file()
    ]
    skipped_failures = 0
    if args.skip_recorded_failures:
        skipped_failures = sum(direct_failure_path(smiles, args).is_file()
                               for smiles in missing)
        missing = [smiles for smiles in missing
                   if not direct_failure_path(smiles, args).is_file()]
    if args.limit_molecules is not None:
        missing = missing[:args.limit_molecules]
    print(json.dumps({
        "molecules_on_shard": len(assigned),
        "pending_on_shard": len(missing),
        "recorded_failures_skipped": skipped_failures,
        "shard": f"{args.shard_index}/{args.num_shards}",
    }), flush=True)
    if not missing:
        return
    generator = StageAGenerator(args.device, signature_text)
    failures = []
    for index, smiles in enumerate(missing, start=1):
        key = molecule_key(smiles)
        destination = args.delta_cache / f"{key}.npz"
        if destination.exists():
            continue
        try:
            spectra = generator(smiles)
            atomic_savez(
                destination, canonical_smiles=smiles,
                signature_sha256=signature_hash, **spectra,
            )
            print(f"[{index}/{len(missing)}] cached {smiles}", flush=True)
        except Exception as error:
            failure = {
                "canonical_smiles": smiles,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            (args.delta_cache / f"{key}.failure.json").write_text(
                json.dumps(failure, indent=2)
            )
            failures.append(failure)
            print(f"[{index}/{len(missing)}] FAILED {smiles}: {error}", flush=True)
    if failures:
        raise RuntimeError(
            f"{len(failures)} Stage-A failures; inspect *.failure.json and retry"
        )


def generate_gradient(args, molecules, signature_text, signature_hash):
    """Rescue only molecules with a recorded, unresolved direct-force failure."""
    unattempted = [
        smiles for smiles in molecules
        if not (args.source_cache / f"{molecule_key(smiles)}.npz").is_file()
        and not (args.delta_cache / f"{molecule_key(smiles)}.npz").is_file()
        and not direct_failure_path(smiles, args).is_file()
    ]
    if unattempted:
        raise RuntimeError(
            f"{len(unattempted)} molecules have not completed the direct-force "
            "attempt. Finish direct-force generation before gradient rescue."
        )
    cache_manifest(args.gradient_delta_cache, signature_hash, "gradient")
    assigned = [
        smiles for index, smiles in enumerate(sorted(molecules))
        if index % args.num_shards == args.shard_index
        and direct_failure_path(smiles, args).is_file()
        and not (args.source_cache / f"{molecule_key(smiles)}.npz").is_file()
        and not (args.delta_cache / f"{molecule_key(smiles)}.npz").is_file()
    ]
    pending = [
        smiles for smiles in assigned
        if load_gradient_harmonic(smiles, args, signature_text, signature_hash) is None
    ]
    if args.limit_molecules is not None:
        pending = pending[:args.limit_molecules]
    print(json.dumps({
        "direct_failures_on_shard": len(assigned),
        "gradient_pending_on_shard": len(pending),
        "shard": f"{args.shard_index}/{args.num_shards}",
    }), flush=True)
    if not pending:
        return
    generator = StageAGenerator(args.device, signature_text, "gradient")
    failures = []
    for index, smiles in enumerate(pending, start=1):
        key = molecule_key(smiles)
        destination = args.gradient_delta_cache / f"{key}.npz"
        try:
            spectra = generator(smiles)
            atomic_savez(
                destination, canonical_smiles=smiles,
                signature_sha256=signature_hash, **spectra,
            )
            print(f"[{index}/{len(pending)}] gradient cached {smiles}", flush=True)
        except Exception as error:
            failure = {
                "canonical_smiles": smiles,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            (args.gradient_delta_cache / f"{key}.failure.json").write_text(
                json.dumps(failure, indent=2)
            )
            failures.append(failure)
            print(f"[{index}/{len(pending)}] GRADIENT FAILED {smiles}: {error}",
                  flush=True)
    if failures:
        raise RuntimeError(
            f"{len(failures)} gradient rescue failures; inspect *.failure.json"
        )


class LmdbWriter:
    def __init__(self, path):
        self.environment = lmdb.open(str(path), subdir=False, map_size=1 << 34)
        self.count = 0
        self.buffer = []

    def add(self, record):
        self.buffer.append((str(self.count).encode(), pickle.dumps(record)))
        self.count += 1
        if len(self.buffer) >= 256:
            self.flush()

    def flush(self):
        if self.buffer:
            with self.environment.begin(write=True) as transaction:
                for key, value in self.buffer:
                    transaction.put(key, value)
            self.buffer.clear()

    def close(self):
        self.flush()
        with self.environment.begin(write=True) as transaction:
            transaction.put(b"length", pickle.dumps(self.count))
        self.environment.sync()
        self.environment.close()


def training_record(old, sidecar, smiles, harmonic, split, index, modality,
                    heavy, force_source, direct_failure):
    condition = sidecar[modality]
    metadata = condition["selected_metadata"]
    spectrum = np.asarray(old[modality]).copy()
    identifier = f"legacy-sdbs:{split}:{index}:{modality}"
    molecule = Chem.MolFromSmiles(smiles)
    return {
        "schema_version": "harmospec-v3.0",
        "metadata_version": "harmospec-metadata-v3",
        "source": "sdbs",
        "metadata_source": "sdbs",
        "source_record_id": str(old["filename"]),
        "source_image_id": condition["experimental_id"],
        "source_image_code": condition["image_code"],
        "source_image_hash": condition["image_hash"],
        "source_condition": condition["source_condition"],
        "old_vs_scraper_pearson": condition["old_vs_scraper_pearson"],
        "record_id": identifier,
        "experimental_id": identifier,
        "molecule_id": Chem.MolToInchiKey(molecule),
        "canonical_smiles": smiles,
        "legacy_split": split,
        "legacy_record_index": index,
        "legacy_formula": old.get("formula"),
        "legacy_kekule_smiles": old.get("kekule_smiles"),
        "experimental_preprocessing": "vib2mol-v1-sdbs-original",
        "modality": modality,
        "harmonic_spectrum": np.asarray(harmonic[modality], dtype=np.float32),
        "experimental_spectrum": spectrum,
        "valid_mask": np.ones(1024, dtype=bool),
        "grid_coverage": 1.0,
        "full_ml_valid": True,
        "full_ml_molecule_key": molecule_key(smiles),
        "eqv3_force_source": force_source,
        "direct_force_failure": direct_failure,
        "qme14s_heavy_atom_ood": heavy > 14,
        **{field: metadata[field] for field in SEMANTIC_FIELDS},
        "metadata_available": metadata["metadata_available"],
        "metadata_inferred": metadata["metadata_inferred"],
    }


def assemble(args, old, provenance, molecules, signature_text, signature_hash,
             gradient_text, gradient_hash):
    output_dir = args.data_root / args.output_ds
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {output_dir}")
    harmonic = {}
    force_sources = {}
    direct_failures = {}
    missing = []
    for smiles in sorted(molecules):
        spectra = load_harmonic(smiles, args, signature_text, signature_hash)
        force_source = "direct"
        if spectra is None and direct_failure_path(smiles, args).is_file():
            spectra = load_gradient_harmonic(
                smiles, args, gradient_text, gradient_hash,
            )
            if spectra is not None:
                force_source = "gradient_fallback"
                direct_failures[smiles] = json.loads(
                    direct_failure_path(smiles, args).read_text()
                )["error"]
        if spectra is None:
            missing.append(smiles)
        else:
            harmonic[smiles] = spectra
            force_sources[smiles] = force_source
    if missing:
        raise RuntimeError(
            f"Cannot assemble: {len(missing)} harmonic spectra missing. "
            "Finish --stage generate for untouched molecules, then run "
            "--stage generate-gradient for recorded direct-force failures."
        )
    metadata_dir = args.data_root / "harmospec-v3"
    vocabulary = json.loads((metadata_dir / "metadata_vocab.json").read_text())
    staging = Path(tempfile.mkdtemp(
        prefix=f".{args.output_ds}.", dir=args.data_root,
    ))
    counts = {}
    for name in METADATA_FILES:
        shutil.copy2(metadata_dir / name, staging / name)
    try:
        for split in ("train", "val", "test"):
            writer = LmdbWriter(staging / f"{split}.lmdb")
            for index, (record, sidecar) in enumerate(zip(old[split], provenance[split])):
                smiles = canonical(record.get("norm_smiles") or record["smiles"])
                for modality in ("ir", "raman"):
                    item = training_record(
                        record, sidecar, smiles, harmonic[smiles], split, index,
                        modality, molecules[smiles], force_sources[smiles],
                        direct_failures.get(smiles),
                    )
                    for field in ("sample_phase", "preparation", "matrix_high", "matrix_low"):
                        if item[field] not in vocabulary[field]:
                            raise ValueError(f"Metadata value absent from frozen vocabulary: {field}={item[field]}")
                    writer.add(item)
            writer.close()
            counts[split] = {
                "legacy_records": len(old[split]),
                "stage_b_records": writer.count,
                "gradient_fallback_records": sum(
                    force_sources[canonical(row.get("norm_smiles") or row["smiles"])]
                    == "gradient_fallback" for row in old[split]
                ) * 2,
            }
        manifest = {
            "schema": "legacy-sdbs-harmonet-direct-primary-gradient-fallback-v1",
            "status": "smoke_subset" if args.limit_records is not None else "complete",
            "source_spectra": "original Vib2Mol-v1 SDBS LMDB, unchanged 1024-point arrays",
            "source_metadata": "scraper exact image-code provenance",
            "source_harmonic_cache": str(args.source_cache.resolve()),
            "generated_harmonic_cache": str(args.delta_cache.resolve()),
            "gradient_source_harmonic_cache": str(args.gradient_source_cache.resolve()),
            "gradient_generated_harmonic_cache": str(args.gradient_delta_cache.resolve()),
            "stage_a_signature_sha256": signature_hash,
            "gradient_stage_a_signature_sha256": gradient_hash,
            "unique_molecules": len(molecules),
            "force_source_molecules": dict(Counter(force_sources.values())),
            "gradient_fallback_molecules": [
                {"molecule_key": molecule_key(smiles),
                 "canonical_smiles": smiles,
                 "direct_failure": direct_failures[smiles]}
                for smiles in sorted(direct_failures)
            ],
            "heavy_atom_ood_molecules": sum(count > 14 for count in molecules.values()),
            "splits": counts,
            "source_sha256": {
                split: sha256(args.legacy_root / f"sdbs_{old_split}.lmdb")
                for old_split, split in OLD_SPLITS.items()
            },
            "metadata_sidecar_sha256": {
                split: sha256(args.provenance_dir / f"{old_split}.jsonl")
                for old_split, split in OLD_SPLITS.items()
            },
            "split_policy": "exact legacy train/eval/test membership and order; each paired record expands to IR and Raman",
            "force_policy": "strict direct-force primary; only recorded failures may use a converged gradient-force fallback",
            "caveat": (
                "Legacy source splits contain repeated molecules across train/eval/test; "
                "retain for reproduction, not a molecule-disjoint test claim. "
                "Deployment latency for a fallback molecule must include its failed direct attempt."
            ),
        }
        (staging / "build_manifest.json").write_text(json.dumps(manifest, indent=2))
        os.replace(staging, output_dir)
    except Exception:
        print(f"Incomplete staging directory retained for inspection: {staging}")
        raise
    print(json.dumps(manifest, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("audit", "generate", "generate-gradient", "assemble"), required=True)
    parser.add_argument("--legacy-root", type=Path,
                        default=ROOT / "datasets/legacy-sdbs-vib2mol-v1")
    parser.add_argument("--provenance-dir", type=Path,
                        default=ROOT / "datasets/legacy-sdbs-vib2mol-v1/provenance")
    parser.add_argument("--source-cache", type=Path,
                        default=ROOT / "datasets/harmospec-v3-eqv3-fullml-direct-force-test-cache")
    parser.add_argument("--delta-cache", type=Path,
                        default=ROOT / "datasets/harmospec-legacy-sdbs-fullml-v1-cache")
    parser.add_argument("--gradient-source-cache", type=Path,
                        default=ROOT / "datasets/harmospec-v3-eqv3-fullml-cache")
    parser.add_argument("--gradient-delta-cache", type=Path,
                        default=ROOT / "datasets/harmospec-legacy-sdbs-gradient-fallback-v1-cache")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-ds", default="harmospec-legacy-sdbs-fullml-v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit-molecules", type=int, help="GPU smoke test only")
    parser.add_argument("--skip-recorded-failures", action="store_true",
                        help="Direct generation only: leave previous failures for gradient rescue")
    parser.add_argument("--limit-records", type=int,
                        help="Use the first N records of each split for an isolated smoke dataset")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    if args.limit_records is not None:
        if args.limit_records < 1:
            raise ValueError("--limit-records must be positive")
        if args.stage == "assemble" and args.output_ds == "harmospec-legacy-sdbs-fullml-v1":
            raise ValueError("A smoke subset requires a non-production --output-ds")
    old, provenance, molecules, split_molecules = load_index(args)
    signature_text, signature_hash = source_signature(args, molecules)
    if args.stage == "generate":
        generate(args, molecules, signature_text, signature_hash)
        return
    gradient_text, gradient_hash = gradient_signature(
        args, json.loads(signature_text),
    )
    if args.stage == "audit":
        source = delta = failed = gradient_source = gradient_delta = gradient_failed = 0
        for smiles in molecules:
            key = molecule_key(smiles)
            if (args.source_cache / f"{key}.npz").is_file():
                source += 1
            elif (args.delta_cache / f"{key}.npz").is_file():
                delta += 1
            elif (args.delta_cache / f"{key}.failure.json").is_file():
                failed += 1
                if (args.gradient_source_cache / f"{key}.npz").is_file():
                    gradient_source += 1
                elif (args.gradient_delta_cache / f"{key}.npz").is_file():
                    gradient_delta += 1
                elif (args.gradient_delta_cache / f"{key}.failure.json").is_file():
                    gradient_failed += 1
        remaining = len(molecules) - source - delta
        print(json.dumps({
            "legacy_records": {split: len(rows) for split, rows in old.items()},
            "unique_molecules": len(molecules),
            "source_cached_molecules": source,
            "newly_generated_molecules": delta,
            "remaining_molecules": remaining,
            "failed_molecules": failed,
            "unattempted_molecules": remaining - failed,
            "gradient_source_cached_molecules": gradient_source,
            "gradient_newly_generated_molecules": gradient_delta,
            "gradient_failed_molecules": gradient_failed,
            "remaining_after_gradient_fallback": remaining - gradient_source - gradient_delta,
            "heavy_atom_ood_molecules": sum(count > 14 for count in molecules.values()),
            "split_molecule_overlaps": {
                "train_val": len(split_molecules["train"] & split_molecules["val"]),
                "train_test": len(split_molecules["train"] & split_molecules["test"]),
                "val_test": len(split_molecules["val"] & split_molecules["test"]),
            },
            "stage_a_signature_sha256": signature_hash,
            "gradient_stage_a_signature_sha256": gradient_hash,
        }, indent=2))
    elif args.stage == "generate-gradient":
        generate_gradient(args, molecules, gradient_text, gradient_hash)
    else:
        assemble(args, old, provenance, molecules, signature_text,
                 signature_hash, gradient_text, gradient_hash)


if __name__ == "__main__":
    main()
