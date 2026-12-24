#!/usr/bin/env python3
"""Build old NIST IR records with inferred metadata and FullML harmonics.

Old spectra and split order are preserved. Unsupported multicomponent records
are reported, not supplied with a fabricated single-molecule harmonic input.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import tempfile
import os

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.harmospec.build_legacy_sdbs_harmonet import (
    METADATA_FILES, SEMANTIC_FIELDS, LmdbWriter, canonical,
    direct_failure_path, generate, generate_gradient, gradient_signature,
    load_gradient_harmonic, load_harmonic, molecule_key, read_jsonl,
    read_lmdb, sha256, source_signature,
)


SPLITS = {"train": "train", "eval": "val", "test": "test"}


def load_index(args):
    old, sidecars, molecules = {}, {}, {}
    for old_split, split in SPLITS.items():
        old[split] = read_lmdb(args.legacy_root / f"nist_{old_split}.lmdb")
        sidecars[split] = read_jsonl(args.metadata_dir / f"{old_split}.jsonl")
        if len(old[split]) != len(sidecars[split]):
            raise ValueError(f"NIST/metadata record counts differ: {old_split}")
        for index, (record, sidecar) in enumerate(zip(old[split], sidecars[split])):
            smiles = canonical(record.get("norm_smiles") or record["smiles"])
            if (sidecar["legacy_split"] != old_split
                    or sidecar["legacy_index"] != index
                    or sidecar["canonical_smiles"] != smiles):
                raise ValueError(f"NIST metadata order/identity changed: {old_split}:{index}")
            spectrum = np.asarray(record["ir"])
            if (spectrum.shape != (1024,) or not np.isfinite(spectrum).all()
                    or spectrum.min() < -1e-5 or spectrum.max() > 1.00001):
                raise ValueError(f"Invalid NIST IR spectrum: {old_split}:{index}")
            molecule = Chem.MolFromSmiles(smiles)
            if len(Chem.GetMolFrags(molecule)) == 1:
                molecules[smiles] = molecule.GetNumHeavyAtoms()
    return old, sidecars, molecules


def unknown_metadata():
    return {
        "sample_phase": "unknown", "preparation": "unknown",
        "matrix_high": "unknown", "matrix_low": "unknown",
        "matrix_boundary_cm1": None,
    }


def training_record(old, sidecar, smiles, harmonic, split, index,
                    heavy, force_source, failure):
    molecule = Chem.MolFromSmiles(smiles)
    selected = sidecar["selected_metadata"]
    condition = selected if selected is not None else unknown_metadata()
    availability = {
        field: selected is not None and condition[field] not in (None, "unknown")
        for field in SEMANTIC_FIELDS
    }
    identifier = f"legacy-nist:{split}:{index}:ir"
    record = {
        "schema_version": "harmospec-v3.0",
        "metadata_version": "harmospec-metadata-v3",
        "source": "nist", "metadata_source": "nist",
        "source_record_id": f"legacy-nist:{split}:{index}",
        "source_image_id": sidecar["selected_experimental_id"],
        "record_id": identifier, "experimental_id": identifier,
        "molecule_id": Chem.MolToInchiKey(molecule),
        "canonical_smiles": smiles,
        "legacy_split": split, "legacy_record_index": index,
        "legacy_formula": old.get("formula"),
        "legacy_kekule_smiles": old.get("kekule_smiles"),
        "experimental_preprocessing": "vib2mol-v1-nist-original",
        "modality": "ir",
        "harmonic_spectrum": np.asarray(harmonic["ir"], dtype=np.float32),
        "experimental_spectrum": np.asarray(old["ir"]).copy(),
        "valid_mask": np.ones(1024, dtype=bool),
        "grid_coverage": 1.0,
        "full_ml_valid": True,
        "full_ml_molecule_key": molecule_key(smiles),
        "eqv3_force_source": force_source,
        "direct_force_failure": failure,
        "qme14s_heavy_atom_ood": heavy > 14,
        "metadata_available": availability,
        "metadata_inferred": availability.copy(),
        "metadata_match_status": sidecar["match_status"],
        "metadata_match_cosine": (
            sidecar["candidates"][0]["cosine_common_mask"]
            if sidecar["candidates"] else None
        ),
        "metadata_match_margin": sidecar["best_minus_second_cosine"],
        "metadata_common_coverage": sidecar["common_coverage"],
    }
    record.update({field: condition[field] for field in SEMANTIC_FIELDS})
    return record


def assemble(args, old, sidecars, molecules, signature_text, signature_hash,
             gradient_text, gradient_hash):
    destination = args.data_root / args.output_ds
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    harmonic, force_sources, failures = {}, {}, {}
    missing = []
    for smiles in sorted(molecules):
        spectrum = load_harmonic(smiles, args, signature_text, signature_hash)
        force_source = "direct"
        if spectrum is None and direct_failure_path(smiles, args).is_file():
            spectrum = load_gradient_harmonic(
                smiles, args, gradient_text, gradient_hash,
            )
            if spectrum is not None:
                force_source = "gradient_fallback"
                failures[smiles] = json.loads(
                    direct_failure_path(smiles, args).read_text(),
                )["error"]
        if spectrum is None:
            missing.append(smiles)
        else:
            harmonic[smiles] = spectrum
            force_sources[smiles] = force_source
    if missing and not args.allow_partial:
        raise RuntimeError(
            f"{len(missing)} NIST single-component harmonic spectra missing; "
            "run generate / generate-gradient or use an explicitly named "
            "--allow-partial audit dataset"
        )
    if args.allow_partial and args.output_ds == "harmospec-legacy-nist-fullml-v1":
        raise ValueError("Partial assembly requires a non-production --output-ds")
    metadata_root = args.data_root / "harmospec-v3-fullml-sdbs-clean-v1"
    vocabulary = json.loads((metadata_root / "metadata_vocab.json").read_text())
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output_ds}.", dir=args.data_root))
    try:
        for filename in METADATA_FILES:
            shutil.copy2(metadata_root / filename, staging / filename)
        counts = {}
        for split in ("train", "val", "test"):
            writer = LmdbWriter(staging / f"{split}.lmdb")
            skipped = Counter()
            statuses = Counter()
            for index, (record, sidecar) in enumerate(zip(old[split], sidecars[split])):
                smiles = canonical(record.get("norm_smiles") or record["smiles"])
                molecule = Chem.MolFromSmiles(smiles)
                if len(Chem.GetMolFrags(molecule)) != 1:
                    skipped["multicomponent"] += 1
                    continue
                if smiles not in harmonic:
                    skipped["missing_harmonic"] += 1
                    continue
                item = training_record(
                    record, sidecar, smiles, harmonic[smiles], split, index,
                    molecules[smiles], force_sources[smiles], failures.get(smiles),
                )
                for field in ("sample_phase", "preparation", "matrix_high", "matrix_low"):
                    if item[field] not in vocabulary[field]:
                        raise ValueError(f"Metadata outside frozen vocabulary: {field}={item[field]}")
                writer.add(item)
                statuses[item["metadata_match_status"]] += 1
            writer.close()
            counts[split] = {
                "legacy_records": len(old[split]), "stage_b_records": writer.count,
                "excluded": dict(skipped), "metadata_status": dict(statuses),
            }
        manifest = {
            "schema": "legacy-nist-harmonet-fullml-v1",
            "status": "partial_available" if missing else "complete_single_component",
            "source_spectra": "original Vib2Mol-v1 NIST IR arrays, unchanged",
            "source_metadata": "molecule/spectrum-inferred NIST sidecars; no old file ID",
            "metadata_sidecar": str(args.metadata_dir.resolve()),
            "source_harmonic_cache": str(args.source_cache.resolve()),
            "generated_harmonic_cache": str(args.delta_cache.resolve()),
            "gradient_source_harmonic_cache": str(args.gradient_source_cache.resolve()),
            "gradient_generated_harmonic_cache": str(args.gradient_delta_cache.resolve()),
            "stage_a_signature_sha256": signature_hash,
            "gradient_stage_a_signature_sha256": gradient_hash,
            "single_component_molecules": len(molecules),
            "missing_single_component_molecules": len(missing),
            "missing_molecule_keys": [molecule_key(smiles) for smiles in missing],
            "force_source_molecules": dict(Counter(force_sources.values())),
            "splits": counts,
            "source_sha256": {
                split: sha256(args.legacy_root / f"nist_{old_split}.lmdb")
                for old_split, split in SPLITS.items()
            },
            "split_policy": "original NIST split/order among retained single-component records",
            "caveats": [
                "Multicomponent molecules cannot enter a single-component FullML representation.",
                "Unresolved NIST metadata is encoded unknown, not guessed.",
                "Metadata inference is not source-image verification.",
                "This NIST source is not molecule-disjoint across legacy splits; clean before training.",
            ],
        }
        (staging / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(staging, destination)
        print(json.dumps(manifest, indent=2))
    except Exception:
        print(f"Incomplete staging retained: {staging}")
        raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("audit", "generate", "generate-gradient", "assemble"), required=True)
    parser.add_argument("--legacy-root", type=Path,
                        default=ROOT / "../vib2mol-v1/datasets/vibench/nist")
    parser.add_argument("--metadata-dir", type=Path,
                        default=ROOT / "datasets/legacy-nist-vib2mol-v1/metadata")
    parser.add_argument("--source-cache", type=Path,
                        default=ROOT / "datasets/harmospec-v3-eqv3-fullml-direct-force-test-cache")
    parser.add_argument("--delta-cache", type=Path,
                        default=ROOT / "datasets/harmospec-legacy-nist-fullml-v1-cache")
    parser.add_argument("--gradient-source-cache", type=Path,
                        default=ROOT / "datasets/harmospec-v3-eqv3-fullml-cache")
    parser.add_argument("--gradient-delta-cache", type=Path,
                        default=ROOT / "datasets/harmospec-legacy-nist-gradient-fallback-v1-cache")
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-ds", default="harmospec-legacy-nist-fullml-v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit-molecules", type=int)
    parser.add_argument("--skip-recorded-failures", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Require 0 <= shard-index < num-shards")
    old, sidecars, molecules = load_index(args)
    signature_text, signature_hash = source_signature(args, molecules)
    if args.stage == "generate":
        generate(args, molecules, signature_text, signature_hash)
        return
    gradient_text, gradient_hash = gradient_signature(args, json.loads(signature_text))
    if args.stage == "generate-gradient":
        generate_gradient(args, molecules, gradient_text, gradient_hash)
    elif args.stage == "assemble":
        assemble(args, old, sidecars, molecules, signature_text,
                 signature_hash, gradient_text, gradient_hash)
    else:
        direct_cached = 0
        direct_failures = 0
        gradient_cached = 0
        unattempted = 0
        for smiles in molecules:
            if load_harmonic(smiles, args, signature_text, signature_hash) is not None:
                direct_cached += 1
            elif direct_failure_path(smiles, args).is_file():
                direct_failures += 1
                if load_gradient_harmonic(
                    smiles, args, gradient_text, gradient_hash,
                ) is not None:
                    gradient_cached += 1
            else:
                unattempted += 1
        print(json.dumps({
            "legacy_records": {split: len(rows) for split, rows in old.items()},
            "single_component_molecules": len(molecules),
            "cached_direct_molecules": direct_cached,
            "recorded_direct_failures": direct_failures,
            "cached_gradient_fallback_molecules": gradient_cached,
            "unattempted_direct_molecules": unattempted,
            "missing_after_fallback_molecules": (
                unattempted + direct_failures - gradient_cached
            ),
        }, indent=2))


if __name__ == "__main__":
    main()
