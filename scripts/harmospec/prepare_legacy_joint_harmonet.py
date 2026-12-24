#!/usr/bin/env python3
"""Make molecule-disjoint clean HarmoSpec pretraining and old NIST+SDBS fine-tuning.

The protected cohort is the union of the original NIST and SDBS eval/test
identities. Original source LMDBs are read-only. NIST partial-coverage source
status propagates explicitly into the joint manifest.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from rdkit import Chem, rdBase

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.harmospec.build_pseudo_experimental import records, smiles_of
from scripts.harmospec.build_legacy_sdbs_harmonet import (
    LmdbWriter, SEMANTIC_FIELDS, sha256,
)
from scripts.harmospec.prepare_sdbs_clean_sources import (
    METADATA_FILES, make_stats, record_identity, write_split,
)


def connectivity(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    with rdBase.BlockLogs():
        key = Chem.MolToInchiKey(molecule)
    if not key or "-" not in key:
        raise ValueError(f"Missing InChIKey: {smiles!r}")
    return key.split("-", 1)[0]


def protected_identities(legacy_root):
    result = {"eval": set(), "test": set()}
    source_hashes = {}
    for dataset in ("nist", "sdbs"):
        for old_split in ("eval", "test"):
            path = legacy_root / dataset / f"{dataset}_{old_split}.lmdb"
            source_hashes[f"{dataset}/{old_split}"] = sha256(path)
            for _, record in records(path):
                result[old_split].add(connectivity(smiles_of(record)))
    return result, source_hashes


def mask_nist_holdout_metadata(record):
    """Do not feed a held-out target-derived NIST condition to HarmoNet."""
    result = record.copy()
    result.update({
        "sample_phase": "unknown",
        "preparation": "unknown",
        "matrix_high": "unknown",
        "matrix_low": "unknown",
        "matrix_boundary_cm1": None,
        "metadata_available": {field: False for field in SEMANTIC_FIELDS},
        "metadata_inferred": {field: False for field in SEMANTIC_FIELDS},
        "metadata_model_input_policy": "unknown_target_independent",
    })
    return result


def build_base(source, output, protected, source_hashes):
    if output.exists():
        raise FileExistsError(output)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        old_stats = source / "metadata_train_stats.json"
        values = {field: [] for field in json.loads(old_stats.read_text())}
        counts = {}
        excluded = protected["eval"] | protected["test"]
        for split in ("train", "val", "test"):
            counts[split] = write_split(
                source / f"{split}.lmdb", stage / f"{split}.lmdb", excluded,
                values if split == "train" else None,
            )
        for filename in METADATA_FILES:
            shutil.copy2(source / filename, stage / filename)
        (stage / "metadata_train_stats.json").write_text(
            json.dumps(make_stats(old_stats, values), indent=2) + "\n"
        )
        manifest = {
            "schema": "legacy-nist-sdbs-clean-base-v1",
            "status": "complete",
            "source": str(source.resolve()),
            "identity_policy": "InChIKey first block (connectivity)",
            "protected_eval_molecules": len(protected["eval"]),
            "protected_test_molecules": len(protected["test"]),
            "source_holdout_sha256": source_hashes,
            "splits": counts,
            "policy": "Exclude old NIST and SDBS eval/test identities from every base split",
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def build_joint(nist, sdbs, base, output, protected, source_hashes):
    if output.exists():
        raise FileExistsError(output)
    nist_manifest = json.loads((nist / "build_manifest.json").read_text())
    if nist_manifest.get("schema") != "legacy-nist-harmonet-fullml-v1":
        raise ValueError("Expected audited old NIST FullML source")
    if (nist_manifest.get("status") == "partial_available"
            and not any(word in output.name for word in ("available", "partial"))):
        raise ValueError(
            "Refusing to publish a partial NIST source under a full joint dataset name"
        )
    sdbs_manifest = json.loads((sdbs / "manifest.json").read_text())
    if sdbs_manifest.get("schema") != "sdbs-connectivity-clean-v1":
        raise ValueError("Expected audited old SDBS FullML source")
    base_manifest = json.loads((base / "manifest.json").read_text())
    if base_manifest.get("schema") != "legacy-nist-sdbs-clean-base-v1":
        raise ValueError("Expected matching clean base dataset")
    if base_manifest["source_holdout_sha256"] != source_hashes:
        raise ValueError("Base and joint holdout cohorts differ")
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        for filename in (*METADATA_FILES, "metadata_train_stats.json"):
            shutil.copy2(base / filename, stage / filename)
        counts = {}
        for split in ("train", "val", "test"):
            writer = LmdbWriter(stage / f"{split}.lmdb")
            by_source, dropped = Counter(), Counter()
            excluded = (
                protected["eval"] | protected["test"] if split == "train"
                else protected["test"] if split == "val" else set()
            )
            for name, source in (("nist", nist), ("sdbs", sdbs)):
                for _, record in records(source / f"{split}.lmdb"):
                    if record.get("source") != name:
                        raise ValueError(f"Wrong source in {source}/{split}")
                    if record_identity(record) in excluded:
                        dropped[name] += 1
                        continue
                    if name == "nist" and split != "train":
                        record = mask_nist_holdout_metadata(record)
                    writer.add(record)
                    by_source[name] += 1
            writer.close()
            counts[split] = {
                "records": writer.count,
                "by_source": dict(by_source),
                "excluded_holdout_records": dict(dropped),
            }
        manifest = {
            "schema": "legacy-nist-sdbs-harmonet-joint-v1",
            "status": (
                "partial_nist_harmonics"
                if nist_manifest["status"] == "partial_available" else "complete"
            ),
            "source_nist": str(nist.resolve()),
            "source_sdbs": str(sdbs.resolve()),
            "base_dataset": str(base.resolve()),
            "source_nist_status": nist_manifest["status"],
            "source_holdout_sha256": source_hashes,
            "protected_eval_molecules": len(protected["eval"]),
            "protected_test_molecules": len(protected["test"]),
            "splits": counts,
            "split_policy": (
                "Preserve legacy source split within each dataset; exclude "
                "union of old NIST/SDBS eval/test identities from train, "
                "and test identities from validation"
            ),
            "nist_holdout_metadata_policy": (
                "All NIST validation/test model-input metadata set to unknown; "
                "the source sidecar retains inferred labels for audit only"
            ),
            "caveats": [
                "Old NIST metadata is inferred, not image-ID verified.",
                "NIST train metadata may be spectrum-inferred; held-out NIST inputs are target-independent unknown.",
                "Multicomponent NIST records are excluded from the single-molecule Stage-A route.",
                "NIST and SDBS spectra retain their respective old preprocessing.",
                "Stage-A quantum-only models are not retrained under the legacy holdout.",
            ],
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify(base, joint, protected):
    report = {"base": {}, "joint": {}, "cross_split_overlap": {}}
    for name, root in (("base", base), ("joint", joint)):
        identities = {}
        for split in ("train", "val", "test"):
            keys = set()
            nist_metadata_masked = 0
            for _, row in records(root / f"{split}.lmdb"):
                keys.add(record_identity(row))
                if name == "joint" and split != "train" and row.get("source") == "nist":
                    expected = mask_nist_holdout_metadata(row)
                    if any(row[field] != expected[field] for field in SEMANTIC_FIELDS):
                        raise ValueError(f"Target-derived NIST metadata in joint {split}")
                    if any(row["metadata_available"].values()):
                        raise ValueError(f"NIST metadata availability leaks in {split}")
                    nist_metadata_masked += 1
            identities[split] = keys
            report[name][split] = {
                "molecules": len(keys),
                "eval_overlap": len(keys & protected["eval"]),
                "test_overlap": len(keys & protected["test"]),
            }
            if name == "joint" and split != "train":
                report[name][split]["nist_metadata_masked"] = nist_metadata_masked
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = len(identities[first] & identities[second])
            report["cross_split_overlap"][f"{name}/{first}/{second}"] = overlap
            if overlap:
                raise ValueError(f"Molecule leakage: {name}/{first}/{second}={overlap}")
    for split in ("train", "val", "test"):
        if report["base"][split]["eval_overlap"] or report["base"][split]["test_overlap"]:
            raise ValueError(f"Base holdout leakage in {split}")
    for split in ("train", "val"):
        if report["joint"][split]["test_overlap"]:
            raise ValueError(f"Joint test leakage in {split}")
    if report["joint"]["train"]["eval_overlap"]:
        raise ValueError("Joint validation leakage in train")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("base", "joint", "verify"), required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--legacy-root", type=Path,
                        default=ROOT / "../vib2mol-v1/datasets/vibench")
    parser.add_argument("--source-base", default="harmospec-v3-eqv3-fullml-direct-force")
    parser.add_argument("--source-nist", default="harmospec-legacy-nist-fullml-available-v1")
    parser.add_argument("--source-sdbs", default="harmospec-legacy-sdbs-fullml-clean-v1")
    parser.add_argument("--output-base", default="harmospec-v3-fullml-legacy-both-clean-v1")
    parser.add_argument("--output-joint", default="harmospec-legacy-nist-sdbs-joint-available-v1")
    args = parser.parse_args()
    protected, source_hashes = protected_identities(args.legacy_root)
    base = args.data_root / args.output_base
    joint = args.data_root / args.output_joint
    if args.stage == "base":
        print(json.dumps(build_base(
            args.data_root / args.source_base, base, protected, source_hashes,
        ), indent=2))
    elif args.stage == "joint":
        print(json.dumps(build_joint(
            args.data_root / args.source_nist,
            args.data_root / args.source_sdbs,
            base, joint, protected, source_hashes,
        ), indent=2))
    else:
        print(json.dumps(verify(base, joint, protected), indent=2))


if __name__ == "__main__":
    main()
