#!/usr/bin/env python3
"""Clone VB-Mols harmonics without old NIST/SDBS eval or test molecules.

Exclusion uses connectivity (the first InChIKey block), matching the clean
HarmoNet training protocol. The original VB-Mols LMDBs are never modified.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.harmospec.build_pseudo_experimental import records
from scripts.harmospec.prepare_legacy_joint_harmonet import protected_identities
from scripts.harmospec.prepare_sdbs_clean_sources import record_identity, sha256, write_split


def build(source, output, protected, holdout_hashes):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.incomplete.", dir=output.parent))
    try:
        excluded = protected["eval"] | protected["test"]
        counts = {}
        source_hashes = {}
        for split in ("train", "val", "test"):
            source_path = source / f"{split}.lmdb"
            counts[split] = write_split(source_path, stage / f"{split}.lmdb", excluded)
            source_hashes[split] = sha256(source_path)
        manifest = {
            "schema": "vbmols-legacy-nist-sdbs-clean-v1",
            "status": "complete",
            "source": str(source.resolve()),
            "source_split_sha256": source_hashes,
            "source_holdout_sha256": holdout_hashes,
            "protected_eval_molecules": len(protected["eval"]),
            "protected_test_molecules": len(protected["test"]),
            "identity_policy": "InChIKey first block (connectivity)",
            "split_policy": "Preserve source splits; exclude union of old NIST/SDBS eval/test identities from every split",
            "splits": counts,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify(output, protected, holdout_hashes):
    manifest = json.loads((output / "manifest.json").read_text())
    if (manifest.get("schema") != "vbmols-legacy-nist-sdbs-clean-v1"
            or manifest.get("status") != "complete"
            or manifest.get("source_holdout_sha256") != holdout_hashes):
        raise ValueError("VB-Mols clean manifest or holdout provenance is incompatible")
    excluded = protected["eval"] | protected["test"]
    report = {}
    for split in ("train", "val", "test"):
        identities = set()
        count = 0
        for _, row in records(output / f"{split}.lmdb"):
            identity = record_identity(row)
            if identity in excluded:
                raise ValueError(f"Old NIST/SDBS holdout leakage in {split}: {identity}")
            identities.add(identity)
            count += 1
        if count != manifest["splits"][split]["kept_records"]:
            raise ValueError(f"Count mismatch in {split}")
        report[split] = {"records": count, "molecules": len(identities), "holdout_overlap": 0}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("build", "verify"), required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "datasets/vbmols_g16_harmonic_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/vbmols-g16-legacy-both-clean-v1")
    parser.add_argument("--legacy-root", type=Path, default=ROOT / "../vib2mol-v1/datasets/vibench")
    args = parser.parse_args()
    protected, hashes = protected_identities(args.legacy_root)
    if args.stage == "build":
        result = build(args.source, args.output, protected, hashes)
    else:
        result = verify(args.output, protected, hashes)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
