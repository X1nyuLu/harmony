#!/usr/bin/env python3
"""Export frozen peptide Raman splits to the native sibling Vib2Mol-v1 format.

Experimental targets only: no IR and no formula conditioning. Missing Raman
pixels are zeroed explicitly, never interpolated or filled with theory. This
exports under this repository; it never modifies the sibling's source data.
"""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import lmdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from scripts.peptide.build_stage_a import atomic_json, digest, write_lmdb


def read_records(path):
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as transaction:
            for i in range(pickle.loads(transaction.get(b"length"))):
                yield pickle.loads(transaction.get(str(i).encode()))
    finally:
        env.close()


def export_record(record, split):
    spectrum = np.asarray(record["exp_raman"], dtype=np.float32).reshape(-1)
    mask = np.asarray(record["mask"], dtype=bool).reshape(-1)
    if spectrum.shape != (1024,) or mask.shape != spectrum.shape:
        raise ValueError("Peptide Raman must have 1024 points and a matching mask")
    if not mask.any() or not np.isfinite(spectrum[mask]).all():
        raise ValueError("No valid Raman spectrum")
    spectrum = np.where(mask, np.maximum(spectrum, 0), 0)
    if spectrum.max() <= 0:
        raise ValueError("Empty Raman target")
    spectrum /= spectrum.max()
    mol = Chem.MolFromSmiles(record["smiles"])
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Invalid or disconnected peptide SMILES")
    metadata = record.get("metadata_record")
    if metadata is None:
        metadata = {key: record[key] for key in (
            "sample_phase", "preparation", "matrix_high", "matrix_low",
            "matrix_boundary_cm1", "laser_wavelength_nm", "metadata_availability", "metadata_inferred"
        ) if key in record}
    # sequence is provenance only; the native loader reads task keys only.
    return dict(
        raman=spectrum, raman_mask=mask,
        kekule_smiles=Chem.MolToSmiles(mol, canonical=True, kekuleSmiles=True, isomericSmiles=True),
        norm_smiles=Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
        formula=rdMolDescriptors.CalcMolFormula(mol),
        identity=Chem.MolToInchiKey(mol).split("-")[0], sequence=record["sequence"],
        metadata_record=metadata, experimental_id=record["experimental_id"],
        split=split, grid=np.linspace(400, 4000, 1024, dtype=np.float32),
        input_contract="raman-kekule_smiles; IR absent, formula not passed to model",
    )


def export(source, output, name):
    plan_path = source / "split_plan.json"
    plan = json.loads(plan_path.read_text())
    signature = dict(schema="peptide-vib2mol-raman-v1", source=str(source.resolve()),
                     name=name, plan=plan, files={})
    records = {}
    for split in ("train", "val", "test"):
        path = source / f"{split}.lmdb"
        signature["files"][split] = hashlib.sha256(path.read_bytes()).hexdigest()
        records[split] = [export_record(record, split) for record in read_records(path)]
    expected = {row["sequence"]: row["split"] for row in plan}
    for split, rows in records.items():
        if any(expected[row["sequence"]] != split for row in rows):
            raise ValueError("Experimental split plan does not match LMDB records")
    ids = {split: {row["identity"] for row in rows} for split, rows in records.items()}
    if any(ids[a] & ids[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Peptide identity leakage")
    if len(ids["val"]) < 2:
        raise ValueError("Native matching validation needs at least two molecules")
    output.mkdir(parents=True, exist_ok=True)
    key = digest(json.dumps(signature, sort_keys=True))
    counts = {}
    for split, native in (("train", "train"), ("val", "eval"), ("test", "test")):
        counts[native] = write_lmdb(output / f"{name}_{native}.lmdb", records[split], key)
    atomic_json(output / "split_plan.json", plan)
    atomic_json(output / "manifest.json", dict(
        **signature, status="complete", counts=counts, input_modalities=["raman"],
        use_formula=False, label="kekule_smiles", sequence_is_provenance=True,
        wavelength_nm=785, invalid_pixels="zero; mask retained in LMDB",
        notes=["Native v1 currently does not consume pixel masks; the zeroed tail is consistent across splits.",
               "No SG applied to experimental targets; SG(14,3) is HarmoNet output postprocessing.",
               "Only two experimental validation molecules: matching/generation selection is statistically unstable."]))
    print(json.dumps(dict(output=str(output), counts=counts, input="Raman only; no formula"), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "datasets/peptide-raman-stage-a-v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "datasets/peptide-vib2mol-raman-v1-export")
    parser.add_argument("--dataset-name", default="peptide-raman-v1")
    args = parser.parse_args()
    export(args.source_dir, args.output_dir, args.dataset_name)


if __name__ == "__main__":
    main()
