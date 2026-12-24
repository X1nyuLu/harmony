"""Export the frozen experimental Raman folds for native Vib2Mol training."""

import argparse
import hashlib
import json
from pathlib import Path

from rdkit import Chem
from transformers import AutoTokenizer

from scripts.peptide.build_stage_a import atomic_json, write_lmdb
from scripts.peptide.export_vib2mol import ROOT, export_record, read_records


def check_tokens(tokenizer, value, sequence):
    ids = tokenizer(value, truncation=False)["input_ids"]
    restored = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if restored != value or len(ids) > tokenizer.model_max_length:
        raise ValueError(f"{sequence}: tokenization would change {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-solution", action="store_true",
                        help="Use the frozen mixed powder/solution folds.")
    args = parser.parse_args()
    dataset = "peptide-raman-powder-solution-cv5-v1" if args.include_solution else "peptide-raman-cv5-v1"
    models = ROOT.parent / "vib2mol-v1/models"
    smiles_tokenizer = AutoTokenizer.from_pretrained(models / "MolTokenizer", local_files_only=True)
    formula_tokenizer = AutoTokenizer.from_pretrained(models / "FormulaTokenizer", local_files_only=True)
    held_out = set()
    for fold in range(5):
        source = ROOT / f"datasets/{dataset}-fold{fold}"
        plan = json.loads((source / "manifest.json").read_text())
        name = source.name.replace("-", "_")
        destination = ROOT / "datasets/vib2mol-peptide-cv5" / name
        identities = set()
        counts = {}
        for split, native in (("train", "train"), ("val", "eval"), ("test", "test")):
            path = source / f"{split}.lmdb"
            rows = []
            for record in read_records(path):
                row = export_record(record, split)
                molecule = Chem.MolFromSmiles(row["kekule_smiles"])
                row["source_kekule_smiles"] = row["kekule_smiles"]
                row["kekule_smiles"] = Chem.MolToSmiles(molecule, isomericSmiles=False, kekuleSmiles=True)
                row["norm_smiles"] = Chem.MolToSmiles(molecule, isomericSmiles=False)
                row["input_contract"] = "experimental Raman; formula supplied when requested by the native task"
                check_tokens(smiles_tokenizer, row["kekule_smiles"], row["sequence"])
                check_tokens(formula_tokenizer, row["formula"], row["sequence"])
                rows.append(row)
            if sorted(r["sequence"] for r in rows) != sorted(plan["sequences"][split]):
                raise ValueError(f"Fold {fold}/{split}: sequences differ from the frozen split")
            keys = {r["identity"] for r in rows}
            conditions = {(r["identity"], r["metadata_record"]["sample_phase"]) for r in rows}
            if (len(conditions) != len(rows) or len({r["experimental_id"] for r in rows}) != len(rows)
                    or (not args.include_solution and len(keys) != len(rows))):
                raise ValueError(f"Fold {fold}/{split}: repeated experimental record or condition")
            if identities & keys or (split == "test" and held_out & keys):
                raise ValueError(f"Fold {fold}/{split}: duplicate peptide identity")
            identities.update(keys)
            if split == "test":
                held_out.update(keys)
            stamp = "inverse-cv-achiral-v1:" + hashlib.sha256(path.read_bytes()).hexdigest()
            counts[native] = write_lmdb(destination / f"{name}_{native}.lmdb", rows, stamp)
        atomic_json(destination / "manifest.json", dict(source=str(source), counts=counts,
                    target="non-isomeric Kekule SMILES", spectrum="experimental Raman", status="complete"))
        print(f"{name}: {counts}")


if __name__ == "__main__":
    main()
