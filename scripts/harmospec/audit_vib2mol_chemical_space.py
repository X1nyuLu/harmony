"""Relate saved zero-shot predictions to nearest training-set Morgan similarity."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm


def write_csv(path, rows):
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=Path("datasets/vib2mol_dual_pairs_v1/pseudo/train.lmdb")
    )
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    predictions, queries = {}, {}
    alignment = None
    for path in args.predictions:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        signature = [(r["index"], r["identity"], r["modality_available"]) for r in rows]
        if alignment is not None and alignment != signature:
            raise ValueError("Predictions must cover the same ordered records")
        alignment = signature
        predictions[path.parent.name] = rows
        for row in rows:
            queries.setdefault(row["identity"], row["target"])
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=1024, includeChirality=False
    )
    reference, fingerprints, seen, elements = [], [], set(), set()
    env = lmdb.open(str(args.reference), subdir=False, readonly=True, lock=False)
    try:
        with env.begin() as txn:
            length = pickle.loads(txn.get(b"length"))
            for i in tqdm(range(length), desc="Reference fingerprints"):
                row = pickle.loads(txn.get(str(i).encode()))
                smi = row["canonical_smiles"]
                key = row["pairing_inchikey"].split("-")[0]
                if key in seen:
                    continue
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError(f"Invalid reference molecule {i}")
                seen.add(key)
                elements.update(a.GetSymbol() for a in mol.GetAtoms())
                reference.append((key, smi, mol.GetNumHeavyAtoms()))
                fingerprints.append(generator.GetFingerprint(mol))
    finally:
        env.close()
    chemical = {}
    for key, smi in tqdm(queries.items(), desc="Exact nearest neighbours"):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid query {key}")
        similarities = DataStructs.BulkTanimotoSimilarity(
            generator.GetFingerprint(mol), fingerprints
        )
        best = int(np.argmax(similarities))
        chemical[key] = dict(
            identity=key,
            smiles=smi,
            heavy_atoms=mol.GetNumHeavyAtoms(),
            elements=" ".join(sorted({a.GetSymbol() for a in mol.GetAtoms()})),
            unseen_elements=" ".join(sorted({a.GetSymbol() for a in mol.GetAtoms()} - elements)),
            identity_overlap=key in seen,
            similarity=similarities[best],
            nearest_identity=reference[best][0],
            nearest_smiles=reference[best][1],
        )
    write_csv(args.output / "nearest_neighbors.csv", list(chemical.values()))
    per_molecule, per_record, summaries = [], [], []
    for method, rows in predictions.items():
        grouped = {}
        for row in rows:
            key = row["identity"]
            hit = int(bool(row["prediction_identities"]) and row["prediction_identities"][0] == key)
            grouped.setdefault(key, []).append(hit)
            per_record.append(
                dict(
                    method=method,
                    index=row["index"],
                    **chemical[key],
                    hit=hit,
                    paired=all(row["modality_available"]),
                )
            )
        for key, hits in grouped.items():
            per_molecule.append(
                dict(method=method, **chemical[key], records=len(hits), top1=float(np.mean(hits)))
            )
        methods = [r for r in per_record if r["method"] == method]
        filters = [("all", lambda r: True)]
        for low, high in [
            (0, 0.3),
            (0.3, 0.4),
            (0.4, 0.5),
            (0.5, 0.6),
            (0.6, 0.7),
            (0.7, 0.8),
            (0.8, 1.000001),
        ]:
            filters.append(
                (
                    f"similarity_{low:.1f}_{min(high,1):.1f}",
                    lambda r, l=low, h=high: l <= r["similarity"] < h,
                )
            )
        for threshold in [0.5, 0.6, 0.7, 0.8]:
            filters.append(
                (f"similarity_ge_{threshold}", lambda r, t=threshold: r["similarity"] >= t)
            )
        filters += [
            ("heavy_le14", lambda r: r["heavy_atoms"] <= 14),
            ("heavy_gt14", lambda r: r["heavy_atoms"] > 14),
            ("unseen_element", lambda r: bool(r["unseen_elements"])),
            ("paired", lambda r: r["paired"]),
        ]
        for name, predicate in filters:
            selected = [r for r in methods if predicate(r)]
            if not selected:
                continue
            molecule_hits = {}
            for row in selected:
                molecule_hits.setdefault(row["identity"], []).append(row["hit"])
            summaries.append(
                dict(
                    method=method,
                    group=name,
                    molecules=len(molecule_hits),
                    records=len(selected),
                    hits=sum(r["hit"] for r in selected),
                    record_top1=float(np.mean([r["hit"] for r in selected])),
                    molecule_macro_top1=float(
                        np.mean([np.mean(v) for v in molecule_hits.values()])
                    ),
                )
            )
    write_csv(args.output / "per_record.csv", per_record)
    write_csv(args.output / "per_molecule.csv", per_molecule)
    write_csv(args.output / "summary.csv", summaries)
    report = dict(
        reference=str(args.reference.resolve()),
        reference_unique_molecules=len(reference),
        query_unique_molecules=len(queries),
        identity_overlap=sum(r["identity_overlap"] for r in chemical.values()),
        reference_elements=sorted(elements),
        reference_heavy_range=[min(r[2] for r in reference), max(r[2] for r in reference)],
        fingerprint="Morgan radius2 1024bit no chirality; RDKit aromaticity; exact bulk Tanimoto",
        predictions=[str(p.resolve()) for p in args.predictions],
        caveat="Exploratory test-set analysis; correlated records and size/modality confounding. Not a causal effect or new generalization benchmark.",
    )
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
