#!/usr/bin/env python3
"""Generate force-field-relaxed peptide XYZ files with RDKit MolFromSequence."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequence-file", type=Path, required=True,
        help="Text file containing one one-letter peptide sequence per line.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-conformers", type=int, default=20)
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--prune-rms-thresh", type=float, default=0.25)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_sequences(path):
    sequences = []
    for line in path.read_text(encoding="utf-8").splitlines():
        sequence = line.split("#", 1)[0].strip().upper().replace("-", "")
        if sequence:
            sequences.append(sequence)
    duplicates = sorted({value for value in sequences if sequences.count(value) > 1})
    if duplicates:
        raise ValueError(f"Duplicate sequences: {', '.join(duplicates)}")
    return sequences


def embed_conformers(molecule, count, seed, prune_rms_thresh):
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.enforceChirality = True
    params.useSmallRingTorsions = True
    params.pruneRmsThresh = float(prune_rms_thresh)
    params.numThreads = 0
    conformer_ids = list(AllChem.EmbedMultipleConfs(
        molecule, numConfs=count, params=params))
    if not conformer_ids:
        # Random coordinates are slower but rescue difficult charged/flexible
        # structures without changing the MolFromSequence molecular graph.
        params.useRandomCoords = True
        conformer_ids = list(AllChem.EmbedMultipleConfs(
            molecule, numConfs=count, params=params))
    if not conformer_ids:
        raise RuntimeError("ETKDG failed to generate a conformer")
    return conformer_ids


def optimize_conformers(molecule, max_iters):
    properties = AllChem.MMFFGetMoleculeProperties(
        molecule, mmffVariant="MMFF94s")
    if properties is not None:
        results = AllChem.MMFFOptimizeMoleculeConfs(
            molecule, numThreads=0, maxIters=max_iters,
            mmffVariant="MMFF94s")
        force_field = "MMFF94s"
    else:
        results = AllChem.UFFOptimizeMoleculeConfs(
            molecule, numThreads=0, maxIters=max_iters)
        force_field = "UFF"
    if not results:
        raise RuntimeError("force-field optimization returned no conformers")
    return force_field, [(int(status), float(energy))
                         for status, energy in results]


def choose_conformer(results):
    converged = [index for index, (status, _) in enumerate(results)
                 if status == 0]
    candidates = converged or list(range(len(results)))
    return min(candidates, key=lambda index: results[index][1])


def write_xyz(path, molecule, conformer_id, comment):
    conformer = molecule.GetConformer(conformer_id)
    lines = [str(molecule.GetNumAtoms()), comment]
    for atom in molecule.GetAtoms():
        position = conformer.GetAtomPosition(atom.GetIdx())
        lines.append(
            f"{atom.GetSymbol():<2s} {position.x:15.8f} "
            f"{position.y:15.8f} {position.z:15.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(sequence, args):
    molecule = Chem.MolFromSequence(sequence)
    if molecule is None:
        raise ValueError("Chem.MolFromSequence returned None")
    molecule = Chem.AddHs(molecule)
    conformer_ids = embed_conformers(
        molecule, args.num_conformers, args.seed, args.prune_rms_thresh)
    force_field, results = optimize_conformers(molecule, args.max_iters)
    best_index = choose_conformer(results)
    best_conformer_id = conformer_ids[best_index]
    status, energy = results[best_index]

    filename = "-".join(sequence) + ".xyz"
    comment = (
        f"sequence={sequence} source=RDKit.MolFromSequence "
        f"embedding=ETKDGv3 force_field={force_field} "
        f"energy_kcal_mol={energy:.8f} converged={status == 0} "
        f"charge={Chem.GetFormalCharge(molecule)} seed={args.seed}")
    write_xyz(args.output_dir / filename, molecule, best_conformer_id, comment)
    return {
        "sequence": sequence,
        "xyz_file": filename,
        "num_atoms": molecule.GetNumAtoms(),
        "formal_charge": Chem.GetFormalCharge(molecule),
        "num_conformers": len(conformer_ids),
        "force_field": force_field,
        "optimization_converged": status == 0,
        "force_field_energy_kcal_mol": energy,
        "selected_conformer_id": best_conformer_id,
        "smiles": Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True),
        "error": "",
    }


def main():
    args = parse_args()
    sequences = read_sequences(args.sequence_file)
    if args.num_conformers < 1 or args.max_iters < 1:
        raise ValueError("--num-conformers and --max-iters must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{args.output_dir} is not empty; pass --overwrite to replace outputs")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sequence in tqdm(sequences, desc="Peptide XYZ", unit="molecule"):
        try:
            rows.append(generate(sequence, args))
        except Exception as exc:
            rows.append({
                "sequence": sequence,
                "xyz_file": "-".join(sequence) + ".xyz",
                "optimization_converged": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    failures = manifest[manifest["error"].fillna("") != ""]
    print(
        f"Generated {len(manifest) - len(failures)}/{len(manifest)} XYZ files "
        f"in {args.output_dir}")
    if len(failures):
        print(failures[["sequence", "error"]].to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
