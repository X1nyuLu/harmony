"""Exact prior-constrained candidate sets for linear unmodified peptides."""
import re
from collections import Counter
from itertools import combinations_with_replacement, permutations

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def make_pools(records, n, tasks):
    # Sum neutral free amino acid formulas, losing one water per peptide bond.
    residue = {}
    for aa in ALPHABET:
        formula = CalcMolFormula(Chem.MolFromSequence(aa))
        residue[aa] = Counter({e: int(k or 1) for e, k in re.findall(r"([A-Z][a-z]?)(\d*)", formula)})
    pools = {}
    for row in records:
        target = row["sequence"]
        keys = {"B": str(n), "C": CalcMolFormula(Chem.MolFromSmiles(row["smiles"])),
                "D": "".join(sorted(target))}
        row["pool_keys"] = [(task, keys[task]) for task in tasks]
        for key in row["pool_keys"]:
            pools.setdefault(key, set())
    for composition in combinations_with_replacement(ALPHABET, n):
        atoms = Counter()
        for aa in composition:
            atoms.update(residue[aa])
        atoms.subtract({"H": 2*(n-1), "O": n-1})
        formula = "".join(e + (str(v) if v != 1 else "") for e, v in sorted(atoms.items()) if v)
        keys = [key for key in (("B", str(n)), ("C", formula), ("D", "".join(composition))) if key in pools]
        if keys:
            sequences = {"".join(order) for order in permutations(composition)}
            for key in keys:
                pools[key].update(sequences)
    for row in records:
        if not all(row["sequence"] in pools[key] for key in row["pool_keys"]):
            raise ValueError(f"Target missing from theoretical pool for {row['experimental_id']}")
    return pools
