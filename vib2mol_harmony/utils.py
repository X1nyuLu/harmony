"""Small shared contracts for native Vib2Mol exports and forward reranking.

No local training model, tokenizer or training dataset loader is imported here.
The historical connectivity identity policy is preserved, not redefined.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, rdBase


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=500000)
def identity(smiles):
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        value = Chem.MolToInchi(mol) if mol else ""
    if not value:
        raise ValueError(f"Cannot establish InChI identity: {smiles}")
    return Chem.InchiToInchiKey(value).split("-")[0]


def target_identity(text, representation="smiles"):
    if representation == "sequence":
        if not text or any(c not in "ARNDCQEGHILKMFPSTWYV" for c in text):
            raise ValueError("Sequence requires unmodified uppercase canonical amino acids")
        return identity(Chem.MolToSmiles(Chem.MolFromSequence(text)))
    return identity(text)
