"""One native Vib2Mol tool call. Inputs are the observed Raman CSV and agent arguments."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import batched
import json
import re
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import torch
from torch.nn.functional import normalize
from transformers import AutoTokenizer

from scripts.peptide.agent_models import LIBRARY, V1, checkpoints
from scripts.peptide.sequence_pools import ALPHABET
sys.path.insert(0, str(V1))
sys.path.insert(1, str(V1 / "scripts"))
from infer_lm import build_model, canonicalize_smiles, decode_token_sequences, infer_vocab_size, load_checkpoint


def input_raman(path, device):
    pairs = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    x, y = pairs.T
    grid = np.linspace(400, 4000, 1024)
    i = np.rint((x - 400) * 1023 / 3600).astype(int)
    if (not np.isfinite(pairs).all() or (i < 0).any() or (i >= 1024).any()
            or np.max(np.abs(x - grid[i])) > .002 or len(np.unique(i)) != len(i)
            or y.min() < 0 or y.max() <= 0):
        raise ValueError("Invalid observed Raman grid")
    tensor = np.zeros(1024, dtype=np.float32)
    tensor[i] = y / y.max()
    return {"raman": torch.from_numpy(tensor).to(device).reshape(1, 1, -1)}


def atom_counts(formula):
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or "".join(e+n for e,n in parts) != formula:
        raise ValueError("Expected a neutral elemental formula")
    return Counter({e: int(n or 1) for e,n in parts})


@lru_cache(maxsize=1)
def residues():
    return {aa: atom_counts(CalcMolFormula(Chem.MolFromSequence(aa))) for aa in ALPHABET}


@lru_cache(maxsize=None)
def peptide_formula(composition):
    elements = Counter()
    for aa in composition:
        elements.update(residues()[aa])
    elements.subtract({"H": 2*(len(composition)-1), "O": len(composition)-1})
    return elements


def library():
    with LIBRARY.open() as stream:
        for line in stream:
            row = json.loads(line)
            yield row["sequence"], row["smiles"]


def query_pool(args):
    if args["action"] == "score":
        seqs = args["sequences"]
        if not 1 <= len(seqs) <= 256 or any(not re.fullmatch(f"[{ALPHABET}]{{1,8}}", s) for s in seqs):
            raise ValueError("Supply 1–256 standard peptide sequences of length 1–8")
        return [(s, Chem.MolToSmiles(Chem.MolFromSequence(s), kekuleSmiles=True, isomericSmiles=False))
                for s in dict.fromkeys(seqs)]
    n, formula, composition = args["length"], args["formula"], args["composition"]
    if n not in (2, 3, 4):
        raise ValueError("The exhaustive index supports lengths 2, 3 and 4")
    if composition and (len(composition) != n or not set(composition) <= set(ALPHABET)):
        raise ValueError("Composition must list all residues including repeats")
    expected = atom_counts(formula) if formula else None
    comp = "".join(sorted(composition)) if composition else None
    return [(s, smi) for s, smi in library() if len(s) == n
            and (not comp or "".join(sorted(s)) == comp)
            and (expected is None or peptide_formula("".join(sorted(s))) == expected)]


@torch.inference_mode()
def run(fold, device, observed, args):
    generation = args["action"] == "generate"
    path = checkpoints(fold)["generation" if generation else "retrieval"]
    state = load_checkpoint(path, "cpu")
    model = build_model("vib2mol_matching_shared_mask", spectral_channel=1, vocab_size=infer_vocab_size(state))
    model.load_state_dict(state)
    del state
    model.to(device).eval()
    inputs = input_raman(observed, device)
    tok = AutoTokenizer.from_pretrained(V1 / "models/MolTokenizer", local_files_only=True)
    if generation:
        beam, temperature = args["beam_size"], args["temperature"]
        if not 1 <= beam <= 40 or not 0 < temperature <= 10:
            raise ValueError("Require beam 1–40 and temperature (0,10]")
        ids = model.beam_infer_lm(inputs, max_len=128, beam_size=beam, temperature=temperature)["pred_ids"][0]
        smiles = list(dict.fromkeys(canonicalize_smiles(s) for s in decode_token_sequences(ids, tok, False)))
        wanted = set(smiles)
        names = {smi: seq for seq, smi in library() if smi in wanted}
        return {"candidates": [{"smiles": s, "exact_sequence_if_indexed": names.get(s)} for s in smiles]}
    pool = query_pool(args)
    k, offset = args.get("top_k", len(pool)), args.get("offset", 0)
    if not 1 <= k <= 256 or offset < 0:
        raise ValueError("Require 1–256 results and a nonnegative offset")
    query = normalize(model.get_spectral_embeddings(inputs)["proj_output"], dim=1)
    scores = []
    for group in batched(pool, 64):
        tokens = tok([s for _, s in group], padding=True, truncation=True, return_tensors="pt").to(device)
        vec = model.get_molecular_embeddings({"smiles": tokens}, use_cls_token=True)["proj_output"]
        scores.extend((query @ normalize(vec, dim=1).T).flatten().cpu().tolist())
    order = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i][0]))
    return {"pool_size": len(pool), "offset": offset,
            "candidates": [{"sequence": pool[i][0], "cosine": scores[i]} for i in order[offset:offset+k]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int)
    parser.add_argument("device")
    parser.add_argument("observed")
    args = parser.parse_args()
    print(json.dumps(run(args.fold, args.device, args.observed, json.load(sys.stdin))))
