"""Select a native peptide generator by validation candidate coverage."""
import argparse
from collections import defaultdict
from itertools import batched
import json
from pathlib import Path
import re
import sys

import lmdb
import numpy as np
import pickle
import torch

V1 = Path(__file__).resolve().parents[3] / "vib2mol-v1"
sys.path.insert(0, str(V1))
sys.path.insert(1, str(V1 / "scripts"))
from infer_lm import (build_model, canonicalize_smiles, decode_token_sequences,
                              infer_vocab_size, load_checkpoint)
from transformers import AutoTokenizer


@torch.inference_mode()
def score(model, rows, tokenizer, formula_tokenizer, device):
    hits = defaultdict(list)
    for group in batched(rows, 4):
        inputs = {"raman": torch.as_tensor(np.stack([r["raman"] for r in group]),
                                           dtype=torch.float32, device=device).unsqueeze(1)}
        if formula_tokenizer is not None:
            inputs["formula"] = formula_tokenizer([r["formula"] for r in group], padding=True,
                                                  return_tensors="pt").to(device)
        beams = model.beam_infer_lm(inputs, beam_size=10, max_len=128, temperature=3.5)["pred_ids"]
        for row, ids in zip(group, beams, strict=True):
            candidates = [canonicalize_smiles(s) for s in decode_token_sequences(ids, tokenizer, False)]
            target = canonicalize_smiles(row["kekule_smiles"])
            if target == "*":
                raise ValueError(f"Invalid validation target for {row['sequence']}")
            hits[row["identity"]].append([target in candidates, target == candidates[0]])
    # Each held-out sequence contributes once, including sequences with both phases.
    r10, r1 = np.mean([np.mean(records, axis=0) for records in hits.values()], axis=0)
    return {"recall_at_10": float(r10), "raw_top1": float(r1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--conditioning", choices=["formula", "raman-only"], required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    path = args.dataset / f"{args.dataset.name}_eval.lmdb"
    with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as db, db.begin() as txn:
        rows = [pickle.loads(txn.get(str(i).encode())) for i in range(pickle.loads(txn.get(b"length")))]
    tokenizer = AutoTokenizer.from_pretrained(V1 / "models/MolTokenizer", local_files_only=True)
    formula = (AutoTokenizer.from_pretrained(V1 / "models/FormulaTokenizer", local_files_only=True)
               if args.conditioning == "formula" else None)
    scores = []
    for ckpt in sorted(args.run.glob("epoch*.pth")):
        state = load_checkpoint(ckpt, "cpu")
        model = build_model("vib2mol_matching_shared_mask", spectral_channel=1, vocab_size=infer_vocab_size(state))
        model.load_state_dict(state)
        del state
        metrics = score(model.to(args.device).eval(), rows, tokenizer, formula, args.device)
        scores.append(dict(checkpoint=str(ckpt), epoch=int(re.match(r"epoch(\d+)", ckpt.name)[1]), **metrics))
        del model
    best = max(scores, key=lambda item: (item["recall_at_10"], item["raw_top1"], -item["epoch"]))
    result = dict(checkpoint=best["checkpoint"], split="eval", conditioning=args.conditioning,
                  spectra=len(rows), sequences=len({r["identity"] for r in rows}),
                  beam_size=10, max_len=128, temperature=3.5, candidates=scores)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(args.output)
    print(json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
