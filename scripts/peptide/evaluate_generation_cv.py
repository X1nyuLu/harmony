"""Task A. Generate structures from held-out peptide Raman spectra without sequence priors."""
import argparse
from itertools import batched
import json
from pathlib import Path
import pickle

import lmdb
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from scripts.peptide.select_inverse_checkpoint import V1
from infer_lm import (build_model, canonicalize_smiles, check_mols_inchi, decode_token_sequences,
                      infer_vocab_size, is_valid_smiles, load_checkpoint)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results/peptide_vib2mol_generation_a_cv5_v1"


def read_fold(fold):
    work = ROOT / "datasets/vib2mol-peptide-pseudo-mixed-cv5" / f"fold{fold}"
    selection = json.loads((work / "raman-only/selected.json").read_text())
    if selection["split"] != "eval" or selection["conditioning"] != "raman-only":
        raise ValueError("Expected a validation-selected Raman-only generation checkpoint")
    name = f"peptide_real_after_pseudo_powder_solution_cv5_v1_fold{fold}"
    with lmdb.open(str(work / name / f"{name}_test.lmdb"), subdir=False,
                   readonly=True, lock=False) as db, db.begin() as txn:
        rows = [pickle.loads(txn.get(str(i).encode())) for i in range(pickle.loads(txn.get(b"length")))]
    return selection, rows


@torch.inference_mode()
def generate(model, rows, tokenizer, device, batch_size, selection):
    results = []
    for group in tqdm(batched(rows, batch_size), total=(len(rows) + batch_size - 1) // batch_size):
        raman = np.stack([row["raman"] for row in group])
        inputs = {"raman": torch.as_tensor(raman, dtype=torch.float32, device=device).unsqueeze(1)}
        beams = model.beam_infer_lm(inputs, beam_size=selection["beam_size"],
                                    temperature=selection["temperature"], max_len=selection["max_len"])
        for row, token_ids in zip(group, beams["pred_ids"], strict=True):
            raw = decode_token_sequences(token_ids, tokenizer, use_selfies=False)
            ranked = list(dict.fromkeys(canonicalize_smiles(s) for s in raw))
            rank = next((i for i, s in enumerate(ranked, 1) if check_mols_inchi(s, row["kekule_smiles"])), None)
            results.append(dict(experimental_id=row["experimental_id"], sequence=row["sequence"],
                                phase=row["metadata_record"]["sample_phase"], rank=rank, candidates=ranked,
                                valid=sum(is_valid_smiles(s) for s in raw), generated=len(raw)))
    return results


def summary(rows):
    return {"records": len(rows),
            **{f"recall@{k}": sum(r["rank"] is not None and r["rank"] <= k for r in rows) / len(rows)
               for k in (1, 3, 5, 10)},
            "valid_smiles_rate": sum(r["valid"] for r in rows) / sum(r["generated"] for r in rows)}


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(V1 / "models/MolTokenizer", local_files_only=True)
    combined = []
    for fold in range(5):
        selection, rows = read_fold(fold)
        checkpoint = selection["checkpoint"]
        print(f"Fold {fold}: {checkpoint}", flush=True)
        state = load_checkpoint(checkpoint, "cpu")
        model = build_model("vib2mol_matching_shared_mask", spectral_channel=1, vocab_size=infer_vocab_size(state))
        model.load_state_dict(state)
        del state
        results = generate(model.to(args.device).eval(), rows, tokenizer, args.device, args.batch_size, selection)
        del model
        decoding = {k: selection[k] for k in ("beam_size", "max_len", "temperature")}
        save(args.output / f"fold{fold}.json", dict(checkpoint=checkpoint, decoding=decoding,
                                                    summary=summary(results), results=results))
        combined.extend(results)
    if len({r["experimental_id"] for r in combined}) != len(combined):
        raise ValueError("Repeated out-of-fold spectrum")
    metrics = summary(combined)
    save(args.output / "summary.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
