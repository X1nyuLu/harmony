"""Evaluate fold-specific native Vib2Mol retrieval on exhaustive peptide B/C/D pools."""
import argparse
import json
from pathlib import Path
import pickle
import sys

import lmdb
import numpy as np
from rdkit import Chem
import torch
from torch.nn.functional import normalize
from tqdm import tqdm
from transformers import AutoTokenizer

from scripts.peptide.sequence_pools import make_pools

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT.parent / "vib2mol-v1"
DATA = ROOT / "datasets"
OUTPUT = ROOT / "results/peptide_vib2mol_retrieval_bcd_cv5_v1"
TASKS = ("B", "C", "D")
sys.path.insert(0, str(V1))
sys.path.insert(1, str(V1 / "scripts"))
from infer_retrieval import build_model, infer_vocab_size, load_checkpoint


def fold_inputs(fold):
    suffix = f"powder_solution_cv5_v1_fold{fold}"
    dataset = f"peptide_raman_{suffix}"
    source = DATA / "vib2mol-peptide-cv5" / dataset / f"{dataset}_test.lmdb"
    selection = (DATA / "vib2mol-peptide-pseudo-mixed-cv5" / f"fold{fold}" / "retrieval"
                 / f"peptide_retrieval_real_{suffix}.best.json")
    checkpoint = Path(json.loads(selection.read_text())["checkpoint"])
    with lmdb.open(str(source), subdir=False, readonly=True, lock=False) as db, db.begin() as txn:
        size = pickle.loads(txn.get(b"length"))
        rows = [pickle.loads(txn.get(str(i).encode())) for i in range(size)]
    for row in rows:
        row["smiles"] = row["kekule_smiles"]
    return checkpoint, rows


@torch.inference_mode()
def evaluate_length(model, tokenizer, rows, length, batch_size, device):
    pools = make_pools(rows, length, TASKS)
    sequences = sorted(pools["B", str(length)])
    index = {sequence: i for i, sequence in enumerate(sequences)}
    spectra = torch.as_tensor(np.stack([r["raman"] for r in rows]), dtype=torch.float32,
                              device=device).unsqueeze(1)
    queries = normalize(model.get_spectral_embeddings({"raman": spectra})["proj_output"], dim=1)
    scores = np.empty((len(rows), len(sequences)), dtype=np.float32)
    for start in tqdm(range(0, len(sequences), batch_size), desc=f"{length}-mer library"):
        group = sequences[start:start + batch_size]
        smiles = [Chem.MolToSmiles(Chem.MolFromSequence(s), isomericSmiles=False, kekuleSmiles=True)
                  for s in group]
        tokens = tokenizer(smiles, padding=True, truncation=True, return_tensors="pt").to(device)
        vectors = model.get_molecular_embeddings({"smiles": tokens}, use_cls_token=True)["proj_output"]
        scores[:, start:start + len(group)] = (queries @ normalize(vectors, dim=1).T).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite retrieval score")
    output = []
    for row, similarity in zip(rows, scores, strict=True):
        for key in row["pool_keys"]:
            task = key[0]
            allowed = (np.arange(len(sequences)) if task == "B" else
                       np.array(sorted(index[s] for s in pools[key])))
            ranked = allowed[np.argsort(-similarity[allowed], kind="stable")]
            target = row["sequence"]
            rank = int(np.flatnonzero(ranked == index[target])[0]) + 1
            output.append(dict(task=task, experimental_id=row["experimental_id"], sequence=target,
                               phase=row["metadata_record"]["sample_phase"], length=length,
                               pool_size=len(ranked), rank=rank,
                               top10=[dict(sequence=sequences[i], score=float(similarity[i])) for i in ranked[:10]]))
    return output


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def summarize(results):
    summary = {}
    for task in TASKS:
        rows = [r for r in results if r["task"] == task]
        ranks = np.array([r["rank"] for r in rows], dtype=int)
        metrics = {"records": len(rows)}
        if rows:
            for k in (1, 3, 5, 10):
                metrics[f"recall@{k}"] = float(np.mean(ranks <= k))
        summary[task] = metrics
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(5), help="Default: evaluate all five folds")
    parser.add_argument("--lengths", type=int, nargs="+", choices=(2, 3, 4), default=[2, 3, 4])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summarize", action="store_true", help="Combine five existing fold outputs")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.summarize and args.fold is not None:
        parser.error("--summarize combines all five folds")
    lengths = sorted(set(args.lengths))
    folder = args.output / ("lengths_" + "_".join(map(str, lengths)))
    folder.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        tokenizer = AutoTokenizer.from_pretrained(V1 / "models/MolTokenizer", local_files_only=True)
        for fold in range(5) if args.fold is None else [args.fold]:
            checkpoint, rows = fold_inputs(fold)
            state = load_checkpoint(checkpoint, "cpu")
            model = build_model("vib2mol_matching_shared_mask", spectral_channel=1,
                                vocab_size=infer_vocab_size(state))
            model.load_state_dict(state)
            del state
            model.to(args.device).eval()
            results = []
            print(f"Fold {fold}: {checkpoint}", flush=True)
            for length in lengths:
                group = [r for r in rows if len(r["sequence"]) == length]
                if group:
                    results.extend(evaluate_length(model, tokenizer, group, length, args.batch_size, args.device))
            del model
            summary = summarize(results)
            write_json(folder / f"fold{fold}.json", dict(checkpoint=str(checkpoint), summary=summary, results=results))
            print(json.dumps(summary), flush=True)
    if args.fold is None:
        combined = []
        for fold in range(5):
            report = json.loads((folder / f"fold{fold}.json").read_text())
            combined.extend(report["results"])
        if len({(r["task"], r["experimental_id"]) for r in combined}) != len(combined):
            raise ValueError("Repeated out-of-fold experimental record")
        summary = summarize(combined)
        write_json(folder / "summary.json", summary)
        print(folder / "summary.json", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
