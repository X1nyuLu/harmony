"""Rank exhaustive length (B), length/formula (C), or residue-composition (D) pools."""
import argparse
import csv
import fcntl
import hashlib
import json
from collections import defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from scripts.peptide.cross_validation import CACHES, MODEL, ROOT, json_write, valid_cache
from scripts.peptide.dipeptide_retrieval import DATA, OUT, build_missing, cache_key, predict
from scripts.peptide.sequence_pools import make_pools
from scripts.peptide.common import sequence_smiles
from scripts.peptide.build_stage_a import write_lmdb
from scripts.peptide.export_vib2mol import read_records
from scripts.peptide.fixed_workflow import cosine

CV = "peptide-raman-powder-solution-cv5-v1"
OUTPUT = ROOT / "results/peptide_enumeration_powder_solution_cv5_v1"


def prepare_library(sequences, root, pipeline, device):
    signature = json.dumps(pipeline, sort_keys=True)
    cache = root / "harmonic_cache"
    cache.mkdir(parents=True, exist_ok=True)
    sources = [DATA / "peptide-raman-cv5-v1-cache", OUT / "harmonic_cache", *CACHES]
    sources = [d for d in dict.fromkeys(sources) if (d / "pipeline_signature.json").is_file()
               and json.loads((d / "pipeline_signature.json").read_text()) == pipeline]
    library, missing = {}, {}
    with (root / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        json_write(cache / "pipeline_signature.json", pipeline, frozen=True)
        for seq in tqdm(sequences, desc="Index candidate harmonics"):
            smiles = sequence_smiles(seq)
            library[seq] = smiles
            path = cache / (cache_key(smiles) + ".npz")
            if valid_cache(path, signature, smiles):
                continue
            reusable = next((src / path.name for src in sources
                             if valid_cache(src / path.name, signature, smiles)), None)
            if reusable is None:
                missing[seq] = smiles
            else:
                temporary = path.with_suffix(".link.tmp")
                temporary.unlink(missing_ok=True)
                temporary.symlink_to(reusable)
                temporary.replace(path)
        print(f"{len(library)} candidates; {len(missing)} require Stage A", flush=True)
        if missing:
            stamp = hashlib.sha256(json.dumps(missing, sort_keys=True).encode()).hexdigest()
            name = f"structures_{stamp[:16]}"
            write_lmdb(root / name / "train.lmdb", ({"sequence": s, "smiles": m} for s, m in missing.items()), stamp)
            build_missing(pipeline, cache, device, name)
            failures = [s for s, m in missing.items() if not valid_cache(cache / (cache_key(m)+".npz"), signature, m)]
            if failures:
                raise RuntimeError(f"Incomplete candidate pool: {len(failures)} missing, first: {failures[:10]}")
    return library, cache


def score_fold(rows, pools, library, cache, device, fold, *, on_prediction=None):
    from regression_eval import load_model
    from utils.metadata import MetadataCollater

    fold_dir = DATA / f"{CV}-fold{fold}"
    checkpoint = ROOT / json.loads((ROOT / "results" / CV / f"fold{fold}/test_checkpoint.json").read_text())["checkpoint"]
    if checkpoint.parent.parent != ROOT / "checkpoints" / fold_dir.name / "exp_raman" / MODEL:
        raise ValueError(f"Unexpected fold checkpoint: {checkpoint}")
    model = load_model(checkpoint, torch.device(device))
    collater = MetadataCollater(fold_dir)
    fields = (*collater.schema_categorical_fields, *collater.schema_continuous_fields,
              "processing_flags", "metadata_availability", "metadata_inferred")
    groups = defaultdict(list)
    for row in rows:
        metadata = {k: row[k] for k in fields if k in row}
        groups[json.dumps(metadata, sort_keys=True)].append(row)
    for condition, group in groups.items():
        keys = {key for r in group for key in r["pool_keys"]}
        candidates = sorted(set().union(*(pools[key] for key in keys)))
        metadata = json.loads(condition)
        scores = [{} for _ in group]
        for seqs in batched(candidates, 128):
            spectra = {}
            for seq in seqs:
                with np.load(cache / (cache_key(library[seq])+".npz"), allow_pickle=False) as data:
                    spectra[seq] = {k: data[k] for k in ("ir", "raman")}
            prediction = predict(model, collater, metadata, library, spectra, device)
            for row, values in zip(group, scores, strict=True):
                for seq, pred in zip(seqs, prediction, strict=True):
                    if any(seq in pools[key] for key in row["pool_keys"]):
                        values[seq] = cosine(np.ravel(row["exp_raman"]), pred, np.ravel(row["mask"]))
                        if on_prediction is not None:
                            on_prediction(row, seq, pred)
        for row, values in zip(group, scores, strict=True):
            target = row["sequence"]
            for key in row["pool_keys"]:
                order = sorted(pools[key], key=lambda s: (-values[s], s))
                other = next((s for s in order if s != target), None)
                yield dict(fold=fold, experimental_id=row["experimental_id"], sequence=target, phase=row["sample_phase"],
                           task=key[0], prior=key[1], pool_size=len(order), rank=order.index(target)+1,
                           top1=order[0], target_cosine=values[target],
                           margin_vs_best_other=(values[target]-values[other]) if other else None,
                           top10=",".join(order[:10]), checkpoint=str(checkpoint))


def metrics(rows):
    result = dict(records=len(rows), sequences=len({r["sequence"] for r in rows}))
    for k in (1, 3, 5, 10):
        by_sequence = defaultdict(list)
        for r in rows:
            by_sequence[r["sequence"]].append(r["rank"] <= k)
        result[f"recall@{k}"] = sum(sum(v) for v in by_sequence.values()) / len(rows)
        result[f"sequence_mean_recall@{k}"] = float(np.mean([np.mean(v) for v in by_sequence.values()]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", required=True, type=int, choices=(2, 3, 4))
    parser.add_argument("--tasks", required=True, nargs="+", choices=("B", "C", "D"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    n, tasks = args.length, sorted(set(args.tasks))
    records = [dict(r, fold=f) for f in range(5) for r in read_records(DATA / f"{CV}-fold{f}/test.lmdb")
               if len(r["sequence"]) == n]
    pools = make_pools(records, n, tasks)
    sequences = sorted(set().union(*pools.values()))
    print(json.dumps(dict(length=n, tasks=tasks, queries=len(records), candidates=len(sequences))), flush=True)
    if args.plan_only:
        return
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable for {args.device}")
    root = OUTPUT / f"length{n}"
    pipeline = json.loads((DATA / CV / "build.json").read_text())["stage_a"]
    library, cache = prepare_library(sequences, root, pipeline, args.device)
    out = root / "".join(tasks)
    out.mkdir(exist_ok=True)
    with (out / "evaluate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for fold in range(5):
            group = [r for r in records if r["fold"] == fold]
            rows.extend(score_fold(group, pools, library, cache, args.device, fold))
            print(f"Fold {fold} scored ({len(group)} spectra)", flush=True)
        if len(rows) != len(records)*len(tasks):
            raise RuntimeError("Incomplete evaluation")
        tmp = out / "queries.csv.tmp"
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out / "queries.csv")
        report = {}
        for task in tasks:
            selected = [r for r in rows if r["task"] == task]
            subsets = dict(all=selected, non_singleton=[r for r in selected if r["pool_size"] > 1])
            for phase in sorted({r["phase"] for r in selected}):
                subsets[phase] = [r for r in selected if r["phase"] == phase]
                subsets[f"{phase}_non_singleton"] = [r for r in subsets[phase] if r["pool_size"] > 1]
            report[task] = {name: metrics(items) for name, items in subsets.items() if items}
        json_write(out / "summary.json", report)
        print(out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
