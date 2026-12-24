"""Rank all ordered standard dipeptides against held-out experimental Raman spectra."""

import argparse
import csv
import hashlib
from itertools import batched, product
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import torch

from scripts.peptide.sequence_pools import ALPHABET
from scripts.peptide.common import sequence_smiles
from scripts.peptide.cross_validation import MODEL, ROOT, json_write, valid_cache
from scripts.peptide.build_stage_a import write_lmdb
from scripts.peptide.export_vib2mol import read_records
from scripts.peptide.fixed_workflow import cosine
from scripts.peptide.workflow import best_monitor_checkpoint

CV = "peptide-raman-cv5-v1"
DATA = ROOT / "datasets"
OUT = ROOT / "results/peptide_dipeptide_retrieval_v1"


def cache_key(smiles):
    return hashlib.sha256(smiles.encode()).hexdigest()[:24]


def prepare(library, pipeline, cache):
    text = json.dumps(pipeline, sort_keys=True)
    source = cache.parent / "structures"
    write_lmdb(source / "train.lmdb", (dict(sequence=s, smiles=m) for s, m in library.items()),
               hashlib.sha256(json.dumps(library, sort_keys=True).encode()).hexdigest())
    cache.mkdir(parents=True, exist_ok=True)
    json_write(cache / "pipeline_signature.json", pipeline, frozen=True)
    for smiles in library.values():
        filename = cache_key(smiles) + ".npz"
        if (cache / filename).is_file():
            continue
        for folder in (DATA / f"{CV}-cache", OUT / "harmonic_cache"):
            existing = folder / filename
            if existing.parent != cache and valid_cache(existing, text, smiles):
                shutil.copy2(existing, cache / filename)
                break


def build_missing(pipeline, cache, device, source_name="structures"):
    cmd = [sys.executable, "-u", "-m", "scripts.harmospec.build_full_ml_dataset",
           "--data-root", str(cache.parent), "--ds", source_name, "--output-ds", "harmonics",
           "--splits", "train", "--cache-only", "--cache-dir", str(cache), "--batched-opt",
           "--opt-batch-size", "4", "--fmax", ".02", "--scale", ".965",
           "--raman-wavelength", "785", "--raman-fwhm", "12", "--ir-fwhm", "12",
           "--device", device]
    for flag, task in (("energy", "energy"), ("force", "forces"), ("Hi", "Hi"), ("Hij", "Hij"),
                       ("dd", "dedipole"), ("dp", "depolar")):
        cmd.extend([f"--{flag}-ckpt", pipeline["checkpoints"][task]["path"]])
    subprocess.run(cmd, cwd=ROOT, check=True)


def predict(model, collater, metadata, library, spectra, device):
    from scripts.harmospec.predict_smiles import graph_sample
    from utils.spectral_postprocessing import smooth_prediction

    groups = []
    for seqs in batched(spectra, 32):
        samples = []
        for seq in seqs:
            sample = graph_sample(library[seq], spectra[seq], 1, {}, collater)
            sample.metadata_record = metadata
            samples.append(sample)
        with torch.inference_mode():
            out = model(collater(samples).to(device), return_loss=False)["hidden_states"]
        groups.append(out.reshape(len(seqs), 1024).cpu().numpy())
    return smooth_prediction(np.concatenate(groups), 14, 3)


def evaluate(library, spectra, device, output):
    from regression_eval import load_model
    from utils.metadata import MetadataCollater

    formulas = {s: CalcMolFormula(Chem.MolFromSmiles(m)) for s, m in library.items()}
    candidates = list(spectra)
    rows, ranks, checkpoints = [], [], {}
    for fold in range(5):
        ds = DATA / f"{CV}-fold{fold}"
        ckpt = best_monitor_checkpoint(ROOT / "checkpoints" / ds.name / "exp_raman" / MODEL)
        checkpoints[fold] = str(ckpt)
        model = load_model(ckpt, torch.device(device))
        collater = MetadataCollater(ds)
        fields = (*collater.schema_categorical_fields, *collater.schema_continuous_fields,
                  "processing_flags", "metadata_availability", "metadata_inferred")
        conditions = {}
        for r in read_records(ds / "test.lmdb"):
            target = r["sequence"]
            if len(target) != 2:
                continue
            metadata = {k: r[k] for k in fields if k in r}
            key = json.dumps(metadata, sort_keys=True)
            if key not in conditions:
                conditions[key] = predict(model, collater, metadata, library, spectra, device)
            scores = {s: cosine(r["exp_raman"], y, r["mask"])
                      for s, y in zip(candidates, conditions[key], strict=True)}
            ordered = sorted(scores, key=lambda s: (-scores[s], s))
            formula_pool = [s for s in ordered if formulas[s] == formulas[target]]
            record = dict(fold=fold, sequence=target, formula=formulas[target],
                          rank=ordered.index(target)+1, top1=ordered[0],
                          formula_rank=formula_pool.index(target)+1, formula_top1=formula_pool[0],
                          formula_size=len(formula_pool),
                          formula_size_400=sum(f == formulas[target] for f in formulas.values()),
                          target_cosine=scores[target], top1_cosine=scores[ordered[0]])
            rows.append(record)
            ranks.extend(dict(fold=fold, query=target, rank=i, candidate=s, cosine=scores[s],
                              formula_match=formulas[s] == formulas[target])
                         for i, s in enumerate(ordered, 1))
    if len(rows) != 25 or len({r["sequence"] for r in rows}) != 25:
        raise ValueError("Expected 25 distinct out-of-fold dipeptide queries")
    output.mkdir(parents=True, exist_ok=True)
    for name, items in (("queries", rows), ("rankings", ranks)):
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=items[0].keys())
            writer.writeheader()
            writer.writerows(items)
    report = dict(candidates=len(candidates), enumerated=len(library), queries=len(rows),
                  checkpoints=checkpoints, sg=[14, 3], tie_break="alphabetical sequence")
    for field in ("rank", "formula_rank"):
        report[field] = {f"hits@{k}": sum(r[field] <= k for r in rows) for k in (1, 3, 5, 10)}
        report[field].update({f"recall@{k}": report[field][f"hits@{k}"] / len(rows)
                              for k in (1, 3, 5, 10)})
    report["formula_complete_queries"] = sum(r["formula_size"] == r["formula_size_400"] for r in rows)
    json_write(output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cached-only", action="store_true", help="Pilot on the available compatible candidates")
    args = parser.parse_args()
    library = {"".join(pair): sequence_smiles("".join(pair)) for pair in product(ALPHABET, repeat=2)}
    pipeline = json.loads((DATA / CV / "build.json").read_text())["stage_a"]
    root = args.output.resolve()
    cache = root / "harmonic_cache"
    prepare(library, pipeline, cache)
    if not args.cached_only:
        build_missing(pipeline, cache, args.device)
    text = json.dumps(pipeline, sort_keys=True)
    spectra = {}
    for seq, smiles in library.items():
        path = cache / (cache_key(smiles) + ".npz")
        if valid_cache(path, text, smiles):
            with np.load(path, allow_pickle=False) as a:
                spectra[seq] = {k: a[k].copy() for k in ("ir", "raman")}
    if len(spectra) != 400 and not args.cached_only:
        missing = sorted(library.keys() - spectra.keys())
        raise RuntimeError(f"Missing {len(missing)} compatible harmonic predictions: {missing}")
    output = root / ("full400" if len(spectra) == 400 else f"cached{len(spectra)}")
    evaluate(library, spectra, args.device, output)


if __name__ == "__main__":
    main()
