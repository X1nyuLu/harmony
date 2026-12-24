"""Five-fold Raman adaptation on di-/tri-/tetrapeptides using native main.py.

prepare freezes experimental targets, identities, folds and reusable Full-ML
caches. full-ml computes the missing harmonic inputs and publishes all folds.
train/evaluate use independent SEAM fine-tuning and SG(14,3), respectively.
No existing experimental datasets or historical splits are modified.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import numpy as np
from rdkit import Chem, RDLogger
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.peptide.build_stage_a import write_lmdb
from scripts.peptide.common import metadata_payload, sequence_smiles
from scripts.peptide.export_vib2mol import read_records
from scripts.peptide.workflow import best_monitor_checkpoint

MODEL = "harmonet_graph_crossattn_all_heavy_nodes_seam"
NO_METADATA_MODEL = "harmonet_graph_crossattn_all_heavy_nodes_no_metadata_seam"
BASE = ROOT / ("checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/"
               f"{MODEL}/2026-09-24-06-34-2dbc61/epoch22.pth")
META = ROOT / "datasets/harmospec-legacy-nist-sdbs-joint-v1"
METADATA_FILES = ("metadata_schema.json", "metadata_vocab.json", "metadata_train_stats.json")
OLD = ROOT / "datasets/peptide-raman-v7"
NEW = ROOT / "datasets/peptide-upload-20261117/raman_averaged_v7"
CACHES = [ROOT / f"datasets/{name}" for name in (
    "peptide-raman-fullml-v1_molecule_cache", "peptide-augmentation-v1-fullml_molecule_cache")]
GRID = np.linspace(400, 4000, 1024, dtype=np.float32)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, data, frozen=False):
    if frozen and path.exists() and json.loads(path.read_text()) != data:
        raise FileExistsError(f"Frozen build changed; choose a new --name: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def identity(smiles):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)).split("-")[0]


def freeze_folds(records, seed=624):
    """Group by connectivity; every eligible molecule is tested exactly once."""
    ids = [r["identity"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate molecular identity; merge before splitting")
    eligible = np.array([i for i, r in enumerate(records) if 2 <= r["sequence_length"] <= 4])
    fixed = set(range(len(records))) - set(eligible.tolist())
    lengths = np.array([records[i]["sequence_length"] for i in eligible])
    folds, tested = [], []
    for fold, (rest, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(eligible, lengths)):
        train, val = next(StratifiedShuffleSplit(1, test_size=6, random_state=seed + fold).split(rest, lengths[rest]))
        groups = dict(train=sorted(fixed | set(eligible[rest[train]].tolist())),
                      val=sorted(eligible[rest[val]].tolist()), test=sorted(eligible[test].tolist()))
        assert [len(groups[s]) for s in ("train", "val", "test")] == [93, 6, 12]
        assert len(set().union(*map(set, groups.values()))) == len(records)
        assert sum(map(len, groups.values())) == len(records)
        assert fixed <= set(groups["train"])
        folds.append(groups)
        tested.extend(groups["test"])
    assert sorted(tested) == sorted(eligible.tolist())
    return folds


def experiment_records():
    schema = json.loads((META / "metadata_schema.json").read_text())
    new_meta = json.loads((NEW.parent / "raman_acquisition_metadata.json").read_text())
    records = {}
    sources = {}
    for batch, folder in (("old", OLD), ("new", NEW)):
        with np.load(folder / "spectra_selected.npz", allow_pickle=True) as a:
            if not np.allclose(a["grid"], GRID, rtol=0, atol=2e-4):
                raise ValueError(f"Unexpected grid: {folder}")
            labels = a["sequences"] if batch == "old" else a["sample_labels"]
            manifest = list(csv.DictReader((folder / "manifest_selected.csv").open()))
            for i, label in enumerate(labels.astype(str)):
                if not label or not set(label) <= set("ACDEFGHIKLMNPQRSTVWY"):
                    continue
                expected = manifest[i]["sequence" if batch == "old" else "sample_label"]
                assert label == expected
                y, mask = a["spectra"][i].astype(np.float32), a["masks"][i].astype(bool)
                if not np.isfinite(y[mask]).all() or not mask.any() or y[mask].max() <= 0:
                    raise ValueError(f"Invalid target: {label}")
                payload = metadata_payload(schema)
                if batch == "new":
                    for key in schema["categorical_fields"]:
                        payload[key] = new_meta[key]
                    for key in ("metadata_availability", "metadata_inferred"):
                        payload[key].update(new_meta[key])
                smiles = sequence_smiles(label)
                records[label] = dict(
                    sequence=label, sequence_length=len(label), smiles=smiles,
                    identity=identity(smiles), source="peptide_raman_cv5", source_batch=batch,
                    experimental_id=f"{batch}:{label}", file_id=f"{batch}:{label}",
                    sample_class="amino_acid_control" if len(label) == 1 else "peptide",
                    modality="raman", exp_raman=y, mask=mask,
                    ir=np.zeros(1024, dtype=np.float32), raman=np.zeros(1024, dtype=np.float32),
                    metadata_version=schema["version"], **payload,
                    input_only=True, full_ml_valid=False,
                    target_processing="v7; new batch repeat-weighted average; no local SG31",
                    structure_assumption="unmodified linear L-peptide with free termini, from sequence",
                    source_npz=str(folder / "spectra_selected.npz"), source_index=i)
        for name in ("spectra_selected.npz", "manifest_selected.csv"):
            sources[str(folder / name)] = digest(folder / name)
    sources[str(NEW.parent / "raman_acquisition_metadata.json")] = digest(NEW.parent / "raman_acquisition_metadata.json")
    result = sorted(records.values(), key=lambda r: (r["sequence_length"], r["sequence"]))
    assert len(result) == 111
    return result, sources


def paths(args):
    work = ROOT / "datasets" / args.name
    return work, work.with_name(args.name + "-input"), work.with_name(args.name + "-fullml"), work.with_name(args.name + "-cache")


def copy_metadata(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in METADATA_FILES:
        shutil.copy2(META / name, folder / name)
    np.save(folder / "grid.npy", GRID)


def valid_cache(path, signature_text, smiles):
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as a:
        return (str(a["signature"].item()) == signature_text
                and str(a["canonical_smiles"].item()) == smiles and bool(a["valid"])
                and bool(a["optimization_converged"])
                and np.isfinite(float(a["optimization_final_fmax_eV_A"]))
                and float(a["optimization_final_fmax_eV_A"]) <= .020001
                and all(a[k].shape == (1024,) and np.isfinite(a[k]).all() and a[k].max() > 0 for k in ("ir", "raman")))


def prepare(args):
    RDLogger.DisableLog("rdApp.*")
    work, source, _, cache = paths(args)
    records, sources = experiment_records()
    folds = freeze_folds(records, args.seed)
    signature = json.loads((CACHES[1] / "pipeline_signature.json").read_text())
    changes = {}
    for task, ckpt in signature["checkpoints"].items():
        path = Path(ckpt["path"])
        if not path.exists():
            replacement = best_monitor_checkpoint(path.parent.parent)
            changes[task] = dict(previous=str(path), replacement=str(replacement),
                                 reason="Historical file removed by Monitor; latest validation-best retained checkpoint")
            stat = replacement.stat()
            ckpt.update(path=str(replacement), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        stat = Path(ckpt["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (ckpt["size"], ckpt["mtime_ns"]):
            raise ValueError("Stage-A checkpoint changed; do not mix harmonic caches")
    build = dict(version=1, seed=args.seed, sources=sources,
                 base_checkpoint=str(BASE), base_sha256=digest(BASE),
                 metadata_hashes={n: digest(META / n) for n in METADATA_FILES},
                 stage_a=signature, checkpoint_replacements=changes,
                 model=MODEL, epochs=200, batch_size=8, lr=1e-5,
                 sg_window=14, sg_order=3, target_processing="v7 without local SG31",
                 duplicate_policy="new RKDV replaces old; connectivity-disjoint folds",
                 validation_selection="raw masked cosine, native historical trainer",
                 scope="Stage-B experimental adaptation CV; fixed peptide-adapted Stage A, not an end-to-end unseen-molecule evaluation",
                 known_base_pretraining_overlap=["GG", "GGG"],
                 overlap_policy="Author requested all 60 test molecules retained; no separate exclusion subset")
    json_write(work / "build.json", build, frozen=True)
    entries = [{k: r[k] for k in ("sequence", "sequence_length", "identity", "smiles", "source_batch", "source_npz", "source_index")} for r in records]
    json_write(work / "records.json", entries, frozen=True)
    json_write(work / "folds.json", folds, frozen=True)
    source.mkdir(parents=True, exist_ok=True)
    copy_metadata(source)
    build_hash = hashlib.sha256(json.dumps(build, sort_keys=True).encode()).hexdigest()
    write_lmdb(source / "train.lmdb", records, build_hash)
    cache.mkdir(exist_ok=True)
    json_write(cache / "pipeline_signature.json", signature, frozen=True)
    text = json.dumps(signature, sort_keys=True)
    reused, missing = [], []
    for r in records:
        key = hashlib.sha256(r["smiles"].encode()).hexdigest()[:24] + ".npz"
        target = cache / key
        if not valid_cache(target, text, r["smiles"]):
            for old in CACHES:
                candidate = old / key
                if valid_cache(candidate, text, r["smiles"]):
                    shutil.copy2(candidate, target)
                    break
        (reused if valid_cache(target, text, r["smiles"]) else missing).append(r["sequence"])
    summary = dict(records=111, eligible=60, fixed_training=51,
                   fold_counts=[{s: len(v) for s, v in f.items()} for f in folds],
                   test_lengths=[dict(Counter(records[i]["sequence_length"] for i in f["test"])) for f in folds],
                   cached=len(reused), missing=len(missing), missing_sequences=missing,
                   status="prepared; run full-ml to publish training-ready folds",
                   excluded_unresolved_labels=7)
    json_write(work / "preparation.json", summary)
    with (work / "split_manifest.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["fold", "split", "sequence", "length", "identity", "source_batch"])
        writer.writeheader()
        for fold, groups in enumerate(folds):
            for split, indices in groups.items():
                for i in indices:
                    r = records[i]
                    writer.writerow(dict(fold=fold, split=split, sequence=r["sequence"], length=r["sequence_length"], identity=r["identity"], source_batch=r["source_batch"]))
    print(json.dumps(summary, indent=2), flush=True)


def run(command, print_only=False):
    command = list(map(str, command))
    print(shlex.join(command), flush=True)
    if not print_only:
        subprocess.run(command, cwd=ROOT, check=True)


def full_ml(args):
    work, source, output, cache = paths(args)
    build = json.loads((work / "build.json").read_text())
    if (output / "full_ml_manifest.json").is_file() and (output / "train.lmdb").is_file() and not args.print_only:
        manifest = json.loads((output / "full_ml_manifest.json").read_text())
        if manifest["pipeline"] != build["stage_a"]:
            raise ValueError("Published Full-ML pipeline differs from frozen CV build")
        publish(args)
        return
    command = [sys.executable, "scripts/harmospec/build_full_ml_dataset.py", "--ds", source.name,
               "--output-ds", output.name, "--splits", "train", "--cache-dir", cache,
               "--batched-opt", "--opt-batch-size", "4", "--fmax", ".02", "--scale", ".965",
               "--raman-wavelength", "785", "--raman-fwhm", "12", "--ir-fwhm", "12",
               "--device", args.device]
    for flag, task in (("energy", "energy"), ("force", "forces"), ("Hi", "Hi"), ("Hij", "Hij"), ("dd", "dedipole"), ("dp", "depolar")):
        command += [f"--{flag}-ckpt", build["stage_a"]["checkpoints"][task]["path"]]
    if args.assemble_only:
        command.append("--assemble-only")
    run(command, args.print_only)
    if not args.print_only:
        publish(args)


def publish(args):
    work, _, full, _ = paths(args)
    records = list(read_records(full / "train.lmdb"))
    plan = json.loads((work / "records.json").read_text())
    folds = json.loads((work / "folds.json").read_text())
    assert [r["sequence"] for r in records] == [r["sequence"] for r in plan]
    for r in records:
        if not r.get("full_ml_valid") or not r.get("eqv3_optimization_converged"):
            raise ValueError(f"Incomplete harmonic input: {r['sequence']}")
        r.pop("input_only", None)
    signature = digest(full / "train.lmdb") + digest(work / "build.json") + digest(work / "folds.json")
    for fold, groups in enumerate(folds):
        folder = work.with_name(f"{args.name}-fold{fold}")
        copy_metadata(folder)
        for split, indices in groups.items():
            write_lmdb(folder / f"{split}.lmdb", [records[i] for i in indices], signature + f":{fold}:{split}")
        json_write(folder / "manifest.json", dict(status="ready", fold=fold, source_signature=signature,
                   counts={s: len(v) for s, v in groups.items()},
                   sequences={s: [records[i]["sequence"] for i in v] for s, v in groups.items()}), frozen=True)
    json_write(work / "ready.json", dict(status="ready", folds=5, counts=dict(train=93, val=6, test=12), source_signature=signature))
    print("Published five training-ready folds (93 / 6 / 12 each).", flush=True)


def train(args):
    work, _, _, _ = paths(args)
    json.loads((work / "ready.json").read_text())
    build = json.loads((work / "build.json").read_text())
    if digest(build["base_checkpoint"]) != build["base_sha256"]:
        raise ValueError("Frozen base checkpoint changed")
    for fold in args.fold:
        run([sys.executable, "main.py", "--train", "--launch", "regression", "--model", args.model,
             "--ds", f"{args.name}-fold{fold}", "--task", "exp_raman",
             "--base-model-path", build["base_checkpoint"], "--base-model-strict",
             "--batch-size", "8", "--epoch", "200", "--lr", "1e-5", "--seed", build["seed"],
             "--device", args.device], args.print_only)


def evaluate(args):
    for fold in args.fold:
        ds = f"{args.name}-fold{fold}"
        ckpt = best_monitor_checkpoint(ROOT / "checkpoints" / ds / "exp_raman" / args.model)
        output = args.results_dir / f"fold{fold}"
        if not args.print_only:
            output.mkdir(parents=True, exist_ok=True)
        run([sys.executable, "regression_eval.py", "--ckpt", ckpt, "--ds", ds, "--task", "exp_raman",
             "--split", "test", "--batch-size", "16", "--num-workers", "2", "--sg-window", "14",
             "--sg-order", "3", "--device", args.device, "--save-dir", output,
             "--save-npz", output / "test_sg14.npz"], args.print_only)


def summarize(args):
    """Join held-out predictions once per molecule, retaining length and fold."""
    from regression_eval import compute_metrics
    work, _, _, _ = paths(args)
    records = json.loads((work / "records.json").read_text())
    folds = json.loads((work / "folds.json").read_text())
    rows = []
    for fold, groups in enumerate(folds):
        path = args.results_dir / f"fold{fold}" / "test_sg14.npz"
        with np.load(path) as a:
            post = json.loads(str(a["postprocessing"].item()))
            if (post["sg_window"], post["sg_order"]) != (14, 3):
                raise ValueError(f"Unexpected evaluation smoothing: {path}")
            indices = a["sample_index"].astype(int).reshape(-1)
            if sorted(indices.tolist()) != list(range(len(groups["test"]))):
                raise ValueError(f"Incomplete/duplicate test predictions: {path}")
            metrics = compute_metrics(a["pred"], a["target"], a["mask"])
            for j, index in enumerate(indices):
                record = records[groups["test"][index]]
                rows.append(dict(fold=fold, sequence=record["sequence"], length=record["sequence_length"],
                                 **{k: float(v[j]) for k, v in metrics.items()}))
                if "sample_phase" in record:
                    rows[-1]["sample_phase"] = record["sample_phase"]
    if len({(r["sequence"], r.get("sample_phase")) for r in rows}) != len(rows):
        raise ValueError("Repeated sequence and condition in out-of-fold predictions")
    if len({r["sequence"] for r in rows}) != 60:
        raise ValueError("Expected all 60 held-out peptide sequences")
    folder = args.results_dir
    with (folder / "out_of_fold.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    def stats(items):
        cosine = np.array([r["cosine"] for r in items])
        if not np.isfinite(cosine).all():
            raise ValueError("Undefined cosine; inspect per-molecule predictions")
        return dict(n=len(items), cosine_mean=float(cosine.mean()), cosine_median=float(np.median(cosine)))
    result = dict(all=stats(rows), by_length={str(n): stats([r for r in rows if r["length"] == n]) for n in (2, 3, 4)},
                  by_fold={str(f): stats([r for r in rows if r["fold"] == f]) for f in range(5)})
    if "sample_phase" in rows[0]:
        result["by_phase"] = {phase: stats([r for r in rows if r["sample_phase"] == phase])
                              for phase in sorted({r["sample_phase"] for r in rows})}
    result["fold_mean_cosine_std"] = float(np.std([x["cosine_mean"] for x in result["by_fold"].values()], ddof=1))
    json_write(folder / "summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "full-ml", "publish", "train", "evaluate", "summarize"))
    parser.add_argument("--name", default="peptide-raman-cv5-v1")
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--fold", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--assemble-only", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument("--no-metadata", action="store_true",
                        help="Run the matched SEAM control without measurement metadata.")
    args = parser.parse_args()
    if args.no_metadata and args.stage not in ("train", "evaluate", "summarize"):
        parser.error("--no-metadata uses the existing folds for train, evaluate or summarize")
    args.model = NO_METADATA_MODEL if args.no_metadata else MODEL
    args.results_dir = ROOT / "results" / (args.name + ("-no-metadata" if args.no_metadata else ""))
    if not args.name.startswith("peptide-raman-") or Path(args.name).name != args.name:
        parser.error("--name must be a simple peptide-raman-* dataset name")
    {"prepare": prepare, "full-ml": full_ml, "publish": publish, "train": train, "evaluate": evaluate,
     "summarize": summarize}[args.stage](args)


if __name__ == "__main__":
    main()
