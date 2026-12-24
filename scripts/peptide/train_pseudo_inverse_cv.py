"""Train native Vib2Mol on fold-specific pseudo Raman, then on experimental Raman."""

import argparse
import fcntl
import json
import re
import subprocess
from itertools import batched
from pathlib import Path

import torch
from tqdm import tqdm

from scripts.peptide import vib2mol_python
from scripts.peptide.build_pseudo import file_hash, normalize, unchanged_json
from scripts.peptide.build_stage_a import atomic_json, digest, write_lmdb
from scripts.peptide.export_vib2mol import ROOT, read_records
from scripts.peptide.workflow import best_monitor_checkpoint


V1 = ROOT.parent / "vib2mol-v1"
DATA = ROOT / "datasets"
NATIVE = V1 / "datasets/vibench"
SOURCE = NATIVE / "peptide_pseudo_achiral"
CACHE = DATA / "peptide-augmentation-v1-fullml_molecule_cache"
MODEL = "vib2mol_matching_shared_mask"
TASK = "raman-kekule_smiles-formula"
BASE = V1 / "checkpoints/vbmols_pseudo_both/ir-raman-kekule_smiles-formula" / MODEL / "2026-09-28-02-36-8b58e2/epoch965_acc85.pth"
EXPECTED = {"train": 27008, "eval": 3020}
PSEUDO_TRAIN_COUNTS = {2: 228, 3: 3709, 4: 23071}
LENGTH_REPEATS = {2: 10, 3: 2, 4: 1}


def render_split(split, excluded, teacher, teacher_path, collater, conditions, signature, device, mixed=False):
    from scripts.harmospec.build_full_ml_dataset import canonical_smiles, molecule_key
    from scripts.harmospec.predict_smiles import graph_sample
    from utils.spectral_postprocessing import smooth_prediction
    import numpy as np

    records = read_records(SOURCE / f"{SOURCE.name}_{split}.lmdb")
    eligible = (row for row in records if row["identity"] not in excluded)
    with tqdm(total=EXPECTED[split], desc=f"Pseudo Raman ({split})") as progress:
        for group in batched(eligible, 32):
            samples = []
            for row in group:
                smiles = canonical_smiles({"smiles": row["source_kekule_smiles"]})
                key = row["fullml_molecule_key"]
                if molecule_key(smiles) != key:
                    raise ValueError(f"Stage A identity mismatch: {key}")
                with np.load(CACHE / f"{key}.npz", allow_pickle=False) as cache:
                    if (str(cache["signature"].item()) != signature or
                            str(cache["canonical_smiles"].item()) != smiles or
                            not bool(cache["valid"]) or not bool(cache["optimization_converged"])):
                        raise ValueError(f"Incompatible Stage A cache: {key}")
                    metadata, mask = conditions[int(key, 16) % len(conditions)]
                    sample = graph_sample(smiles, cache, 1, {}, collater)
                    sample.metadata_record = metadata
                    samples.append(sample)
                    row.update(raman_mask=mask, metadata_record=metadata)
            with torch.inference_mode():
                pred = teacher(collater(samples).to(device), return_loss=False)["hidden_states"].cpu().numpy()
            for row, spectrum in zip(group, smooth_prediction(pred, 14, 3), strict=True):
                row.update(raman=normalize(spectrum, row["raman_mask"]),
                           input_contract=("Raman; formula optional" if mixed else TASK), pseudo_harmonet=str(teacher_path))
                yield row
            progress.update(len(group))


def prepare_pseudo(fold_dir, out, teacher_path, device, mixed=False):
    from regression_eval import load_model
    from utils.metadata import MetadataCollater

    cohort = fold_dir.name.rsplit("-fold", 1)[0]
    excluded = {row["identity"] for row in json.loads((DATA / cohort / "records.json").read_text())}
    collater = MetadataCollater(fold_dir)
    fields = [*collater.schema_categorical_fields, *collater.schema_continuous_fields,
              "metadata_availability", "metadata_inferred", "processing_flags"]
    conditions = [({k: r[k] for k in fields if k in r}, r["mask"])
                  for r in read_records(fold_dir / "train.lmdb")]
    signature = json.dumps(json.loads((CACHE / "pipeline_signature.json").read_text()), sort_keys=True)
    protocol = dict(version=1, teacher=str(teacher_path), teacher_sha256=file_hash(teacher_path),
                    stage_a=digest(signature), excluded=sorted(excluded), sg=[14, 3],
                    fold_train_sha256=file_hash(fold_dir / "train.lmdb"),
                    sources={s: file_hash(SOURCE / f"{SOURCE.name}_{s}.lmdb") for s in EXPECTED})
    if mixed:
        protocol.update(version=2, phase_sampling="fold training records, hashed by molecule",
                        train_repeats_by_length={str(k): n for k, n in LENGTH_REPEATS.items()})
    out.mkdir(exist_ok=True)
    unchanged_json(out / "protocol.json", protocol)
    model = None
    counts = {}
    for split, expected in EXPECTED.items():
        path = out / f"{out.name}_{split}.lmdb"
        if not path.exists() and model is None:
            model = load_model(teacher_path, torch.device(device))
        rows = render_split(split, excluded, model, teacher_path, collater, conditions, signature, device, mixed)
        if mixed and split == "train":
            # Temper the 228:3709:23071 imbalance without discarding longer peptides.
            rows = (r for r in rows for _ in range(LENGTH_REPEATS[len(r["sequence"])]))
            expected = sum(n * LENGTH_REPEATS[k] for k, n in PSEUDO_TRAIN_COUNTS.items())
        count = write_lmdb(path, rows, digest(json.dumps(protocol, sort_keys=True) + split))
        if count != expected:
            raise ValueError(f"{split}: expected {expected}, got {count}")
        counts[split] = count
    atomic_json(out / "manifest.json", dict(counts=counts, status="complete", task=("raman; optional formula" if mixed else TASK)))


def link(path, target):
    if not path.is_symlink() and not path.exists():
        path.symlink_to(target)
    if not path.samefile(target):
        raise FileExistsError(path)


def train(ds, base, epochs, batch, lr, device, work, task=TASK, *, launch="spt"):
    # Each marker belongs to a single dataset and the exact training settings.
    command = [str(vib2mol_python()), "-u", "main.py", "--train",
               "--launch", launch, "--model", MODEL, "--ds", ds, "--task", task,
               "--base-model-path", str(base), "--epoch", str(epochs), "--batch-size", str(batch),
               "--lr", str(lr), "--mask-prob", "0.45", "--smiles-augment", "--seed", "624",
               "--num-workers", "0"]
    unchanged_json(work / f"{ds}.command.json", command)
    marker = work / f"{ds}.best.json"
    if marker.exists():
        best = Path(json.loads(marker.read_text())["checkpoint"])
        if not best.is_file():
            raise FileNotFoundError(best)
        print(f"Reusing {best}", flush=True)
        return best
    parent = V1 / "checkpoints" / ds / task / MODEL
    previous = set(parent.glob("*"))
    subprocess.run(command + ["--device", device], cwd=V1, check=True)
    # The native trainer writes the plain epoch checkpoint after normal or early stopping.
    completed = [p for p in set(parent.glob("*")) - previous
                 if any(re.fullmatch(r"epoch\d+\.pth", f.name) for f in p.glob("epoch*.pth"))]
    if len(completed) != 1:
        raise RuntimeError(f"{ds}: expected one completed native training run under {parent}")
    # Native trainers retain checkpoints only when their validation metric improves.
    metric = "recall" if launch == "matching" else "acc"
    best = max(completed[0].glob(f"epoch*_{metric}*.pth"), key=lambda p: int(re.match(r"epoch(\d+)", p.name)[1]))
    atomic_json(marker, {"checkpoint": str(best)})
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--include-solution", action="store_true")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build or verify this fold's pseudo Raman LMDBs and exit before training.")
    parser.add_argument("--conditioning", choices=("formula", "raman-only", "both"), default="formula")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pseudo-epochs", type=int, default=1000)
    parser.add_argument("--pseudo-batch-size", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.pseudo_epochs, args.pseudo_batch_size) < 1:
        parser.error("epochs and batch size must be positive")
    fold = args.fold
    mixed = args.include_solution
    if not mixed and args.conditioning != "formula":
        parser.error("Use --include-solution for the two-condition experiment")
    cohort = "peptide-raman-powder-solution-cv5-v1" if mixed else "peptide-raman-cv5-v1"
    fold_dir = DATA / f"{cohort}-fold{fold}"
    if mixed:
        evaluated = ROOT / "results" / cohort / f"fold{fold}/test_checkpoint.json"
        teacher = ROOT / json.loads(evaluated.read_text())["checkpoint"]
        if teacher.parent.parent.parent.parent.name != fold_dir.name or not teacher.is_file():
            raise ValueError(f"Unexpected forward checkpoint: {teacher}")
    else:
        teacher = best_monitor_checkpoint(ROOT / "checkpoints" / fold_dir.name / "exp_raman" /
                                          "harmonet_graph_crossattn_all_heavy_nodes_seam")
    suffix = ("powder_solution_" if mixed else "") + f"cv5_v1_fold{fold}"
    work_root = "vib2mol-peptide-pseudo-mixed-cv5" if mixed else "vib2mol-peptide-pseudo-cv5"
    work = DATA / work_root / f"fold{fold}"
    real_source = (DATA / "vib2mol-peptide-cv5" if mixed else NATIVE) / f"peptide_raman_{suffix}"
    pseudo = work / f"peptide_pseudo_{suffix}"
    real = work / f"peptide_real_after_pseudo_{suffix}"
    modes = ["formula", "raman-only"] if args.conditioning == "both" else [args.conditioning]
    inputs = [CACHE / "pipeline_signature.json", fold_dir / "train.lmdb",
              *(SOURCE / f"{SOURCE.name}_{s}.lmdb" for s in EXPECTED)]
    if not args.prepare_only:
        inputs.extend([BASE, *(real_source / f"{real_source.name}_{s}.lmdb" for s in ("train", "eval", "test"))])
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    print(f"Fold {fold}: {teacher} (SG 14,3) -> {pseudo}", flush=True)
    if not args.prepare_only:
        print(f"{BASE} -> {pseudo.name} ({args.pseudo_epochs} epochs) -> {real.name} (200 epochs)\n"
              f"Conditioning: {modes}; real data: {real_source}", flush=True)
    if args.dry_run:
        return
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable for {args.device}")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "train.lock").open("a") as lock:
        print(f"Waiting for fold {fold} dataset preparation lock", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare_pseudo(fold_dir, pseudo, teacher, args.device, mixed)
        if args.prepare_only:
            print(f"Pseudo Raman ready: {pseudo / 'manifest.json'}", flush=True)
            return
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()
        real.mkdir(exist_ok=True)
        for split in ("train", "eval", "test"):
            link(real / f"{real.name}_{split}.lmdb", real_source / f"{real_source.name}_{split}.lmdb")
        for ds in (pseudo, real):
            link(NATIVE / ds.name, ds)
    for mode in modes:
        task = TASK if mode == "formula" else "raman-kekule_smiles"
        run = work / mode if mixed else work
        run.mkdir(exist_ok=True)
        with (run / "conditioning.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"Fold {fold} ({mode}) is already training")
            print(f"Training fold {fold} ({mode})", flush=True)
            best = train(pseudo.name, BASE, args.pseudo_epochs, args.pseudo_batch_size, 1e-5, args.device, run, task)
            real_best = train(real.name, best, 200, 8, 5e-6, args.device, run, task)
            if mixed:
                subprocess.run([str(vib2mol_python()), str(Path(__file__).with_name("select_inverse_checkpoint.py").resolve()),
                                "--dataset", str(real), "--run", str(real_best.parent), "--conditioning", mode,
                                "--device", args.device, "--output", str(run / "selected.json")], cwd=V1, check=True)
            else:
                print(real_best, flush=True)


if __name__ == "__main__":
    main()
