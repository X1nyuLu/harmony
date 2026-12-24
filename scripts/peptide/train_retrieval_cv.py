"""Fine-tune the native Vib2Mol Raman retrieval model on one mixed peptide fold."""
import argparse
import fcntl
import json

from scripts.peptide.train_pseudo_inverse_cv import DATA, MODEL, NATIVE, V1, link, train

BASE = (V1 / "checkpoints/vbmols_pseudo_both/ir-raman-kekule_smiles" / MODEL
        / "2026-09-26-09-56-e7fa5e/epoch995_recall94.pth")
TASK = "raman-kekule_smiles"


def check_inputs(source, batch_size):
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete dataset: {source}")
    for split in ("train", "eval"):
        path = source / f"{source.name}_{split}.lmdb"
        if not path.is_file():
            raise FileNotFoundError(path)
        # Native matching draws a different batch member as a hard negative.
        size = batch_size if split == "train" else 64
        n = manifest["counts"][split]
        if size < 2 or n < 2 or n % size == 1:
            raise ValueError(f"{source.name}/{split}: batch size {size} leaves a singleton ({n} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pseudo-epochs", type=int, default=500)
    parser.add_argument("--pseudo-batch-size", type=int, default=48)
    parser.add_argument("--real-epochs", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.pseudo_epochs, args.real_epochs) < 1:
        parser.error("Epoch counts must be positive")
    if not BASE.is_file():
        raise FileNotFoundError(BASE)
    suffix = f"powder_solution_cv5_v1_fold{args.fold}"
    mixed_fold = DATA / "vib2mol-peptide-pseudo-mixed-cv5" / f"fold{args.fold}"
    stages = [
        ("pseudo", mixed_fold / f"peptide_pseudo_{suffix}", args.pseudo_epochs, args.pseudo_batch_size, 1e-5),
        ("real", DATA / "vib2mol-peptide-cv5" / f"peptide_raman_{suffix}", args.real_epochs, 16, 5e-6),
    ]
    work = mixed_fold / "retrieval"
    print(f"Base: {BASE}", flush=True)
    for stage, source, epochs, batch, lr in stages:
        check_inputs(source, batch)
        print(f"{stage}: {source.name}, {epochs} epochs, batch {batch}, lr {lr:g}", flush=True)
    if args.dry_run:
        return
    work.mkdir(exist_ok=True)
    with (work / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base = BASE
        for stage, source, epochs, batch, lr in stages:
            # The native checkpoint path includes dataset, task and model, but omits launch.
            alias = work / f"peptide_retrieval_{stage}_{suffix}"
            alias.mkdir(exist_ok=True)
            for split in ("train", "eval", "test"):
                target = source / f"{source.name}_{split}.lmdb"
                if target.is_file():
                    link(alias / f"{alias.name}_{split}.lmdb", target)
            link(NATIVE / alias.name, alias)
            base = train(alias.name, base, epochs, batch, lr, args.device, work, TASK, launch="matching")
        print(f"Fold {args.fold} real-stage retrieval checkpoint: {base}", flush=True)


if __name__ == "__main__":
    main()
