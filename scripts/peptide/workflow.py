#!/usr/bin/env python3
"""Launch peptide adaptation using the existing HARMONY and Vib2Mol trainers.

Train six direct Stage-A models separately, select validation checkpoints,
build strict Full-ML inputs, then adapt HarmoNet and native Vib2Mol-v1.
Use --print-only to inspect any command before launching it.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.peptide import vib2mol_python
from scripts.peptide.build_stage_a import atomic_json

MODEL = "equiformer_v3_l6_c128_d6"
TASKS = ("energy", "forces", "Hi", "Hij", "dedipole", "depolar")
EF_DS = "peptide-stage-a-ef-v1"
TENSOR_DS = "peptide-stage-a-tensors-v1"
RAMAN_DS = "peptide-raman-stage-a-v1"
FULLML_DS = "peptide-raman-fullml-v1"
SEAM_MODEL = "harmonet_graph_crossattn_all_heavy_nodes_seam"


def deployment():
    return json.loads((ROOT / "harmony_mcp/deployment.json").read_text())


def stage_a_dataset(task):
    return EF_DS if task in {"energy", "forces"} else TENSOR_DS


def stage_a_settings():
    """Read the QMe14S schedule with a peptide-sized batch; no CLI duplicates."""
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    return {**config["defaults"], **config["peptide_stage_a"]}


def checked(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def run(command, cwd, print_only):
    command = [str(arg) for arg in command]
    print(f"cd {shlex.quote(str(cwd))} && {shlex.join(command)}", flush=True)
    if not print_only:
        subprocess.run(command, cwd=cwd, check=True)


def require_stage_a():
    # Aliases are published only for complete, non-smoke builds.
    parent = (ROOT / "datasets" / EF_DS).resolve().parent
    summary = json.loads((parent / "dataset_summary.json").read_text())
    if summary["status"] != "complete" or summary["smoke_only"]:
        raise ValueError("Run full build_stage_a.py --publish before training")
    if json.loads((parent / "extraction.json").read_text())["status"] != "complete":
        raise ValueError("Extraction is running; do not train against stale exports")
    return parent


def train_a(args):
    require_stage_a()
    tasks = TASKS if args.task == "all" else (args.task,)
    for task in tasks:
        ckpt = checked(ROOT / deployment()["checkpoints"][task])
        prefix = [sys.executable, "main.py"]
        if args.gpus > 1:
            prefix = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                      f"--nproc_per_node={args.gpus}", "main.py", "--ddp", "--find-unused-parameters"]
        command = prefix + ["--train", "--launch", "base", "--config", "peptide_stage_a",
                            "--model", MODEL, "--ds", stage_a_dataset(task), "--task", task,
                            "--grad-props", "--base-model-path", ckpt, "--base-model-strict",
                            "--batch-size", args.batch_size, "--epoch", args.epochs,
                            "--lr", args.lr, "--loss-weights", json.dumps({task: 1.0}),
                            "--lossfn", "smoothl1", "--grad-clip", 1.0,
                            "--seed", 624, "--device", args.device]
        run(command, ROOT, args.print_only)


def best_monitor_checkpoint(root, pattern=r"epoch\d+\.pth"):
    def monitored(directory):
        return [p for p in directory.glob("epoch*.pth") if re.fullmatch(pattern, p.name)]
    runs = [p for p in root.iterdir() if p.is_dir() and monitored(p)]
    if not runs:
        raise FileNotFoundError(f"No Monitor checkpoints under {root}")
    latest = max(runs, key=lambda p: p.name)
    candidates = monitored(latest)
    # Monitor saves only improvements; the last saved improvement is the best.
    return max(candidates, key=lambda p: int(re.search(r"\d+", p.stem).group()))


def select_a(args):
    parent = require_stage_a()
    paths = {task: str(best_monitor_checkpoint(
        ROOT / "checkpoints" / stage_a_dataset(task) / task / MODEL)) for task in TASKS}
    if not args.print_only:
        atomic_json(args.checkpoints, dict(
            checkpoints=paths, dataset_build=json.loads((parent / "build_signature.json").read_text()),
            selection="latest run per task; last validation-loss Monitor improvement",
            warning="Inspect paths before production; this command does not use test metrics."))
    print(json.dumps(paths, indent=2))


def full_ml(args):
    parent = require_stage_a()
    selection = json.loads(checked(args.checkpoints).read_text())
    current = json.loads((parent / "build_signature.json").read_text())
    if selection["dataset_build"] != current:
        raise ValueError("Selected Stage-A models refer to a different build")
    checkpoints = selection["checkpoints"]
    command = [sys.executable, "scripts/harmospec/build_full_ml_dataset.py",
               "--ds", RAMAN_DS, "--output-ds", FULLML_DS, "--device", args.device,
               "--splits", "train", "val", "test", "--batched-opt", "--opt-batch-size", args.batch_size,
               "--fmax", .02, "--raman-wavelength", 785, "--raman-fwhm", 12,
               "--ir-fwhm", 12, "--scale", .965]
    for flag, task in (("energy", "energy"), ("force", "forces"), ("Hi", "Hi"),
                       ("Hij", "Hij"), ("dd", "dedipole"), ("dp", "depolar")):
        command.extend([f"--{flag}-ckpt", checked(checkpoints[task])])
    run(command, ROOT, args.print_only)
    if not args.print_only:
        for name in ("split_plan.json", "grid.npy"):
            shutil.copy2(ROOT / "datasets" / RAMAN_DS / name, ROOT / "datasets" / FULLML_DS / name)


def train_b(args):
    for split in ("train", "val", "test"):
        checked(ROOT / "datasets" / FULLML_DS / f"{split}.lmdb")
    ckpt = checked(args.ckpt or ROOT / deployment()["checkpoints"]["harmonet"])
    command = [sys.executable, "main.py", "--train", "--launch", "regression",
               "--model", SEAM_MODEL, "--ds", FULLML_DS, "--task", "exp_raman",
               "--base-model-path", ckpt, "--base-model-strict", "--batch-size", args.batch_size,
               "--epoch", args.epochs, "--lr", args.lr, "--seed", 624, "--device", args.device]
    run(command, ROOT, args.print_only)


def evaluate_b(args):
    ckpt = checked(args.ckpt) if args.ckpt else best_monitor_checkpoint(
        ROOT / "checkpoints" / FULLML_DS / "exp_raman" / SEAM_MODEL)
    command = [sys.executable, "regression_eval.py", "--ckpt",
               checked(ROOT / deployment()["checkpoints"]["harmonet"]), ckpt,
               "--ds", FULLML_DS, "--task", "exp_raman", "--split", "test",
               "--sg-window", 14, "--sg-order", 3, "--device", args.device,
               "--save-dir", ROOT / "results/peptide-stage-b-v1"]
    run(command, ROOT, args.print_only)


def train_inverse(args):
    sibling = args.vib2mol_root.resolve()
    for split in ("train", "eval", "test"):
        checked(sibling / "datasets/vibench/peptide-raman-v1" / f"peptide-raman-v1_{split}.lmdb")
    manifest = json.loads((sibling / "datasets/vibench/peptide-raman-v1/manifest.json").read_text())
    if args.phase == "matching" and (args.batch_size < 2 or manifest["counts"]["train"] % args.batch_size == 1):
        raise ValueError("Native matching cannot use singleton batches; use --batch-size 8")
    if args.ckpt is not None:
        ckpt = checked(args.ckpt)
    elif args.phase == "matching":
        ckpt = checked(sibling / deployment()["vib2mol"]["checkpoints"]["best"])
    else:
        ckpt = best_monitor_checkpoint(
            sibling / "checkpoints/peptide-raman-v1/raman-kekule_smiles/vib2mol_matching_shared_mask",
            pattern=r"epoch\d+_recall\d+\.pth")
    # Two validation molecules cannot support native DDP matching: ranks
    # would receive singleton/empty batches with no contrastive negatives.
    command = [args.vib2mol_python.absolute(), "main.py", "--train",
               "--launch", args.phase, "--model", "vib2mol_matching_shared_mask",
               "--ds", "peptide-raman-v1", "--task", "raman-kekule_smiles",
               "--base-model-path", ckpt, "--batch-size", args.batch_size,
               "--epoch", args.epochs, "--lr", args.lr, "--num-workers", 2,
               "--seed", 624, "--device", args.device]
    if args.phase == "spt":
        command.append("--smiles-augment")
    run(command, sibling, args.print_only)


def status(args):
    path = args.build_root / "extraction.json"
    if not path.is_file():
        print(json.dumps(dict(status="not_started_or_indexing", build_root=str(args.build_root))))
        return
    report = json.loads(path.read_text())
    result = {key: report[key] for key in ("status", "completed", "requested", "filename_rejected")}
    result["counts"] = dict(Counter(row["status"] for row in report["results"]))
    result["snapshot_mtime"] = path.stat().st_mtime
    summary = args.build_root / "dataset_summary.json"
    result["assembly_complete"] = summary.is_file()
    if summary.is_file():
        result["datasets"] = json.loads(summary.read_text())
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-only", action="store_true")
    sub = parser.add_subparsers(dest="stage", required=True)
    a = sub.add_parser("train-a")
    a.add_argument("--task", choices=(*TASKS, "all"), default="all")
    a.add_argument("--gpus", type=int, default=1)
    settings = stage_a_settings()
    for command in (a, sub.add_parser("train-b"), sub.add_parser("train-inverse")):
        command.add_argument("--batch-size", type=int,
                             default=int(settings["batch_size"]) if command is a else 8,
                             help="Global batch size across all GPUs")
        command.add_argument("--epochs", type=int,
                             default=int(settings["epoch"]) if command is a else 200)
        command.add_argument("--lr", type=float,
                             default=float(settings["lr"]) if command is a else 1e-5)
        command.add_argument("--device", default="cuda:0")
    b = sub.choices["train-b"]
    b.add_argument("--ckpt", type=Path)
    evaluation = sub.add_parser("evaluate-b")
    evaluation.add_argument("--ckpt", type=Path)
    evaluation.add_argument("--device", default="cuda:0")
    inverse = sub.choices["train-inverse"]
    inverse.add_argument("--phase", choices=("matching", "spt"), required=True)
    inverse.add_argument("--ckpt", type=Path,
                         help="Default: pseudo generator for matching; latest peptide recall-best for spt")
    inverse.add_argument("--vib2mol-root", type=Path, default=ROOT.parent / "vib2mol-v1")
    inverse.add_argument("--vib2mol-python", type=Path, default=vib2mol_python())
    select = sub.add_parser("select-a")
    select.add_argument("--checkpoints", type=Path, default=ROOT / "datasets/peptide-stage-a-v1/selected_checkpoints.json")
    full = sub.add_parser("full-ml")
    full.add_argument("--checkpoints", type=Path, default=ROOT / "datasets/peptide-stage-a-v1/selected_checkpoints.json")
    full.add_argument("--batch-size", type=int, default=4)
    full.add_argument("--device", default="cuda:0")
    report = sub.add_parser("status")
    report.add_argument("--build-root", type=Path, default=ROOT / "datasets/peptide-stage-a-v1")
    args = parser.parse_args()
    if hasattr(args, "gpus") and (args.gpus < 1 or args.batch_size % args.gpus):
        parser.error("batch-size must be positive and divisible by gpus")
    if hasattr(args, "batch_size") and args.batch_size < 1:
        parser.error("batch-size must be positive")
    {"train-a": train_a, "select-a": select_a, "full-ml": full_ml,
     "train-b": train_b, "evaluate-b": evaluate_b,
     "train-inverse": train_inverse, "status": status}[args.stage](args)


if __name__ == "__main__":
    main()
