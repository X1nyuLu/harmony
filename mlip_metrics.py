#!/usr/bin/env python3
"""Evaluate trained EquiformerV3 / DetaNet checkpoints on QM9S / QMe14S.

Reports per-task MAE, RMSE, R² and absolute-error percentiles for each checkpoint.
Energy/force runs additionally report whole-molecule energy, per-atom energy,
and force-vector metrics.

Usage:
    # Single checkpoint
    python eval_pred.py \
        --ckpt checkpoints/qm9s/dedipole/equiformer_v3_l6_c128_d6_grad/2026-06-26-14-36-2ebc51/epoch274.pth \
        --task dedipole

    # Multiple checkpoints
    python eval_pred.py \
        --ckpt ckpt1.pth --task Hi \
        --ckpt ckpt2.pth --task Hij \
        --ckpt ckpt3.pth --task energy-forces

    # Override dataset / model name
    python eval_pred.py --ckpt ckpt.pth --task dedipole --ds qm9s --model equiformer_v3_l6_c128_d6_grad

    # Custom batch size and device
    python eval_pred.py --ckpt ckpt.pth --task dedipole --batch-size 64 --device cuda:1

    # Save finite component pairs for parity plots
    python mlip_metrics.py --ckpt ckpt.pth --task depolar --save-pairs-dir results/parity
"""
import argparse, os, sys, torch
import re
import numpy as np
from collections import defaultdict
from contextlib import nullcontext
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))

# ══════════════════════════════════════════════════════════════════════════════
#  TASK_META  (must match models/equiformerV3.py)
# ══════════════════════════════════════════════════════════════════════════════
TASK_META = {
    'energy':     {'l': 0, 'symmetric': True},
    'dipole':     {'l': 1, 'symmetric': True},
    'polar':      {'l': 2, 'symmetric': True},
    'quadrupole': {'l': 2, 'symmetric': True},
    'octapole':   {'l': 3, 'symmetric': True},
    'hyperpolar': {'l': 3, 'symmetric': True},
    'forces':     {'l': 1, 'symmetric': True},
    'Hi':         {'l': 2, 'symmetric': True},
    'Hij':        {'l': 2, 'symmetric': False},
    'dedipole':   {'l': 2, 'symmetric': False},
    'depolar':    {'l': 3, 'symmetric': False},
}


# ══════════════════════════════════════════════════════════════════════════════
#  Irreps → Cartesian conversion (from eval_pred.ipynb)
# ══════════════════════════════════════════════════════════════════════════════
from e3nn.io import CartesianTensor
import torch.nn as nn


class Irreps2Cartesian(nn.Module):
    """SO(3) irreps → Cartesian tensor converter (rank ≤ 3)."""

    def __init__(self):
        super().__init__()
        for key, formula in [
            ("l2",  "ij"),
            ("l2s", "ij=ji"),
            ("l3",  "ijk=ikj"),
            ("l3s", "ijk=jik=ikj"),
        ]:
            ct = CartesianTensor(formula)
            self.register_buffer(f"cob_{key}", ct.reduced_tensor_products().change_of_basis)

    def forward(self, irreps, l, symmetric=True):
        if l <= 1:
            return irreps

        if l == 2:
            cob = self.cob_l2s if symmetric else self.cob_l2
            if symmetric:
                irreps = torch.cat([irreps.narrow(1, 0, 1), irreps.narrow(1, 4, 5)], dim=1)
            return torch.einsum("ni,ijk->njk", irreps, cob)

        if l == 3:
            cob = self.cob_l3s if symmetric else self.cob_l3
            if symmetric:
                irreps = torch.cat([irreps.narrow(1, 0, 3), irreps.narrow(1, 11, 7)], dim=1)
            return torch.einsum("ni,ijkl->njkl", irreps, cob)

        raise ValueError(f"Unsupported l={l}")


def l3convert(x: torch.Tensor) -> torch.Tensor:
    """(N, 3, 6) upper-triangular packed → (N, 3, 3, 3) full Cartesian."""
    if x.shape[-1] == 6:
        res = torch.zeros(len(x), 3, 3, 3, dtype=x.dtype, device=x.device)
        row_id, col_id = torch.tril_indices(3, 3)
        res[:, :, row_id, col_id] = x
        res = res + torch.triu(res.permute(0, 1, 3, 2), diagonal=1)
        return res
    elif x.shape[-1] == 3:
        return x
    else:
        raise ValueError(f"invalid last dim for l3 tensor: {x.shape[-1]}")


# ══════════════════════════════════════════════════════════════════════════════
#  Model loading
# ══════════════════════════════════════════════════════════════════════════════
import models
from utils.checkpoints import checkpoint_info, load_weights


def load_model(ckpt_path, task, model_name=None, device="cuda:0"):
    """Load a model from checkpoint. Infers model_name and grad_props from path."""
    info = checkpoint_info(ckpt_path)
    model_name = model_name or info.get("model_name")

    if model_name is None:
        # Path convention: checkpoints/{ds}/{task}/{model_name}/{timestamp}-{id}/epochN.pth
        parts = str(ckpt_path).replace("\\", "/").split("/")
        model_name = parts[parts.index("checkpoints") + 3]

    # Only derivative targets belong in grad_props. A joint energy-forces
    # model needs grad_props="forces", not the full task string.
    is_grad = model_name.endswith("_grad")
    grad_derived = {"forces", "Hi", "Hij", "dedipole", "depolar"}
    grad_tasks = [name for name in task.split("-") if name in grad_derived]
    grad_props = "-".join(grad_tasks) if is_grad and grad_tasks else None

    model = models.build_model(model_name, task=task, grad_props=grad_props).to(device)

    state = load_weights(ckpt_path, device, task=task, model_name=model_name)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=bool(info))
    if missing:
        print(f"  ⚠ missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"  ⚠ unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    return model, model_name


# ══════════════════════════════════════════════════════════════════════════════
#  DataLoader
# ══════════════════════════════════════════════════════════════════════════════
from torch_geometric.loader import DataLoader
from utils.dataloader import QM9SDataset, QMe14SDataset


def build_dataloader(
    ds_name, split="test", batch_size=32, num_workers=1,
    max_samples=None, seed=42,
):
    build_fn = {
        "qm9s": QM9SDataset,
        "qme14s-sp": QMe14SDataset,
        "qme14s-opt": QMe14SDataset,
        "qme14s-md": QMe14SDataset,
        "qme14s-diff": QMe14SDataset,
    }.get(ds_name, QM9SDataset)

    dataset_path = f"datasets/{ds_name}/{split}.lmdb"
    dataset = build_fn(dataset_path)
    full_size = len(dataset)
    if max_samples is not None and max_samples < full_size:
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(full_size, generator=generator)[:max_samples].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    suffix = f", sampled from {full_size}" if len(dataset) != full_size else ""
    print(f"DataLoader: {dataset_path}  ({len(dataset)} samples{suffix}, bs={batch_size})")
    return loader


# ══════════════════════════════════════════════════════════════════════════════
#  Inference
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def run_inference_direct(model, dataloader, tasks, device, irreps2cart):
    """Direct model inference (irreps → irreps2cart)."""
    model.eval()
    all_preds = defaultdict(list)
    all_tgts = defaultdict(list)
    all_natoms = []

    for batch in tqdm(dataloader, desc="Inference [direct]"):
        batch = batch.to(device)
        output = model(batch, return_loss=False)
        all_natoms.append(batch.natoms.detach().cpu().reshape(-1))

        for t in tasks:
            if t not in output:
                continue
            meta = TASK_META[t]
            preds = irreps2cart(
                output[t].detach(), l=meta["l"], symmetric=meta["symmetric"]
            ).cpu()
            all_preds[t].append(preds)

            # Convert packed targets to Cartesian to match irreps2cart output
            meta = TASK_META[t]
            if t == 'depolar':
                all_tgts[t].append(l3convert(batch[t]).cpu())
            elif t == 'polar':
                # polar is stored as (N, 6) packed (xx,xy,yy,xz,yz,zz) in LMDB
                # irreps2cart outputs (N, 3, 3) Cartesian — need to match
                from utils.dataloader import l2convert
                all_tgts[t].append(l2convert(batch[t]).cpu())
            elif meta['l'] >= 2 and batch[t].shape[-1] != 9:
                # Catch any other packed-format l=2+ tensors
                from utils.dataloader import l2convert
                all_tgts[t].append(l2convert(batch[t]).cpu())
            else:
                all_tgts[t].append(batch[t].cpu())

    return (
        {t: torch.cat(v, dim=0) for t, v in all_preds.items()},
        {t: torch.cat(v, dim=0) for t, v in all_tgts.items()},
        torch.cat(all_natoms, dim=0),
    )


def run_inference_grad(model, dataloader, tasks, device, irreps2cart):
    """Grad model inference (autograd produces Cartesian, no irreps2cart)."""
    import gc
    model.eval()
    all_preds = defaultdict(list)
    all_tgts = defaultdict(list)
    all_natoms = []

    for i, batch in enumerate(tqdm(dataloader, desc="Inference [grad]")):
        batch = batch.to(device)
        output = model(batch, return_loss=False)
        all_natoms.append(batch.natoms.detach().cpu().reshape(-1))

        for t in tasks:
            if t not in output:
                continue
            all_preds[t].append(output[t].detach().cpu())
            all_tgts[t].append(batch[t].cpu())

        # Free intermediate tensors and autograd graph
        del output, batch
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()

    return (
        {t: torch.cat(v, dim=0) for t, v in all_preds.items()},
        {t: torch.cat(v, dim=0) for t, v in all_tgts.items()},
        torch.cat(all_natoms, dim=0),
    )


def run_inference(model, dataloader, tasks, device, irreps2cart):
    """Dispatch to direct or grad inference based on model type.
    EqV3 uses grad_props, DetaNet uses grad_type."""
    is_grad = (getattr(model, "grad_props", None) is not None or
               getattr(model, "grad_type", None) is not None)
    if is_grad:
        return run_inference_grad(model, dataloader, tasks, device, irreps2cart)
    else:
        return run_inference_direct(model, dataloader, tasks, device, irreps2cart)


# ══════════════════════════════════════════════════════════════════════════════
#  Evaluation
# ══════════════════════════════════════════════════════════════════════════════
def _regression_metrics(y, p):
    """Scalar regression metrics plus absolute-error distribution."""
    y = np.asarray(y).reshape(-1)
    p = np.asarray(p).reshape(-1)
    finite = np.isfinite(y) & np.isfinite(p)
    y, p = y[finite], p[finite]
    if not len(y):
        return {}
    abs_error = np.abs(p - y)
    return {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(root_mean_squared_error(y, p)),
        "r2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
        "ae_p50": float(np.percentile(abs_error, 50)),
        "ae_p90": float(np.percentile(abs_error, 90)),
        "ae_p95": float(np.percentile(abs_error, 95)),
        "ae_p99": float(np.percentile(abs_error, 99)),
        "ae_max": float(abs_error.max()),
    }


def evaluate(preds, tgts, tasks, natoms=None):
    """Compute component metrics and energy/force-specific diagnostics."""
    results = {}
    for task in tasks:
        if task not in preds:
            continue
        p_tensor = preds[task]
        y_tensor = tgts[task]
        n = min(p_tensor.numel(), y_tensor.numel())
        results[task] = _regression_metrics(
            y_tensor.reshape(-1)[:n].numpy(),
            p_tensor.reshape(-1)[:n].numpy(),
        )

        if task == "energy" and natoms is not None:
            p_mol = p_tensor.reshape(-1).numpy()
            y_mol = y_tensor.reshape(-1).numpy()
            atom_count = natoms.reshape(-1).numpy()
            n_mol = min(len(p_mol), len(y_mol), len(atom_count))
            results["energy_per_atom"] = _regression_metrics(
                y_mol[:n_mol] / atom_count[:n_mol],
                p_mol[:n_mol] / atom_count[:n_mol],
            )

        if task == "forces" and p_tensor.shape[-1] == 3:
            vector_error = torch.linalg.vector_norm(p_tensor - y_tensor, dim=-1).numpy()
            results["force_vector_error"] = {
                "n": int(vector_error.size),
                "mae": float(vector_error.mean()),
                "rmse": float(np.sqrt(np.mean(vector_error ** 2))),
                "r2": float("nan"),
                "ae_p50": float(np.percentile(vector_error, 50)),
                "ae_p90": float(np.percentile(vector_error, 90)),
                "ae_p95": float(np.percentile(vector_error, 95)),
                "ae_p99": float(np.percentile(vector_error, 99)),
                "ae_max": float(vector_error.max()),
            }
    return results


def print_results(label, task_str, results):
    """Pretty-print central metrics and tail errors."""
    units = {
        "energy": "eV/molecule",
        "energy_per_atom": "eV/atom",
        "forces": "eV/A (component)",
        "force_vector_error": "eV/A (vector norm)",
    }
    print(f"\n{'=' * 88}")
    print(f"  Model:  {label}")
    print(f"  Tasks:  {task_str}")
    print(f"{'=' * 88}")
    for task, metrics in results.items():
        unit = units.get(task, "label units")
        r2 = metrics.get("r2", float("nan"))
        print(
            f"  [{task:>18s}] MAE={metrics['mae']:.6g}  "
            f"RMSE={metrics['rmse']:.6g}  R²={r2:.6g}  ({unit}, n={metrics['n']})"
        )
        print(
            f"  {'':>20s} |err| P50={metrics['ae_p50']:.6g}  "
            f"P90={metrics['ae_p90']:.6g}  P95={metrics['ae_p95']:.6g}  "
            f"P99={metrics['ae_p99']:.6g}  max={metrics['ae_max']:.6g}"
        )
    if not results:
        print("  (no tasks evaluated)")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Evaluate model checkpoints on QM9S / QMe14S")
    parser.add_argument("--ckpt", nargs="+", required=False, help="Checkpoint path(s)", default=['checkpoints/qme14s-sp/polar/equiformer_v3_l6_c128_d6/2026-07-05-06-56-8d4664/epoch193.pth'])
    parser.add_argument("--task", nargs="+", required=False, help="Task per checkpoint (same length as --ckpt)", default=['polar'])
    parser.add_argument("--ds", nargs="+", default=None, help="Dataset name(s) per checkpoint (inferred from path if omitted)")
    parser.add_argument("--model", nargs="+", default=None, help="Model name(s) per checkpoint (inferred from path if omitted)")
    parser.add_argument("--label", nargs="+", default=None, help="Display label per checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test",
                        help="Dataset split to evaluate; model is always in eval mode")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Reproducibly sample at most this many structures")
    parser.add_argument("--seed", type=int, default=42, help="Seed for --max-samples")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--save-pairs-dir", default=None,
                        help="Optional directory for compressed target/prediction component pairs")
    args = parser.parse_args()

    n_ckpts = len(args.ckpt)
    if len(args.task) != n_ckpts:
        parser.error(
            f"--task length ({len(args.task)}) must match --ckpt ({n_ckpts}).\n"
            f"Usage: python mlip_metrics.py --ckpt A B --task X Y"
        )
    for opt_name in ["ds", "model", "label"]:
        opt_val = getattr(args, opt_name)
        if opt_val and len(opt_val) != n_ckpts:
            parser.error(f"--{opt_name} length ({len(opt_val)}) must match --ckpt ({n_ckpts})")

    device = torch.device(args.device)
    irreps2cart = Irreps2Cartesian().to(device)

    # Generate unique labels (avoid collision when same model_name + different tasks)
    labels = []
    for i in range(n_ckpts):
        if args.label:
            labels.append(args.label[i])
        else:
            if args.model:
                mn = args.model[i]
            elif info := checkpoint_info(args.ckpt[i]):
                mn = info["model_name"]
            else:
                parts = args.ckpt[i].replace("\\", "/").split("/")
                mn = parts[parts.index("checkpoints") + 3]
            labels.append(f"{mn} ({args.task[i]})")

    # Group checkpoints by dataset to build one DataLoader per dataset
    ds_groups = defaultdict(list)  # ds_name → [(idx, ckpt, task, model_name, label)]
    for i in range(n_ckpts):
        ckpt = args.ckpt[i]
        task = args.task[i]
        info = checkpoint_info(ckpt)
        if info:
            default_ds = "qme14s-sp" if task in {"energy", "forces"} else "qme14s-opt"
            ds_name = args.ds[i] if args.ds else default_ds
            model_name = args.model[i] if args.model else info["model_name"]
        else:
            parts = ckpt.replace("\\", "/").split("/")
            ckpt_root = parts.index("checkpoints")
            ds_name = args.ds[i] if args.ds else parts[ckpt_root + 1]
            model_name = args.model[i] if args.model else parts[ckpt_root + 3]
        ds_groups[ds_name].append((i, ckpt, task, model_name, labels[i]))

    # Collect all preds/tgts per dataset for potential Hessian combination
    all_ds_preds = defaultdict(dict)  # ds_name → label → {task: tensor}
    all_ds_tgts  = defaultdict(dict)

    # Process each dataset group
    for ds_name, entries in ds_groups.items():
        print(f"\n{'━' * 60}")
        print(f"  Dataset: {ds_name}")
        print(f"{'━' * 60}")

        loader = build_dataloader(
            ds_name, split=args.split, batch_size=args.batch_size,
            num_workers=args.num_workers, max_samples=args.max_samples, seed=args.seed,
        )

        for idx, ckpt, task, model_name, label in entries:
            print(f"\n--- Loading: {label} ---")
            print(f"    ckpt:  {ckpt}")
            print(f"    model: {model_name}")
            print(f"    task:  {task}")

            model, _ = load_model(ckpt, task, model_name, device)
            tasks = task.split("-")

            preds, tgts, natoms = run_inference(model, loader, tasks, device, irreps2cart)
            results = evaluate(preds, tgts, tasks, natoms=natoms)
            print_results(label, task, results)

            if args.save_pairs_dir:
                output_dir = os.path.abspath(args.save_pairs_dir)
                os.makedirs(output_dir, exist_ok=True)
                safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
                for task_name in tasks:
                    if task_name not in preds:
                        continue
                    prediction = preds[task_name].numpy().reshape(-1)
                    target = tgts[task_name].numpy().reshape(-1)
                    n_values = min(len(prediction), len(target))
                    finite = np.isfinite(prediction[:n_values]) & np.isfinite(target[:n_values])
                    pair_path = os.path.join(output_dir, f"{safe_label}_{task_name}.npz")
                    np.savez_compressed(
                        pair_path,
                        target=target[:n_values][finite].astype(np.float32),
                        prediction=prediction[:n_values][finite].astype(np.float32),
                        dataset=np.asarray(ds_name), split=np.asarray(args.split),
                        task=np.asarray(task_name), checkpoint=np.asarray(ckpt),
                    )
                    print(f"  component pairs -> {pair_path} ({int(finite.sum())} finite values)")

            all_ds_preds[ds_name][label] = preds
            all_ds_tgts[ds_name][label] = tgts

        # ── Combined Hessian evaluation (Hi + Hij → Hessian) ──────────
        hi_labels = [l for l in all_ds_preds[ds_name]
                     if "Hi" in all_ds_preds[ds_name][l] and "Hij" not in all_ds_preds[ds_name][l]]
        hij_labels = [l for l in all_ds_preds[ds_name]
                      if "Hij" in all_ds_preds[ds_name][l]]

        if hi_labels and hij_labels:
            hi_label = hi_labels[0]
            hij_label = hij_labels[0]

            hess_preds = torch.cat([
                all_ds_preds[ds_name][hi_label]["Hi"],
                all_ds_preds[ds_name][hij_label]["Hij"],
            ], dim=0)
            hess_tgts = torch.cat([
                all_ds_tgts[ds_name][hi_label]["Hi"],
                all_ds_tgts[ds_name][hij_label]["Hij"],
            ], dim=0)

            hess_results = evaluate({"Hessian": hess_preds}, {"Hessian": hess_tgts}, ["Hessian"])
            print_results("Hessian (Hi+Hij)", "Hessian", hess_results)


if __name__ == "__main__":
    main()
