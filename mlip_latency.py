#!/usr/bin/env python3
"""Benchmark inference time (seconds per molecule) for direct vs. gradient Hessian prediction.

Compares:
  - detanet_grad  (task=Hi / Hij)   — grad mode
  - detanet_direct (task=Hi / Hij)   — direct mode
  - equiformer_v3_l3_c32 (direct)    — EqV3 direct
  - equiformer_v3_l3_c32_grad (grad) — EqV3 grad

Reports wall-clock time per molecule (mean ± std) for batch sizes 1/4/16/64.

Usage:
    python benchmark_infer.py --device cuda:0
    python benchmark_infer.py --device cpu --batch-sizes 1 4
    python benchmark_infer.py --task Hij --rounds 50
"""
import gc, time, argparse, numpy as np, torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import radius_graph


# QM9S atom count distribution (116789 molecules, mean=18.0, std=2.9)
_QM9S_SIZE_WEIGHTS = [
    (3, 2), (4, 4), (5, 5), (6, 11), (7, 20), (8, 58), (9, 150),
    (10, 435), (11, 973), (12, 1996), (13, 3638), (14, 6083),
    (15, 9143), (16, 12302), (17, 15215), (18, 15480), (19, 16186),
    (20, 11008), (21, 11729), (22, 3941), (23, 5663), (24, 628),
    (25, 1723), (26, 52), (27, 315), (28, 0), (29, 29),
]
_QM9S_SIZES = np.array([s for s, w in _QM9S_SIZE_WEIGHTS])
_QM9S_WEIGHTS = np.array([w for s, w in _QM9S_SIZE_WEIGHTS], dtype=float)
_QM9S_WEIGHTS /= _QM9S_WEIGHTS.sum()
_QM9S_RNG = np.random.RandomState(0)  # fixed seed for reproducibility


def sample_qm9s_sizes(n):
    """Sample n molecule sizes from the QM9S distribution."""
    return _QM9S_RNG.choice(_QM9S_SIZES, size=n, p=_QM9S_WEIGHTS)

from models import build_model


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_molecule(n_atoms=18, r=5.0):
    """Create a synthetic QM9-like molecule (single-molecule batch)."""
    pos = torch.randn(n_atoms, 3) * 1.5
    edge_index = radius_graph(pos, r=r)
    natoms = torch.tensor([n_atoms])
    return Data(
        x=torch.randint(1, 7, (n_atoms,)),
        pos=pos,
        batch=torch.zeros(n_atoms, dtype=torch.long),
        edge_index=edge_index,
        natoms=natoms,
    )


def build_target(task, data):
    """Create a dummy target tensor matching the model output shape."""
    device = data.pos.device
    N = data.pos.shape[0]
    E = data.edge_index.shape[1]
    if task == 'Hi':
        return torch.randn(N, 3, 3, device=device)
    elif task == 'Hij':
        return torch.randn(E, 9, device=device)
    elif task == 'forces':
        return torch.randn(N, 3, device=device)
    elif task == 'dedipole':
        return torch.randn(N, 3, 3, device=device)
    else:
        raise ValueError(f"Unknown task: {task}")


def bench(model, loader, rounds, device, tag):
    """Run inference (direct) and return (mean_time_per_molecule, std)."""
    model.eval()
    times = []

    # Warmup
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch, return_loss=False)

    # Timed rounds
    for _ in range(rounds):
        for batch in loader:
            batch = batch.to(device)
            n_atoms = batch.natoms.sum().item()

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                out = model(batch, return_loss=False)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            times.append((t1 - t0) / n_atoms)

    times = np.array(times[3:])  # drop warmup
    return times.mean(), times.std()


def bench_grad(model, loader, rounds, device, tag, task):
    """Run forward (gradient prediction) and return per-molecule time.
    Keeps grad enabled — model uses torch.autograd.grad internally.
    Attaches target to each batch so the model can compute derived properties."""
    model.eval()
    times = []

    # Warmup (no torch.no_grad — autograd must work)
    for batch in loader:
        batch = batch.to(device)
        batch[task] = build_target(task, batch)
        out = model(batch, return_loss=False)

    # Timed rounds
    for _ in range(rounds):
        for batch in loader:
            batch = batch.to(device)
            n_atoms = batch.natoms.sum().item()
            batch[task] = build_target(task, batch)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            out = model(batch, return_loss=False)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            times.append((t1 - t0) / n_atoms)

    times = np.array(times[3:])  # drop warmup
    return times.mean(), times.std()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Benchmark inference time per molecule')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--task', default='dedipole', choices=['Hi', 'Hij', 'forces', 'dedipole'])
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 4, 16, 64])
    parser.add_argument('--rounds', type=int, default=30, help='Timed rounds (after 3 warmup)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    # ── Build models ─────────────────────────────────────────────────────
    configs = [
        # tag,                     model_name,                       grad_mode
        ('DetaNet grad',           'detanet_grad',                    True),
        ('DetaNet direct',         'detanet_direct',                  False),
        # Path A: lmax=3, depth=3, scale C
        ('L3-C32-D3 direct',       'equiformer_v3_l3_c32_d3',        False),
        ('L3-C32-D3 grad',         'equiformer_v3_l3_c32_d3_grad',   True),
        ('L3-C64-D3 direct',       'equiformer_v3_l3_c64_d3',        False),
        ('L3-C64-D3 grad',         'equiformer_v3_l3_c64_d3_grad',   True),
        ('L3-C128-D3 direct',      'equiformer_v3_l3_c128_d3',       False),
        ('L3-C128-D3 grad',        'equiformer_v3_l3_c128_d3_grad',  True),
        # Path A: lmax=3, C=128, scale depth
        ('L3-C128-D4 direct',      'equiformer_v3_l3_c128_d4',       False),
        ('L3-C128-D4 grad',        'equiformer_v3_l3_c128_d4_grad',  True),
        ('L3-C128-D5 direct',      'equiformer_v3_l3_c128_d5',       False),
        ('L3-C128-D5 grad',        'equiformer_v3_l3_c128_d5_grad',  True),
        ('L3-C128-D6 direct',      'equiformer_v3_l3_c128_d6',       False),
        ('L3-C128-D6 grad',        'equiformer_v3_l3_c128_d6_grad',  True),
        # Path B: C=128, depth=6, scale lmax
        ('L4-C128-D6 direct',      'equiformer_v3_l4_c128_d6',       False),
        ('L4-C128-D6 grad',        'equiformer_v3_l4_c128_d6_grad',  True),
        ('L5-C128-D6 direct',      'equiformer_v3_l5_c128_d6',       False),
        ('L5-C128-D6 grad',        'equiformer_v3_l5_c128_d6_grad',  True),
        ('L6-C128-D6 direct',      'equiformer_v3_l6_c128_d6',       False),
        ('L6-C128-D6 grad',        'equiformer_v3_l6_c128_d6_grad',  True),
    ]

    # ── Pre-build shared datasets & dataloaders (same for all models) ──────
    # No targets attached — direct models must not see targets (DetaNet
    # computes loss whenever target is present, ignoring return_loss).
    # Grad models attach targets per-batch inside bench_grad.
    loaders = {}
    for bs in args.batch_sizes:
        N_MOLS = max(64, bs * 4)
        sizes = sample_qm9s_sizes(N_MOLS)
        mols = [make_molecule(n_atoms=int(s)) for s in sizes]
        loaders[bs] = DataLoader(mols, batch_size=bs, shuffle=False)

    for tag, model_name, grad_mode in configs:
        try:
            m = build_model(model_name, task=args.task,
                            grad_props=args.task if grad_mode else None)
        except Exception as e:
            print(f'{tag:30s}  SKIP ({e})')
            continue
        m.to(device)
        m.eval()

        print(f'\n{"=" * 70}')
        print(f'{tag}  (model={model_name}, task={args.task})')
        print(f'{"=" * 70}')
        print(f'{"batch_size":>10s}  {"atoms/batch":>11s}  {"s/mol (mean±std)":>18s}  {"samples/s":>10s}')
        print(f'{"-" * 70}')

        for bs in args.batch_sizes:
            loader = loaders[bs]

            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            if grad_mode:
                mean, std = bench_grad(m, loader, args.rounds, device, tag, args.task)
            else:
                mean, std = bench(m, loader, args.rounds, device, tag)

            avg_atoms = np.mean([mol.pos.shape[0] for mol in loader.dataset])
            throughput = 1.0 / mean if mean > 0 else float('inf')

            print(f'{bs:10d}  {avg_atoms:10.1f}  {mean:15.6f}±{std:.6f}  {throughput:10.2f}')


if __name__ == '__main__':
    main()
