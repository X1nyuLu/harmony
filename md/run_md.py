#!/usr/bin/env python3
"""CLI: SchNetPack MD (DetaNet-MD style) with this repo's checkpoints.

Recommended joint energy/forces + dipole example::

    python -m md.run_md \\
      --atoms md_runs/qme14s_sp_test/mol0.xyz \\
      --energy-forces-ckpt checkpoints/qme14s-sp/energy-forces/equiformer_v3_l6_c128_d6_grad/.../epoch197.pth \\
      --dipole-ckpt checkpoints/qme14s-sp/dipole/equiformer_v3_l6_c128_d6/.../epoch195.pth \\
      --workdir md_runs/spk_c4h6o3 --n-steps 50000 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser(description="SchNetPack MD (DetaNet-MD port)")
    p.add_argument("--atoms", required=True, help="ASE-readable structure")
    p.add_argument("--workdir", default="md_runs/spk_default")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--checkpoint-family",
        choices=(
            "harmony", "detanet-md-qme14s", "mace-off23-qme14s-dipole",
        ),
        default="harmony",
        help="Checkpoint architecture/provenance contract",
    )

    p.add_argument(
        "--energy-forces-ckpt",
        help="Preferred: one gradient checkpoint returning energy and forces",
    )
    p.add_argument("--energy-ckpt")
    p.add_argument("--force-ckpt")
    p.add_argument("--dipole-ckpt", default=None)
    p.add_argument("--polar-ckpt", default=None)
    p.add_argument(
        "--mace-model",
        default="checkpoints/external/mace/MACE-OFF23_medium.model",
        help="Local MACE-OFF23 checkpoint path",
    )
    p.add_argument(
        "--mace-default-dtype", choices=("float32", "float64"),
        default="float32",
    )

    p.add_argument("--n-steps", type=int, default=50000)
    p.add_argument(
        "--seed", type=int, default=624,
        help="Random seed used for Maxwell-Boltzmann velocity initialization",
    )
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--time-step", type=float, default=0.5, help="fs")
    p.add_argument("--time-constant", type=float, default=100.0)
    p.add_argument("--chain-length", type=int, default=3)
    p.add_argument("--cutoff", type=float, default=5.0)
    p.add_argument("--cutoff-shell", type=float, default=2.0)
    p.add_argument(
        "--separate-energy-force",
        action="store_true",
        default=True,
        help="Load energy and force as two models (default True for this repo)",
    )
    p.add_argument(
        "--joint-ef",
        action="store_true",
        help="Treat energy+force ckpts as one joint (E,F) model in the calculator",
    )
    p.add_argument("--restart", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    import random

    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    from ase.io import read
    from md import MolecularDynamics, default_md_params
    from md.upstream_detanet import (
        DEFAULT_UPSTREAM_DIPOLE_CKPT,
        DEFAULT_UPSTREAM_EF_CKPT,
    )

    if args.checkpoint_family == "detanet-md-qme14s":
        if args.energy_ckpt or args.force_ckpt or args.joint_ef:
            raise ValueError(
                "official DetaNet-MD uses one ef7 checkpoint; do not pass "
                "--energy-ckpt/--force-ckpt/--joint-ef"
            )
        args.energy_forces_ckpt = (
            args.energy_forces_ckpt or str(DEFAULT_UPSTREAM_EF_CKPT)
        )
        args.dipole_ckpt = (
            args.dipole_ckpt or str(DEFAULT_UPSTREAM_DIPOLE_CKPT)
        )

    mace_backend = args.checkpoint_family == "mace-off23-qme14s-dipole"
    if mace_backend:
        if any((args.energy_forces_ckpt, args.energy_ckpt, args.force_ckpt)):
            raise ValueError(
                "MACE-OFF23 supplies energy/forces internally; do not pass "
                "energy or force checkpoints"
            )
        if args.joint_ef:
            raise ValueError("--joint-ef is not used by the MACE-OFF23 backend")
        args.dipole_ckpt = (
            args.dipole_ckpt or str(DEFAULT_UPSTREAM_DIPOLE_CKPT)
        )

    if mace_backend:
        joint_single = False
    elif args.energy_forces_ckpt:
        if args.energy_ckpt or args.force_ckpt or args.joint_ef:
            raise ValueError(
                "--energy-forces-ckpt is mutually exclusive with "
                "--energy-ckpt/--force-ckpt/--joint-ef"
            )
        joint_single = True
    else:
        if not args.energy_ckpt or not args.force_ckpt:
            raise ValueError(
                "provide --energy-forces-ckpt, or both --energy-ckpt and "
                "--force-ckpt"
            )
        joint_single = False

    atoms = read(args.atoms)
    props = ["energy", "forces"]
    if mace_backend:
        model_files = []
    else:
        model_files = (
            [args.energy_forces_ckpt]
            if joint_single else [args.energy_ckpt, args.force_ckpt]
        )
    if args.dipole_ckpt:
        props.append("dipole_moment")
        model_files.append(args.dipole_ckpt)
    if args.polar_ckpt:
        props.append("polarizability")
        model_files.append(args.polar_ckpt)

    # separate vs joint
    separate = False if mace_backend else not (args.joint_ef or joint_single)
    params = default_md_params(
        n_steps=args.n_steps,
        system_temperature=args.temperature,
        bath_temperature=args.temperature,
        time_step=args.time_step,
        time_constant=args.time_constant,
        chain_length=args.chain_length,
        required_properties=props,
        separate_energy_force=separate,
        cutoff=args.cutoff,
        cutoff_shell=args.cutoff_shell,
    )

    print("[spk-md] props=", props)
    print("[spk-md] separate_energy_force=", separate)
    print("[spk-md] files=", model_files)
    print("[spk-md] workdir=", args.workdir)

    setup_start = time.perf_counter()
    md = MolecularDynamics(
        molecule=atoms,
        model_files=model_files,
        md_params=params,
        md_workdir=args.workdir,
        md_device=args.device,
        joint_ef_as_two_files=True,
        joint_ef_single_file=joint_single,
        checkpoint_family=args.checkpoint_family,
        mace_model=args.mace_model,
        mace_default_dtype=args.mace_default_dtype,
    )
    setup_seconds = time.perf_counter() - setup_start
    warmup_start = time.perf_counter()
    # Materialize the neighbor list, EqV3 kernels, and autograd force path once
    # before the reported propagation interval. This is a pure force/property
    # evaluation at the unchanged initial geometry.
    md.md_calculator.calculate(md.md_system)
    if torch.cuda.is_available() and str(args.device).startswith("cuda"):
        torch.cuda.synchronize(torch.device(args.device))
    warmup_seconds = time.perf_counter() - warmup_start
    simulation_start = time.perf_counter()
    md.run(MDRestart=args.restart)
    if torch.cuda.is_available() and str(args.device).startswith("cuda"):
        torch.cuda.synchronize(torch.device(args.device))
    simulation_seconds = time.perf_counter() - simulation_start
    timing = {
        "model_and_simulator_setup_seconds": setup_seconds,
        "model_warmup_seconds": warmup_seconds,
        "simulation_seconds": simulation_seconds,
        "seconds_per_step": simulation_seconds / max(args.n_steps, 1),
        "n_steps": args.n_steps,
        "device": args.device,
        "integrator": "schnetpack.md.integrators.VelocityVerlet",
        "thermostat": "schnetpack.md.simulation_hooks.NHCThermostat",
        "energy_force_mode": (
            "mace_off23_ase_calculator"
            if mace_backend else (
                "single_checkpoint_single_forward"
                if joint_single else "legacy_separate_checkpoints"
            )
        ),
        "model_files": [str(path) for path in model_files],
        "mace_model": args.mace_model if mace_backend else None,
        "mace_default_dtype": args.mace_default_dtype if mace_backend else None,
        "checkpoint_family": args.checkpoint_family,
        "timing_scope": "model-warm trajectory propagation excludes checkpoint loading",
    }
    timing_path = os.path.join(args.workdir, "md_timing.json")
    with open(timing_path, "w", encoding="utf-8") as handle:
        json.dump(timing, handle, indent=2, sort_keys=True)
    print(f"[spk-md] timing → {timing_path}: {timing}")
    print(f"[spk-md] done → {os.path.join(args.workdir, 'simulation.hdf5')}")


if __name__ == "__main__":
    main()
