"""ASE Calculator wrapping HARMONY EquiformerV3 / DetaNet models.

Provides an ``ase.calculators.calculator.Calculator`` subclass that
loads HARMONY checkpoints and exposes ``energy`` / ``forces`` to ASE
MD integrators, optimisers, and vibrations modules.

Two modes:

1. **Single grad-mode checkpoint** (``*_grad`` model with
   ``--task energy-forces --grad-props forces``)::

       calc = HarmonyCalculator(checkpoint="…/equiformer_v3_l6_c128_d6_grad/…/latest.pth")

2. **Two direct-mode checkpoints** (separate energy + forces)::

       calc = HarmonyCalculator(
           energy_ckpt="…/energy/equiformer_v3_l6_c128_d6/…/epoch151.pth",
           force_ckpt="…/forces/equiformer_v3_l6_c128_d6/…/epoch185.pth",
       )

Usage::

    atoms.calc = calc
    E = atoms.get_potential_energy()   # eV
    F = atoms.get_forces()             # eV/Å
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
from ase.calculators.calculator import Calculator

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from physical_validation.utils import DEVICE, load_model, resolve_checkpoint
from utils.graph import radius_directed_edges


class HarmonyCalculator(Calculator):
    """ASE Calculator that wraps one or two HARMONY checkpoints.

    Parameters
    ----------
    checkpoint : str or None
        Path to a single ``.pth`` checkpoint (grad-mode).
    energy_ckpt : str or None
        Path to a direct energy checkpoint (mutually exclusive with
        *checkpoint*).
    force_ckpt : str or None
        Path to a direct forces checkpoint (paired with *energy_ckpt*).
    task : str
        Task string (default ``"energy-forces"`` for single checkpoint,
        auto-detected for dual checkpoints).
    model_name : str or None
        Registry name.  Inferred from checkpoint path(s) if ``None``.
    device : str or torch.device or None
        Torch device (default: auto-detect CUDA).
    energy_factor, force_factor : float
        Multiplicative unit-conversion factors (default ``1.0``).
    graph_cutoff : float or None
        If provided, construct an explicit directed radius graph with this
        cutoff. QMe14S checkpoints should use ``5.0`` to match training.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        checkpoint: str | None = None,
        energy_ckpt: str | None = None,
        force_ckpt: str | None = None,
        task: str = "energy-forces",
        model_name: str | None = None,
        device: str | torch.device | None = None,
        energy_factor: float = 1.0,
        force_factor: float = 1.0,
        graph_cutoff: float | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.device = DEVICE if device is None else torch.device(device)
        self.energy_factor = energy_factor
        self.force_factor = force_factor
        self.graph_cutoff = graph_cutoff

        self._energy_model = None
        self._force_model = None
        self._is_grad = False

        if energy_ckpt is not None or force_ckpt is not None:
            # ---- Dual direct-mode checkpoints ----
            if energy_ckpt is None or force_ckpt is None:
                raise ValueError(
                    "Both energy_ckpt and force_ckpt must be provided together."
                )
            self._init_dual(energy_ckpt, force_ckpt, model_name)
        elif checkpoint is not None:
            # ---- Single checkpoint (grad or direct) ----
            self._init_single(checkpoint, task, model_name)
        else:
            raise ValueError(
                "Provide either checkpoint (single) or energy_ckpt + force_ckpt (dual)."
            )

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------
    def _init_single(self, checkpoint, task, model_name):
        ckpt_path, model_name, ds, task = resolve_checkpoint(
            checkpoint=checkpoint, model_name=model_name, task=task,
        )
        model, config = load_model(
            ckpt_path, task=task, model_name=model_name, device=self.device,
        )
        self._is_grad = config["is_grad"]
        if self._is_grad:
            self._energy_model = model   # same model produces both
            self._force_model = model
        else:
            # Direct-mode: model only predicts the task it was trained on
            task_set = set(task.split("-"))
            if "energy" in task_set:
                self._energy_model = model
            if "forces" in task_set:
                self._force_model = model
            print(f"  [HarmonyCalculator] direct-mode ({task}); "
                  f"energy={'yes' if self._energy_model else 'no'}  "
                  f"forces={'yes' if self._force_model else 'no'}")

    def _init_dual(self, energy_ckpt, force_ckpt, model_name):
        e_path, e_name, e_ds, e_task = resolve_checkpoint(
            checkpoint=energy_ckpt, model_name=model_name, task="energy",
        )
        f_path, f_name, f_ds, f_task = resolve_checkpoint(
            checkpoint=force_ckpt, model_name=model_name, task="forces",
        )
        print(f"  [HarmonyCalculator] dual direct-mode")
        print(f"    energy: {e_path}  (model={e_name})")
        print(f"    forces: {f_path}  (model={f_name})")

        if e_name.endswith("_grad") or f_name.endswith("_grad"):
            raise ValueError("Dual checkpoints must be direct energy and direct force models")

        self._energy_model, _ = load_model(
            e_path, task="energy", model_name=e_name, device=self.device, strict=True,
        )
        self._force_model, _ = load_model(
            f_path, task="forces", model_name=f_name, device=self.device, strict=True,
        )
        self._is_grad = False

    # ------------------------------------------------------------------
    # ASE Calculator interface
    # ------------------------------------------------------------------
    def calculate(
        self,
        atoms=None,
        properties=("energy", "forces"),
        system_changes=None,
    ):
        Calculator.calculate(self, atoms, properties, system_changes)

        data = self._atoms_to_data(atoms, graph_cutoff=self.graph_cutoff)
        data = data.to(self.device)

        # A gradient checkpoint emits energy and forces from the same forward.
        # Cache both even if ASE requested only one property, so a subsequent
        # get_energy()/get_forces() call at unchanged coordinates is free.
        if (self._is_grad and self._energy_model is not None
                and self._energy_model is self._force_model):
            with torch.enable_grad():
                out = self._energy_model(data, return_loss=False)
            energy = out.get("energy")
            forces = out.get("forces")
            if energy is not None:
                energy = energy.detach().squeeze()
                self.results["energy"] = (
                    float(energy.cpu()) * self.energy_factor)
            if forces is not None:
                self.results["forces"] = (
                    forces.detach().cpu().numpy().reshape(-1, 3)
                    * self.force_factor)

        # Energy
        elif "energy" in properties and self._energy_model is not None:
            with torch.no_grad():
                out = self._energy_model(data, return_loss=False)
            energy = out.get("energy")
            if energy is not None:
                energy = energy.detach()
                if energy.dim() > 0:
                    energy = energy.squeeze()
                self.results["energy"] = float(energy.cpu()) * self.energy_factor

        # Forces
        if (not self._is_grad and "forces" in properties
                and self._force_model is not None):
            with torch.no_grad():
                out = self._force_model(data, return_loss=False)
            forces = out.get("forces")
            if forces is not None:
                forces = forces.detach().cpu().numpy() * self.force_factor
                self.results["forces"] = forces.reshape(-1, 3)

        # Missing property
        for prop in properties:
            if prop not in self.results:
                model_type = "grad" if self._is_grad else "direct"
                raise RuntimeError(
                    f"HarmonyCalculator: cannot provide '{prop}' — "
                    f"model is {model_type}-mode and no checkpoint "
                    f"was loaded for this property."
                )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _atoms_to_data(atoms, graph_cutoff=None):
        """Convert ``ase.Atoms`` → ``torch_geometric.data.Data``."""
        from torch_geometric.data import Data

        numbers = atoms.get_atomic_numbers()
        positions = atoms.get_positions()
        n_atoms = len(atoms)

        data = Data(
            x=torch.tensor(numbers, dtype=torch.long),
            pos=torch.tensor(positions, dtype=torch.float32),
            natoms=torch.tensor([n_atoms]),
            batch=torch.zeros(n_atoms, dtype=torch.long),
        )
        if graph_cutoff is not None:
            data.edge_index = radius_directed_edges(
                data.pos, cutoff=graph_cutoff, batch=data.batch)
        return data
