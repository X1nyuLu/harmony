"""Batched FIRE geometry optimization for independent molecular graphs.

The optimizer mirrors ASE FIRE's default update rule, but evaluates all active
molecules in one EquiformerV3 forward pass. Each molecule retains independent
velocity, time-step, mixing, convergence, and step-count state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from torch_geometric.data import Data

from utils.graph import radius_directed_edges


@dataclass
class FIREInput:
    atomic_numbers: np.ndarray
    positions: np.ndarray


@dataclass
class FIREResult:
    positions: np.ndarray
    energy: float
    final_fmax: float
    converged: bool
    steps: int


@dataclass
class _FIREState:
    numbers: torch.Tensor
    positions: torch.Tensor
    velocity: torch.Tensor
    dt: float
    alpha: float
    n_positive: int = 0
    steps: int = 0
    started: bool = False
    converged: bool = False
    energy: float = float("nan")
    final_fmax: float = float("inf")


class EqV3BatchEvaluator:
    """Evaluate a gradient energy/forces model on variable-size molecules."""

    def __init__(self, model, device: torch.device | str, cutoff: float = 5.0,
                 energy_model=None):
        self.model = model
        self.energy_model = energy_model
        self.device = torch.device(device)
        self.cutoff = float(cutoff)

    def __call__(
        self,
        numbers: Sequence[torch.Tensor],
        positions: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        natoms = torch.tensor(
            [len(item) for item in numbers], dtype=torch.long,
            device=self.device)
        node_batch = torch.repeat_interleave(
            torch.arange(len(numbers), device=self.device), natoms)
        data = Data(
            x=torch.cat(numbers).to(self.device),
            pos=torch.cat(positions).to(self.device),
            natoms=natoms,
            batch=node_batch,
        )
        data.edge_index = radius_directed_edges(
            data.pos, cutoff=self.cutoff, batch=node_batch)
        with (torch.no_grad() if self.energy_model is not None else torch.enable_grad()):
            output = self.model(data, return_loss=False)
        if self.energy_model is not None:
            # FIRE uses forces only. Energy is evaluated at terminal geometries.
            output["energy"] = torch.full((len(numbers),), float("nan"), device=self.device)
        if "energy" not in output or "forces" not in output:
            raise RuntimeError(
                "Batched FIRE requires one gradient checkpoint producing both "
                "energy and forces")
        energy = output["energy"].detach().reshape(-1)
        forces = output["forces"].detach().reshape(-1, 3)
        if not torch.isfinite(forces).all():
            raise ValueError("Non-finite forces in batched optimization")
        if energy.numel() != len(numbers) or forces.shape[0] != int(natoms.sum()):
            raise RuntimeError(
                "Unexpected batched energy/force output shapes: "
                f"energy={tuple(energy.shape)}, forces={tuple(forces.shape)}")
        return energy, list(forces.split(natoms.tolist()))

    def terminal_energy(self, numbers, positions):
        natoms = torch.tensor([len(x) for x in numbers], device=self.device)
        batch = torch.repeat_interleave(torch.arange(len(numbers), device=self.device), natoms)
        data = Data(x=torch.cat(numbers), pos=torch.cat(positions), natoms=natoms, batch=batch)
        data.edge_index = radius_directed_edges(data.pos, cutoff=self.cutoff, batch=batch)
        with torch.no_grad():
            energy = self.energy_model(data, return_loss=False)["energy"].detach().reshape(-1)
        if energy.numel() != len(numbers) or not torch.isfinite(energy).all():
            raise ValueError("Invalid terminal direct energy")
        return energy


class BatchedFIREOptimizer:
    """FIRE optimizer with independent state and shared batched evaluation."""

    def __init__(
        self,
        evaluator: Callable,
        device: torch.device | str,
        fmax: float = 0.02,
        max_steps: int = 500,
        dt: float = 0.1,
        maxstep: float = 0.2,
        dtmax: float = 1.0,
        nmin: int = 5,
        finc: float = 1.1,
        fdec: float = 0.5,
        alpha_start: float = 0.1,
        alpha_decay: float = 0.99,
    ):
        if fmax <= 0 or max_steps < 0 or dt <= 0 or maxstep <= 0:
            raise ValueError("FIRE thresholds, steps, dt, and maxstep must be positive")
        self.evaluator = evaluator
        self.device = torch.device(device)
        self.fmax = float(fmax)
        self.max_steps = int(max_steps)
        self.dt_initial = float(dt)
        self.maxstep = float(maxstep)
        self.dtmax = float(dtmax)
        self.nmin = int(nmin)
        self.finc = float(finc)
        self.fdec = float(fdec)
        self.alpha_start = float(alpha_start)
        self.alpha_decay = float(alpha_decay)

    def _state(self, item: FIREInput) -> _FIREState:
        numbers = torch.as_tensor(
            item.atomic_numbers, dtype=torch.long, device=self.device).reshape(-1)
        positions = torch.as_tensor(
            item.positions, dtype=torch.float32, device=self.device).reshape(-1, 3)
        if len(numbers) != len(positions):
            raise ValueError("Atomic numbers and positions have different lengths")
        return _FIREState(
            numbers=numbers,
            positions=positions.clone(),
            velocity=torch.zeros_like(positions),
            dt=self.dt_initial,
            alpha=self.alpha_start,
        )

    @staticmethod
    def _force_max(force: torch.Tensor) -> float:
        return float(torch.linalg.vector_norm(force, dim=-1).max().item())

    def _step(self, state: _FIREState, force: torch.Tensor) -> None:
        if state.started:
            power = float(torch.sum(force * state.velocity).item())
            if power > 0.0:
                force_norm = torch.linalg.vector_norm(force)
                velocity_norm = torch.linalg.vector_norm(state.velocity)
                if float(force_norm.item()) > 0.0:
                    state.velocity = (
                        (1.0 - state.alpha) * state.velocity
                        + state.alpha * force / force_norm * velocity_norm)
                if state.n_positive > self.nmin:
                    state.dt = min(state.dt * self.finc, self.dtmax)
                    state.alpha *= self.alpha_decay
                state.n_positive += 1
            else:
                state.velocity.zero_()
                state.alpha = self.alpha_start
                state.dt *= self.fdec
                state.n_positive = 0
        else:
            state.started = True

        state.velocity = state.velocity + state.dt * force
        displacement = state.dt * state.velocity
        displacement_norm = torch.linalg.vector_norm(displacement)
        if float(displacement_norm.item()) > self.maxstep:
            displacement = displacement * (self.maxstep / displacement_norm)
        state.positions = state.positions + displacement
        state.steps += 1

    def run(self, inputs: Sequence[FIREInput]) -> list[FIREResult]:
        if not inputs:
            return []
        states = [self._state(item) for item in inputs]
        active = list(range(len(states)))

        for _ in range(self.max_steps):
            if not active:
                break
            energy, force_chunks = self.evaluator(
                [states[i].numbers for i in active],
                [states[i].positions for i in active],
            )
            next_active = []
            for local, state_index in enumerate(active):
                state = states[state_index]
                force = force_chunks[local]
                state.energy = float(energy[local].item())
                state.final_fmax = self._force_max(force)
                if state.final_fmax <= self.fmax:
                    state.converged = True
                else:
                    self._step(state, force)
                    next_active.append(state_index)
            active = next_active

        # Positions changed on the final unsuccessful step, so evaluate every
        # unconverged structure once more to report its true terminal state.
        if active:
            energy, force_chunks = self.evaluator(
                [states[i].numbers for i in active],
                [states[i].positions for i in active],
            )
            for local, state_index in enumerate(active):
                state = states[state_index]
                state.energy = float(energy[local].item())
                state.final_fmax = self._force_max(force_chunks[local])
                state.converged = state.final_fmax <= self.fmax

        if getattr(self.evaluator, "energy_model", None) is not None:
            energies = self.evaluator.terminal_energy(
                [s.numbers for s in states], [s.positions for s in states])
            for state, energy_value in zip(states, energies):
                state.energy = float(energy_value.item())

        return [
            FIREResult(
                positions=state.positions.detach().cpu().numpy(),
                energy=state.energy,
                final_fmax=state.final_fmax,
                converged=state.converged,
                steps=state.steps,
            )
            for state in states
        ]
