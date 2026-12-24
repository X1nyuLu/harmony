"""Wrap HARMONY models for DetaNet-MD / SchNetPack ``(z, pos, batch)`` API.

Upstream DetaNet-MD calls::

    model(z=numbers, pos=positions, cell=None, batch=idx_m)

This repo's models expect a PyG ``Data`` object. The wrappers below bridge the two.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch_geometric.data import Data

import models
from md.models_load import (
    _infer_model_name_from_path,
    load_checkpoint_state,
)


def _to_data(z, pos, batch, require_grad: bool, dtype=torch.float32) -> Data:
    z = z.long().reshape(-1)
    pos = pos.to(dtype=dtype).reshape(-1, 3)
    if batch is None:
        batch = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
    else:
        batch = batch.long().reshape(-1)
    # EquiformerV3 expects per-graph atom counts (DetaNet does not use this)
    n_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
    natoms = torch.bincount(batch, minlength=n_graphs).to(dtype=torch.long)
    data = Data(
        x=z,
        pos=pos,
        batch=batch,
        natoms=natoms,
    )
    if require_grad:
        data.pos = data.pos.detach().requires_grad_(True)
    return data


class PropertyModelWrapper(nn.Module):
    """Single-property wrapper: forward → tensor for one task key."""

    def __init__(
        self,
        model: nn.Module,
        task_key: str,
        require_grad: bool = False,
    ):
        super().__init__()
        self.model = model
        self.task_key = task_key
        # DetaNet: grad_type; EquiformerV3: grad_props
        self.require_grad = require_grad or (
            getattr(model, "grad_type", None) is not None
            or bool(getattr(model, "grad_props", None))
        )

    def forward(
        self,
        z=None,
        pos=None,
        cell=None,
        batch=None,
        edge_index=None,
        **kwargs,
    ):
        # cell is accepted for API compatibility (PBC not used in molecular path)
        data = _to_data(z, pos, batch, self.require_grad)
        # DetaNet accepts detach=; EquiformerV3 forward only has return_loss
        try:
            out = self.model(data, return_loss=False, detach=False)
        except TypeError:
            out = self.model(data, return_loss=False)
        if self.task_key not in out:
            raise KeyError(
                f"Missing '{self.task_key}' in model output keys={list(out.keys())}"
            )
        return out[self.task_key]


class JointEFWrapper(nn.Module):
    """Return ``(energy, forces)`` tuple like upstream ``grad_type='ef'`` models.

    Uses two independently trained models (this repo's qme14s-sp style).
    """

    def __init__(self, energy_model: nn.Module, force_model: nn.Module):
        super().__init__()
        self.energy = PropertyModelWrapper(energy_model, "energy", require_grad=False)
        need_grad = getattr(force_model, "grad_type", None) is not None
        self.force = PropertyModelWrapper(
            force_model, "forces", require_grad=need_grad
        )

    def forward(self, z=None, pos=None, cell=None, batch=None, edge_index=None, **kwargs):
        e = self.energy(z=z, pos=pos, cell=cell, batch=batch, edge_index=edge_index)
        f = self.force(z=z, pos=pos, cell=cell, batch=batch, edge_index=edge_index)
        return e, f


class JointSingleCheckpointEFWrapper(nn.Module):
    """Return energy and forces from one gradient E/F checkpoint and forward.

    The production QMe14S ``energy-forces/*_grad`` checkpoint predicts energy
    directly and obtains forces as its coordinate gradient.  Keeping both
    outputs in one wrapper avoids evaluating the same EqV3 backbone twice at
    every MD step and, importantly, guarantees that the logged energy and the
    propagated forces belong to the same learned potential-energy surface.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self, z=None, pos=None, cell=None, batch=None, edge_index=None, **kwargs,
    ):
        data = _to_data(z, pos, batch, require_grad=True)
        # Force prediction differentiates the energy head w.r.t. coordinates;
        # it must stay enabled even when a caller wraps inference in no_grad.
        with torch.enable_grad():
            try:
                output = self.model(data, return_loss=False, detach=False)
            except TypeError:
                output = self.model(data, return_loss=False)
        missing = {"energy", "forces"}.difference(output)
        if missing:
            raise KeyError(
                "Joint E/F checkpoint did not return "
                f"{sorted(missing)}; keys={list(output)}"
            )
        return output["energy"], output["forces"]


class DetaNetForceTrainedEFWrapper(nn.Module):
    """Expose the latent scalar and its force from a force-only trained model.

    The scalar is NOT calibrated to reference absolute energies.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, z=None, pos=None, cell=None, batch=None, **kwargs):
        data = _to_data(z, pos, batch, require_grad=True,
                        dtype=next(self.model.parameters()).dtype)
        with torch.enable_grad():
            energy = self.model(data, return_loss=False, detach=False)['energy']
            forces = -torch.autograd.grad(energy.sum(), data.pos)[0]
        return energy, forces


def _build_and_load(
    ckpt_path: str,
    task: str,
    device: torch.device,
    model_name: Optional[str] = None,
    grad_props: Optional[str] = None,
) -> nn.Module:
    if model_name is None:
        model_name = _infer_model_name_from_path(ckpt_path, "detanet_direct")
    kwargs = dict(task=task)
    if grad_props is not None:
        kwargs["grad_props"] = grad_props
    elif model_name.endswith("_grad"):
        # forces/dedipole/... via autograd
        kwargs["grad_props"] = task
    model = models.build_model(model_name, **kwargs)
    state = load_checkpoint_state(ckpt_path, device)
    model.load_state_dict(state, strict=False)
    model.eval()
    model.to(device)
    return model


def load_energy_model_spk(ckpt: str, device: torch.device, model_name: Optional[str] = None):
    m = _build_and_load(ckpt, "energy", device, model_name=model_name)
    return PropertyModelWrapper(m, "energy", require_grad=False)


def load_force_model_spk(ckpt: str, device: torch.device, model_name: Optional[str] = None):
    if model_name is None:
        model_name = _infer_model_name_from_path(ckpt, "detanet_direct")
    grad_props = "forces" if model_name.endswith("_grad") else None
    m = _build_and_load(
        ckpt, "forces", device, model_name=model_name, grad_props=grad_props
    )
    return PropertyModelWrapper(
        m, "forces", require_grad=(grad_props is not None)
    )


def load_dipole_model_spk(ckpt: str, device: torch.device, model_name: Optional[str] = None):
    m = _build_and_load(ckpt, "dipole", device, model_name=model_name)
    return PropertyModelWrapper(m, "dipole", require_grad=False)


def load_polar_model_spk(ckpt: str, device: torch.device, model_name: Optional[str] = None):
    m = _build_and_load(ckpt, "polar", device, model_name=model_name)
    return PropertyModelWrapper(m, "polar", require_grad=False)


def load_joint_ef_spk(
    energy_ckpt: str,
    force_ckpt: str,
    device: torch.device,
    energy_model_name: Optional[str] = None,
    force_model_name: Optional[str] = None,
) -> JointEFWrapper:
    e = _build_and_load(energy_ckpt, "energy", device, model_name=energy_model_name)
    fname = force_model_name or _infer_model_name_from_path(force_ckpt, "detanet_direct")
    gp = "forces" if fname.endswith("_grad") else None
    f = _build_and_load(
        force_ckpt, "forces", device, model_name=fname, grad_props=gp
    )
    return JointEFWrapper(e, f)


def load_single_checkpoint_ef_spk(
    checkpoint: str,
    device: torch.device,
    model_name: Optional[str] = None,
) -> JointSingleCheckpointEFWrapper:
    """Load a joint ``energy-forces`` gradient checkpoint for SchNetPack MD."""
    inferred = model_name or _infer_model_name_from_path(
        checkpoint, "equiformer_v3_l6_c128_d6_grad"
    )
    if inferred == 'detanet_grad':
        # This factory only supports one derivative task, not energy-forces.
        parts = str(checkpoint).replace('\\', '/').split('/')
        if len(parts) < 4 or parts[-4] != 'forces':
            raise ValueError('DetaNet MD requires a forces/detanet_grad checkpoint')
        model = models.build_model('detanet_grad', task='forces', grad_props='forces')
        model.load_state_dict(load_checkpoint_state(checkpoint, device), strict=True)
        model.grad_type = None
        model.task = 'energy'
        model.eval().to(device)
        return DetaNetForceTrainedEFWrapper(model)
    model = _build_and_load(
        checkpoint,
        task="energy-forces",
        device=device,
        model_name=inferred,
        grad_props="forces",
    )
    return JointSingleCheckpointEFWrapper(model)
