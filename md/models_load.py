"""Load HARMONY DetaNet / registry checkpoints for MD property evaluation.

Adapted from DetaNet-MD ``md/models_load.py``, but wired to this repo's
``models.build_model`` factories and checkpoint layout
(``checkpoints/{ds}/{task}/{model}/{ts-id}/*.pth``).
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn

import models


PathLike = Union[str]


def _strip_module_prefix(state: dict) -> dict:
    return {k.replace("module.", ""): v for k, v in state.items()}


def load_checkpoint_state(ckpt_path: PathLike, device: torch.device) -> dict:
    """Load a training or bare state_dict checkpoint and return a clean state_dict."""
    raw = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(raw, dict) and "model" in raw:
        state = raw["model"]
    else:
        state = raw
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint type in {ckpt_path}: {type(state)}")
    return _strip_module_prefix(state)


def _load_into(model: nn.Module, ckpt_path: PathLike, device: torch.device,
               strict: bool = False) -> nn.Module:
    state = load_checkpoint_state(ckpt_path, device)
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if missing:
        print(f"[md.models_load] missing keys ({len(missing)}): {missing[:3]}...")
    if unexpected:
        print(f"[md.models_load] unexpected keys ({len(unexpected)}): {unexpected[:3]}...")
    model.eval()
    model.to(device)
    return model


def load_energy_model(
    ckpt_path: PathLike,
    device: Union[str, torch.device] = "cuda",
    model_name: Optional[str] = None,
    **kwargs,
) -> nn.Module:
    """Energy (scalar) model — independently trained direct prediction."""
    device = torch.device(device)
    if model_name is None:
        model_name = _infer_model_name_from_path(ckpt_path, "detanet_direct")
    model = models.build_model(model_name, task="energy", **kwargs)
    return _load_into(model, ckpt_path, device)


def _infer_model_name_from_path(ckpt_path: PathLike, default: str) -> str:
    """Infer registry name from checkpoints/{ds}/{task}/{model}/... layout."""
    parts = str(ckpt_path).replace("\\", "/").split("/")
    for i, p in enumerate(parts):
        if p == "checkpoints" and i + 3 < len(parts):
            return parts[i + 3]
        # also: .../{task}/{model}/{run}/epoch.pth
    # fallback: parent-of-run directory name
    if len(parts) >= 3:
        # .../model/run/file.pth → model
        return parts[-3]
    return default


def load_force_model(
    ckpt_path: PathLike,
    device: Union[str, torch.device] = "cuda",
    model_name: Optional[str] = None,
    **kwargs,
) -> nn.Module:
    """Load an independently trained forces model.

    Two training modes exist in this repo (qme14s-sp):

    * ``detanet_direct`` / ``equiformer_v3_*`` **direct** — predict forces as
      vectors (``out_type='dipole'`` / irreps head); **no** ``grad_props``.
    * ``detanet_grad`` / ``equiformer_v3_*_grad`` — energy→forces via autograd
      (``grad_props='forces'``).

    ``model_name`` is inferred from the checkpoint path when omitted.
    """
    device = torch.device(device)
    if model_name is None:
        model_name = _infer_model_name_from_path(ckpt_path, "detanet_direct")

    is_grad = model_name.endswith("_grad")
    if is_grad:
        model = models.build_model(
            model_name, task="forces", grad_props="forces", **kwargs
        )
    else:
        # independent direct force model — do NOT pass grad_props
        model = models.build_model(model_name, task="forces", **kwargs)
    return _load_into(model, ckpt_path, device)


def load_energy_force_model(
    ckpt_path: PathLike,
    device: Union[str, torch.device] = "cuda",
    model_name: Optional[str] = None,
    **kwargs,
) -> nn.Module:
    """Alias for :func:`load_force_model` (DetaNet-MD ``ef*.pth`` naming)."""
    return load_force_model(ckpt_path, device=device, model_name=model_name, **kwargs)


def load_dipole_model(
    ckpt_path: PathLike,
    device: Union[str, torch.device] = "cuda",
    model_name: Optional[str] = None,
    **kwargs,
) -> nn.Module:
    device = torch.device(device)
    if model_name is None:
        model_name = _infer_model_name_from_path(ckpt_path, "detanet_direct")
    model = models.build_model(model_name, task="dipole", **kwargs)
    return _load_into(model, ckpt_path, device)


def load_polar_model(
    ckpt_path: PathLike,
    device: Union[str, torch.device] = "cuda",
    model_name: Optional[str] = None,
    **kwargs,
) -> nn.Module:
    device = torch.device(device)
    if model_name is None:
        model_name = _infer_model_name_from_path(ckpt_path, "detanet_direct")
    model = models.build_model(model_name, task="polar", **kwargs)
    return _load_into(model, ckpt_path, device)


def atoms_to_data(atoms, device: torch.device):
    """Convert ASE Atoms → PyG Data for this repo's models."""
    from torch_geometric.data import Data

    z = torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.long, device=device)
    pos = torch.as_tensor(atoms.get_positions(), dtype=torch.float32, device=device)
    batch = torch.zeros(len(atoms), dtype=torch.long, device=device)
    natoms = torch.tensor([len(atoms)], dtype=torch.long, device=device)
    return Data(x=z, pos=pos, batch=batch, natoms=natoms)


def predict_property(
    model: nn.Module,
    atoms,
    task_key: str,
    device: torch.device,
    require_grad: bool = False,
) -> torch.Tensor:
    """Run a single-property model on an ASE Atoms object.

    Parameters
    ----------
    require_grad :
        Set True for force / higher-order derivative models so autograd can
        differentiate w.r.t. positions.
    """
    data = atoms_to_data(atoms, device)
    if require_grad:
        data.pos = data.pos.detach().requires_grad_(True)

    # DetaNet / EquiformerV3 both accept PyG Data; return_loss=False for inference
    out = model(data, return_loss=False)
    if task_key not in out:
        # common aliases
        aliases = {
            "forces": ["forces", "force"],
            "energy": ["energy"],
            "dipole": ["dipole", "dipole_moment"],
            "polar": ["polar", "polarizability"],
        }
        for alt in aliases.get(task_key, []):
            if alt in out:
                return out[alt]
        raise KeyError(
            f"Model output missing '{task_key}'. Available keys: {list(out.keys())}"
        )
    return out[task_key]
