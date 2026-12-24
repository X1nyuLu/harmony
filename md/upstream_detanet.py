"""Load the official DetaNet-MD QMe14S weights for SchNetPack MD.

The upstream files are bare ``state_dict`` objects and their parameter names
match :class:`models.detanet.DetaNet` exactly.  This adapter deliberately uses
the active HARMONY implementation instead of importing code from ``archive/``.
It restores the graph conventions used to train the published checkpoints:

* TorchMD edge vectors are ``r_i - r_j``;
* the energy/force model uses a 4 Angstrom cutoff and 120-neighbour cap;
* the dipole model uses a 3.5 Angstrom cutoff and 120-neighbour cap.

The published ``md/models_load.py`` contains stale radial-basis settings for
some files.  We infer ``num_radial`` from each checkpoint and still require a
strict state-dict load, so an incompatible or corrupted weight file fails
loudly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Union

import torch
import torch.nn as nn

from models.detanet import DetaNet
from .model_wrappers import _to_data
from .models_load import load_checkpoint_state


PathLike = Union[str, Path]

UPSTREAM_REPOSITORY = "https://github.com/WeiHuQLU/DetaNet-MD"
UPSTREAM_COMMIT = "b1e7551f2c17be51d686e0d495cf18e9fdb9c7c6"
DEFAULT_UPSTREAM_EF_CKPT = Path(
    "checkpoints/external/detanet_md/qme14s/ef7.pth"
)
DEFAULT_UPSTREAM_DIPOLE_CKPT = Path(
    "checkpoints/external/detanet_md/qme14s/dipole7.pth"
)
OFFICIAL_CHECKPOINT_SHA256 = {
    "energy_forces": "6a0fa0fa460d244ea79ace2858fa3a637ef97cf3c06b7f5de8d1ba9ac16140fb",
    "dipole": "40342b0d8455034ed8c6b0a67372bf0f8220fdf5d46b156cd1453e29956f603f",
}


def verify_official_checkpoint(checkpoint: PathLike, role: str) -> str:
    """Verify that a path contains the pinned upstream QMe14S checkpoint.

    Bare DetaNet state dictionaries do not contain architecture or provenance
    metadata.  A strict state-dict load catches shape incompatibilities, but it
    cannot distinguish another checkpoint with the same architecture.  The
    digest therefore forms part of the published benchmark contract.
    """
    if role not in OFFICIAL_CHECKPOINT_SHA256:
        raise KeyError(f"unknown official DetaNet-MD checkpoint role: {role!r}")
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"official DetaNet-MD checkpoint not found: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = OFFICIAL_CHECKPOINT_SHA256[role]
    if digest != expected:
        raise RuntimeError(
            f"DetaNet-MD {role} checkpoint SHA256 mismatch for {path}: "
            f"expected {expected}, got {digest}"
        )
    return digest


def _radial_size(state: dict) -> int:
    key = "Radial.radial.alpha"
    if key not in state or state[key].ndim != 2:
        raise KeyError(f"checkpoint is missing the expected {key!r} tensor")
    return int(state[key].shape[-1])


def _common_kwargs(num_radial: int) -> dict:
    return {
        "num_features": 128,
        "act": "swish",
        "maxl": 3,
        "num_block": 3,
        "radial_type": "trainable_bessel",
        "num_radial": num_radial,
        "attention_head": 8,
        "dropout": 0.0,
        "use_cutoff": False,
        "max_atomic_number": 35,
        "atom_ref": None,
        "scale": 1.0,
        "summation": True,
        "norm": False,
        "edge_vector_sign": -1.0,
        "max_num_neighbors": 120,
    }


def _strict_load(model: nn.Module, state: dict, checkpoint: PathLike) -> nn.Module:
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            f"official DetaNet-MD checkpoint is incompatible: {checkpoint}"
        ) from error
    model.eval()
    return model


class UpstreamQMe14SEnergyForce(nn.Module):
    """Official QMe14S energy model with forces from ``-dE/dR``."""

    def __init__(self, model: DetaNet):
        super().__init__()
        self.model = model

    def forward(self, z=None, pos=None, cell=None, batch=None, **kwargs):
        data = _to_data(z, pos, batch, require_grad=True,
                        dtype=next(self.model.parameters()).dtype)
        with torch.enable_grad():
            output = self.model(data, return_loss=False, detach=False)
            energy = output["energy"]
            forces = -torch.autograd.grad(
                energy.sum(), data.pos, create_graph=False, retain_graph=False
            )[0]
        return energy, forces


class UpstreamQMe14SDipole(nn.Module):
    """Official QMe14S molecular dipole model."""

    def __init__(self, model: DetaNet):
        super().__init__()
        self.model = model

    def forward(self, z=None, pos=None, cell=None, batch=None, **kwargs):
        data = _to_data(z, pos, batch, require_grad=False,
                        dtype=next(self.model.parameters()).dtype)
        return self.model(data, return_loss=False)["dipole"]


def load_upstream_qme14s_energy_force(
    checkpoint: PathLike = DEFAULT_UPSTREAM_EF_CKPT,
    device: Union[str, torch.device] = "cuda",
) -> UpstreamQMe14SEnergyForce:
    device = torch.device(device)
    verify_official_checkpoint(checkpoint, "energy_forces")
    state = load_checkpoint_state(checkpoint, device)
    model = DetaNet(
        **_common_kwargs(_radial_size(state)),
        rc=4.0,
        scalar_outsize=1,
        irreps_out=None,
        out_type="scalar",
        grad_type=None,
        task="energy",
    )
    model = _strict_load(model, state, checkpoint).to(device)
    return UpstreamQMe14SEnergyForce(model).eval().to(device)


def load_upstream_qme14s_dipole(
    checkpoint: PathLike = DEFAULT_UPSTREAM_DIPOLE_CKPT,
    device: Union[str, torch.device] = "cuda",
) -> UpstreamQMe14SDipole:
    device = torch.device(device)
    verify_official_checkpoint(checkpoint, "dipole")
    state = load_checkpoint_state(checkpoint, device)
    model = DetaNet(
        **_common_kwargs(_radial_size(state)),
        rc=3.5,
        scalar_outsize=1,
        irreps_out="1o",
        out_type="dipole",
        grad_type=None,
        task="dipole",
    )
    model = _strict_load(model, state, checkpoint).to(device)
    return UpstreamQMe14SDipole(model).eval().to(device)
