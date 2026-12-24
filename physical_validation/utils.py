"""Shared infrastructure for HARMONY physical validation scripts.

Provides checkpoint resolution, LMDB structure sampling → ASE Atoms,
and model loading utilities used by all ``run_*.py`` scripts.

Usage (from any script in this package)::

    from physical_validation.utils import (
        DEVICE, resolve_checkpoint, resolve_structures, load_model, redact_path,
    )
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils.checkpoints import checkpoint_info, load_weights  # noqa: E402
import models  # noqa: E402  (must come after sys.path fix)

# ══════════════════════════════════════════════════════════════════════════════
#  Constants
# ══════════════════════════════════════════════════════════════════════════════

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════════════════════
#  Path helpers
# ══════════════════════════════════════════════════════════════════════════════

def redact_path(path):
    """Return a relative path for cleaner log output."""
    if path is None:
        return None
    try:
        return os.path.relpath(path, _PROJECT_ROOT)
    except ValueError:
        return path


# ══════════════════════════════════════════════════════════════════════════════
#  Checkpoint resolution
# ══════════════════════════════════════════════════════════════════════════════

def _infer_from_ckpt_path(checkpoint: str) -> tuple[str, str, str]:
    """Infer (ds, task, model_name) from a checkpoint path.

    Expected layout: ``checkpoints/{ds}/{task}/{model}/{ts-id}/…``
    Returns ``(ds, task, model_name)`` — any may be ``None`` if the path
    doesn't match the expected layout.
    """
    info = checkpoint_info(checkpoint)
    if info:
        ds = "qme14s-sp" if info["task"] in {"energy", "forces"} else "qme14s-opt"
        return ds, info["task"], info["model_name"]
    parts = str(checkpoint).replace("\\", "/").split("/")
    try:
        idx = parts.index("checkpoints")
        ds = parts[idx + 1]
        task = parts[idx + 2]
        model_name = parts[idx + 3]
        return ds, task, model_name
    except (ValueError, IndexError):
        return None, None, None


def resolve_checkpoint(
    checkpoint: str | None = None,
    model_name: str | None = None,
    ds: str | None = None,
    task: str | None = None,
) -> tuple[str, str, str, str]:
    """Resolve a checkpoint path for the physical validation scripts.

    When *checkpoint* is given, ``ds`` / ``task`` / ``model_name`` are
    **inferred from the path** (``checkpoints/{ds}/{task}/{model}/…``)
    unless explicitly overridden.  When *checkpoint* is ``None``, the
    function searches ``checkpoints/{ds}/{task}/{model}/`` for the most
    recent ``latest.pth``.

    Parameters
    ----------
    checkpoint : str or None
        Explicit checkpoint path.
    model_name : str or None
        Model registry name.  Inferred from path when ``None``.
    ds : str or None
        Dataset short code.  Inferred from path when ``None``.
    task : str or None
        Task string.  Inferred from path when ``None``.

    Returns
    -------
    (ckpt_path, model_name, ds, task) : tuple[str, str, str, str]
    """
    if checkpoint is not None:
        # Infer everything from path, then let explicit args override
        inf_ds, inf_task, inf_model = _infer_from_ckpt_path(checkpoint)
        if ds is None:
            ds = inf_ds or "qme14s-sp"
        if task is None:
            task = inf_task or "energy-forces"
        if model_name is None:
            model_name = inf_model or "equiformer_v3_l6_c128_d6_grad"
        return os.path.abspath(checkpoint), model_name, ds, task

    # --- Auto-search ---
    ds = ds or "qme14s-sp"
    task = task or "energy-forces"
    model_name = model_name or "equiformer_v3_l6_c128_d6_grad"
    search = os.path.join(_PROJECT_ROOT, "checkpoints", ds, task, model_name)
    if not os.path.isdir(search):
        raise FileNotFoundError(
            f"No checkpoint directory found: {search}\n"
            f"  ds={ds}  task={task}  model={model_name}"
        )

    # Prefer latest.pth, fall back to epoch*.pth
    candidates = sorted(glob.glob(os.path.join(search, "*", "latest.pth")))
    if not candidates:
        candidates = sorted(glob.glob(os.path.join(search, "*", "epoch*.pth")))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint files in {search}")

    ckpt_path = candidates[-1]  # lexicographic ≈ chronological (ts-id dirs)
    return os.path.abspath(ckpt_path), model_name, ds, task


# ══════════════════════════════════════════════════════════════════════════════
#  Model loading
# ══════════════════════════════════════════════════════════════════════════════

class DetaNetEnergyForceAdapter(torch.nn.Module):
    """Expose a force-trained DetaNet's latent energy and its negative gradient.

    The energy has no calibrated absolute reference; use it only within the
    same molecular system. This adapter is inference-only.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model.grad_type = None
        self.model.task = "energy"

    def forward(self, data, return_loss=False):
        if return_loss:
            raise ValueError("DetaNetEnergyForceAdapter is inference-only")
        data = data.clone()
        with torch.enable_grad():
            data.pos = data.pos.detach().requires_grad_(True)
            energy = self.model(data, return_loss=False, detach=False)["energy"]
            forces = -torch.autograd.grad(energy.sum(), data.pos)[0]
        return {"energy": energy.detach(), "forces": forces.detach()}


def load_model(
    ckpt_path: str,
    task: str = "energy-forces",
    model_name: str | None = None,
    device: torch.device | str | None = None,
    strict: bool = False,
) -> tuple[torch.nn.Module, dict]:
    """Load a HARMONY EquiformerV3 / DetaNet from checkpoint.

    Returns ``(model, config_dict)`` where *config_dict* contains
    ``model_name``, ``task``, ``grad_props``, and ``is_grad``.
    The returned model is in ``eval()`` mode and has a ``.num_params``
    property (via ``@property`` on the model class).
    """
    if device is None:
        device = DEVICE

    info = checkpoint_info(ckpt_path)
    model_name = model_name or _infer_from_ckpt_path(ckpt_path)[2] or "equiformer_v3_l6_c128_d6_grad"
    state = load_weights(ckpt_path, device, task=task, model_name=model_name)
    strict = strict or bool(info)

    # Gradient-derived tasks: these have a grad_src in TASK_META and need
    # autograd to compute from their source (energy → forces/Hi/Hij,
    # dipole → dedipole, polar → depolar).
    _GRAD_DERIVED = {"forces", "Hi", "Hij", "dedipole", "depolar"}

    is_grad = model_name.endswith("_grad")
    if is_grad:
        grad_tasks = [t for t in task.split("-") if t in _GRAD_DERIVED]
        grad_props = "-".join(grad_tasks) if grad_tasks else None
    else:
        grad_props = None

    detanet_joint = model_name == "detanet_grad" and task == "energy-forces"
    model = models.build_model(
        model_name, task="forces" if detanet_joint else task,
        grad_props="forces" if detanet_joint else grad_props,
    ).to(device)

    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=strict or detanet_joint)
    if missing:
        print(f"  [utils] missing keys ({len(missing)}): {missing[:4]}…")
    if unexpected:
        print(f"  [utils] unexpected keys ({len(unexpected)}): {unexpected[:4]}…")
    if detanet_joint:
        model = DetaNetEnergyForceAdapter(model)
    model.eval()

    config = {
        "model_name": model_name,
        "task": task,
        "grad_props": grad_props,
        "is_grad": is_grad,
    }
    return model, config


# ══════════════════════════════════════════════════════════════════════════════
#  Structure sampling (LMDB → ASE Atoms)
# ══════════════════════════════════════════════════════════════════════════════

def resolve_structures(
    source: str = "val",
    n_samples: int = 8,
    seed: int = 42,
    min_atoms: int = 2,
    max_atoms: int = 32,
    min_bond_dist: float | None = None,
    target_n: int | None = None,
    structure_filter: str | None = None,
    ds: str = "qme14s-sp",
) -> tuple[list[tuple[str, "Atoms"]], dict]:
    """Sample molecular structures from a HARMONY LMDB dataset.

    Opens the LMDB, randomly samples *n_samples* entries, converts each
    to an ``ase.Atoms`` object, and filters by atom count / bond distance.

    Parameters
    ----------
    source : str
        LMDB split name (``"val"`` → ``test.lmdb``).
    n_samples : int
        Number of random samples to draw.
    seed : int
        RNG seed for reproducibility.
    min_atoms, max_atoms : int
        Atom-count filter (inclusive).
    min_bond_dist : float or None
        Reject structures with any interatomic distance below this (Å).
    target_n : int or None
        Stop after collecting this many valid structures (default: keep all).
    structure_filter : str or None
        Optional substring filter on the structure name.
    ds : str
        Dataset short code (default ``"qme14s-sp"``).

    Returns
    -------
    structures : list[(name, ase.Atoms)]
    sampling_meta : dict
    """
    from ase import Atoms  # local import to avoid top-level ASE requirement
    from scipy.spatial.distance import pdist

    # Map "val" → test split (HARMONY convention: test.lmdb)
    split = "test" if source == "val" else source

    lmdb_path = os.path.join(_PROJECT_ROOT, "datasets", ds, f"{split}.lmdb")
    if not os.path.isfile(lmdb_path):
        raise FileNotFoundError(f"LMDB not found: {lmdb_path}")

    # Use the HARMONY dataset classes for proper field extraction.
    from utils.dataloader import QMe14SDataset, QM9SDataset
    DSCLS = QMe14SDataset if "qme14s" in ds else QM9SDataset
    dataset = DSCLS(lmdb_path)
    n_total = len(dataset)

    rng = np.random.RandomState(seed)
    indices = rng.choice(n_total, size=min(n_samples, n_total), replace=False)

    structures: list[tuple[str, Atoms]] = []
    n_rejected = 0
    rejected_info: list[dict] = []

    for idx in indices:
        try:
            data = dataset[int(idx)]
        except Exception:
            continue

        # Extract atomic numbers and positions
        z = data.x
        if isinstance(z, torch.Tensor):
            z = z.cpu()
            if z.dim() > 1:
                z = z.squeeze(-1)
            z = z.numpy().astype(int).tolist()
        pos = data.pos.cpu().numpy()

        n_atoms = len(pos)
        if n_atoms < min_atoms or n_atoms > max_atoms:
            continue

        name = f"s{idx}"
        if structure_filter and structure_filter not in name:
            continue

        # Min-bond-distance filter
        if min_bond_dist is not None and n_atoms >= 2:
            dists = pdist(pos)
            min_d = float(np.min(dists))
            if min_d < min_bond_dist:
                n_rejected += 1
                rejected_info.append({
                    "name": name, "min_dist": min_d, "threshold": min_bond_dist,
                })
                continue

        atoms = Atoms(numbers=z, positions=pos)
        structures.append((name, atoms))

        if target_n is not None and len(structures) >= target_n:
            break

    sampling_meta = {
        "source": source,
        "ds": ds,
        "lmdb_path": redact_path(lmdb_path),
        "n_total": n_total,
        "n_sampled": len(indices),
        "n_kept": len(structures),
        "n_rejected": n_rejected,
        "min_bond_dist": min_bond_dist,
        "rejected": rejected_info,
    }
    return structures, sampling_meta
