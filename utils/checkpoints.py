"""Load public HARMONY tensors and legacy training checkpoints."""
from pathlib import Path

import torch


def checkpoint_info(path):
    """Read the self-describing public header without inspecting training state."""
    if Path(path).suffix != ".safetensors":
        return {}
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        info = handle.metadata() or {}
    if not info.get("model_name") or not info.get("task"):
        raise ValueError(f"Missing HARMONY model_name or task metadata in {path}")
    return info


def load_weights(path, device, *, task=None, model_name=None):
    """Return the model state only, preserving the original dtype and buffers."""
    if Path(path).suffix == ".safetensors":
        from safetensors.torch import load_file
        info = checkpoint_info(path)
        for field, expected in (("task", task), ("model_name", model_name)):
            if expected and info[field] != expected:
                raise ValueError(f"{path} has {field}={info[field]}, expected {expected}")
        return load_file(str(path), device=str(device))
    payload = torch.load(path, map_location=device, weights_only=True)
    return payload.get("model", payload)
