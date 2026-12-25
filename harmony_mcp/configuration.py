"""Portable paths, resolved relative to the deployment JSON, not the caller's cwd."""
import json
import os
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METADATA_FILES = ("metadata_schema.json", "metadata_vocab.json", "metadata_train_stats.json")
CHECKPOINT_FLAGS = {
    "energy": "--energy-ckpt", "forces": "--force-ckpt",
    "Hi": "--Hi-ckpt", "Hij": "--Hij-ckpt", "dedipole": "--dedipole-ckpt",
    "depolar": "--depolar-ckpt", "harmonet": "--harmonet-ckpt",
}
VIB2MOL_RUN = (
    "checkpoints/sdbs/ir-raman-kekule_smiles-formula/"
    "vib2mol_matching_shared_mask/2026-10-02-04-52-530e83/"
)


def load_vib2mol_config(config):
    """Resolve the two allowed generators; never accept an agent-supplied path."""
    base = (Path(config["config_path"]).parent / config.get("base_dir", ".")).resolve()
    values = config.get("vib2mol", {})
    legacy = Path(os.environ.get("HARMONY_VIB2MOL_REPO") or
                  base / values.get("repo", "../vib2mol-v1")).resolve()
    python = Path(os.environ.get("HARMONY_VIB2MOL_PYTHON") or
                  base / values.get("python", ".venv-vib2mol-v1/bin/python")).absolute()
    checkpoints = values.get("checkpoints", {})
    paths = {}
    for name, filename, env_name in (
        ("best", "epoch590_acc76.pth", "HARMONY_VIB2MOL_CKPT"),
        ("final", "epoch999.pth", "HARMONY_VIB2MOL_FINAL_CKPT"),
    ):
        path = Path(os.environ.get(env_name) or checkpoints.get(name, VIB2MOL_RUN + filename))
        paths[name] = str((legacy / path).resolve())
    default = values.get("default_generator", "best")
    if default != "best":
        raise ValueError("The default Vib2Mol generator must be best")
    return {"repo": str(legacy), "python": str(python),
            "default_generator": default, "checkpoints": paths}


def validate_vib2mol_assets(config):
    values = load_vib2mol_config(config)
    paths = [Path(values["python"]), Path(values["repo"]) / "scripts/infer_lm.py"]
    paths.extend(Path(path) for path in values["checkpoints"].values())
    for tokenizer in ("MolTokenizer", "FormulaTokenizer"):
        directory = Path(values["repo"]) / "models" / tokenizer
        paths.append(directory / "tokenizer_config.json")
        if not any((directory / name).is_file() for name in ("tokenizer.json", "vocab.json", "vocab.txt")):
            raise FileNotFoundError(f"Missing local tokenizer vocabulary: {directory}")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Vib2Mol assets: " + ", ".join(missing))
    return values


def harmonet_paths(base, checkpoint, metadata_dir):
    """Keep a custom HarmoNet checkpoint paired with its own encoding files."""
    ckpt, metadata = os.environ.get("HARMONY_HARMONET_CKPT"), os.environ.get("HARMONY_METADATA_DIR")
    if bool(ckpt) != bool(metadata):
        raise ValueError("Set HARMONY_HARMONET_CKPT and HARMONY_METADATA_DIR together.")
    if ckpt:
        return (base / Path(ckpt).expanduser()).resolve(), (base / Path(metadata).expanduser()).resolve()
    return Path(checkpoint), Path(metadata_dir)


def load_config(path=None):
    path = Path(path or os.environ.get("HARMONY_DEPLOYMENT_CONFIG") or
                ROOT / "harmony_mcp/deployment.json").expanduser().resolve()
    config = json.loads(path.read_text())
    if config.get("schema") != "harmony-mcp-deployment-v1":
        raise ValueError("Unsupported HARMONY deployment schema")
    base = (path.parent / config.get("base_dir", ".")).resolve()
    # Relocate only the source checkout's default weights. Bundles and custom
    # deployments specify their own paths and may also use "metadata".
    if path == ROOT / "harmony_mcp/deployment.json" and os.environ.get("HARMONY_MODEL_DIR"):
        weights = Path(os.environ["HARMONY_MODEL_DIR"]).expanduser().resolve() / "checkpoints"
        for key in CHECKPOINT_FLAGS:
            if config["checkpoints"][key] == f"../harmony-hf/checkpoints/{key}.safetensors":
                config["checkpoints"][key] = str(weights / f"{key}.safetensors")
    config["checkpoints"] = {key: str((base / config["checkpoints"][key]).resolve())
                             for key in CHECKPOINT_FLAGS}
    for key in ("metadata_dir", "output_dir"):
        config[key] = str((base / config[key]).resolve())
    ckpt, metadata = harmonet_paths(base, config["checkpoints"]["harmonet"], config["metadata_dir"])
    config["checkpoints"]["harmonet"] = str(ckpt)
    config["metadata_dir"] = str(metadata)
    window, order = config["sg_window"], config["sg_order"]
    if not isinstance(window, int) or not isinstance(order, int) or (window != 0 and not (3 <= window <= 1024 and 0 <= order < window)) or order < 0:
        raise ValueError("Invalid SG window/order")
    config["config_path"] = str(path)
    if config.get('profile') == 'peptide':
        config['peptide_library'] = str((base / config['peptide_library']).resolve())
        if config.get('fixed_cache_dir'):
            config['fixed_cache_dir'] = str((base / config['fixed_cache_dir']).resolve())
    if os.environ.get("HARMONY_DEVICE"):
        config["device"] = os.environ["HARMONY_DEVICE"]
    if os.environ.get('HARMONY_CPU_ONLY') == '1':
        config['device'] = 'cpu'
    return config


def validate_assets(config):
    paths = [Path(p) for p in config["checkpoints"].values()]
    paths += [Path(config["metadata_dir"]) / name for name in METADATA_FILES]
    if config.get('profile') == 'peptide':
        paths.append(Path(config['peptide_library']))
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing deployment assets: " + ", ".join(missing))


def forward_render_flags(config):
    """Explicit rendering settings for a deployment profile."""
    values = config.get('render', {})
    flags = {'raman_wavelength_nm': '--raman-wavelength', 'ir_fwhm_cm1': '--ir-fwhm',
             'raman_fwhm_cm1': '--raman-fwhm', 'frequency_scale': '--scale'}
    return [item for key, flag in flags.items() if key in values
            for item in (flag, str(values[key]))]


def resolve_device(requested, default):
    """Apply the benchmark's execution-device policy to a tool request."""
    if os.environ.get("HARMONY_CPU_ONLY") == "1":
        if os.environ.get("HARMONY_GPU_ONLY") == "1":
            raise ValueError("HARMONY_CPU_ONLY and HARMONY_GPU_ONLY conflict")
        return "cpu"
    device = requested or default
    if os.environ.get("HARMONY_GPU_ONLY") == "1":
        if not str(default).startswith("cuda"):
            raise ValueError("GPU-only execution requires a CUDA deployment device")
        if device == "cpu":
            device = default
    return device


def validate_metadata(metadata, config, allow_lists=True):
    """Reject misspelled/unsupported conditions instead of silently using unknown."""
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    vocab = json.loads((Path(config["metadata_dir"]) / "metadata_vocab.json").read_text())
    fields = {"sample_phase", "preparation", "matrix_high", "matrix_low", "matrix_boundary_cm1"}
    def condition(value):
        if not isinstance(value, dict) or set(value) - fields:
            raise ValueError("Unknown metadata field; use sample_phase, preparation, matrix_high, matrix_low, matrix_boundary_cm1")
        result = dict(value)
        for field, item in value.items():
            if field == "matrix_boundary_cm1":
                if item is not None and (isinstance(item, bool) or not isinstance(item, (float, int)) or not math.isfinite(item) or not 400 <= item <= 4000):
                    raise ValueError("matrix_boundary_cm1 must be null or finite in 400–4000")
            else:
                if not isinstance(item, str) or item.lower() not in vocab[field]:
                    raise ValueError(f"Unsupported {field}: {item!r}; allowed: {list(vocab[field])}")
                result[field] = item.lower()
        return result
    if set(metadata) & {"ir", "raman"}:
        if set(metadata) - {"ir", "raman"}:
            raise ValueError("Do not mix modality-specific and common metadata fields")
        result = {}
        for key, value in metadata.items():
            if isinstance(value, list):
                if not allow_lists or not value:
                    raise ValueError("Supply one nonempty condition per modality")
                result[key] = [condition(v) for v in value]
            else:
                result[key] = condition(value)
        return result
    return condition(metadata)
