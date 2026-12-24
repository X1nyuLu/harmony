"""Freeze scientific assets and policy before an agent benchmark or resume."""
from pathlib import Path

from .configuration import (
    ROOT, METADATA_FILES, load_config, validate_assets, validate_vib2mol_assets,
)
from .guidance import guidance_for_version
from .provenance import fingerprint


def capture_backend_protocol(guidance_version, cpu_only=False):
    """Use content identities, not host-specific paths, for cross-VPS comparison."""
    config = load_config()
    validate_assets(config)
    inverse = validate_vib2mol_assets(config)
    files = {f"forward:{key}": Path(value)
             for key, value in config["checkpoints"].items()}
    files.update({f"generator:{key}": Path(value)
                  for key, value in inverse["checkpoints"].items()})
    files.update({f"metadata:{name}": Path(config["metadata_dir"]) / name
                  for name in METADATA_FILES})
    files["legacy:inference"] = Path(inverse["repo"]) / "scripts/infer_lm.py"
    if config.get('profile') == 'peptide':
        files['peptide:library'] = Path(config['peptide_library'])
        files['peptide:projection'] = ROOT/'scripts/peptide/bleu_projection.py'
    for folder in ("models", "utils"):
        for path in sorted((Path(inverse["repo"]) / folder).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".json", ".txt"}:
                files[f"legacy:{path.relative_to(inverse['repo'])}"] = path
    for folder in ("harmony_mcp", "models", "utils", "physical_validation",
                   "scripts/conformers", "scripts/harmospec"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            if folder == "harmony_mcp" and path.name.startswith("test_"):
                continue
            files[f"code:{path.relative_to(ROOT)}"] = path
    for name in ("pred_spectrum.py", "regression_eval.py"):
        files[f"code:{name}"] = ROOT / name
    identities = {name: fingerprint(path) for name, path in files.items()}
    import hashlib
    return {
        "schema": "harmony-agent-backend-v1",
        "guidance_version": guidance_version,
        "guidance_sha256": hashlib.sha256(
            guidance_for_version(guidance_version).encode()).hexdigest(),
        "sg_window": config["sg_window"], "sg_order": config["sg_order"],
        "device": "cpu" if cpu_only else config["device"],
        "default_generator": inverse["default_generator"],
        "generator_model": "vib2mol_matching_shared_mask",
        "seed": 624,
        "profile": config.get('profile', 'small_molecule'),
        "peptide_formula": config.get('peptide_formula', False),
        "render": config.get('render', {}),
        "files": {name: {"bytes": value["bytes"], "sha256": value["sha256"]}
                  for name, value in identities.items()},
    }


def validate_backend_protocol(saved, actual):
    if saved is None:
        raise ValueError("This MCP run has no frozen backend protocol. Do not mix old "
                         "and new checkpoints; start a new output directory with --selection.")
    if saved != actual:
        changed = [key for key in set(saved) | set(actual)
                   if saved.get(key) != actual.get(key)]
        raise ValueError("MCP backend changed since the run was frozen: " +
                         ", ".join(sorted(changed)) + ". Use a new output directory.")
