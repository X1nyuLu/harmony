"""Build and verify a relocatable local-STDIO inference bundle (no training datasets)."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil

from .configuration import ROOT, METADATA_FILES, load_config, validate_assets


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def pack(output, config_path=None):
    config = load_config(config_path)
    validate_assets(config)
    output = output.resolve()
    # Never overwrite a bundle or allow partial output to look complete.
    output.mkdir(parents=True, exist_ok=False)
    files = []

    def copy(source, relative):
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        files.append(relative.as_posix())

    # Snapshot working-tree inference dependencies, including uncommitted fixes.
    # No virtual environments, datasets, manuscript, logs or training runs.
    for source in sorted(ROOT.glob("*.py")):
        copy(source, source.relative_to(ROOT))
    for folder in ("models", "utils", "physical_validation", "trainers", "harmony_mcp",
                   "scripts/conformers", "scripts/harmospec"):
        for source in sorted((ROOT / folder).rglob("*")):
            if source.is_file() and source.suffix in {".py", ".pt", ".json", ".md", ".txt", ".toml"} and "__pycache__" not in source.parts:
                copy(source, source.relative_to(ROOT))
    for name in ("scripts/__init__.py", "config.yaml"):
        if (ROOT / name).is_file():
            copy(ROOT / name, Path(name))

    for source in [ROOT / "LICENSE", ROOT / "NOTICE", *sorted((ROOT / "licenses").glob("*.txt"))]:
        if source.is_file():
            copy(source, source.relative_to(ROOT))

    portable = {"schema": config["schema"], "base_dir": "..", "metadata_dir": "metadata",
                "output_dir": "results/harmony_mcp", "device": config["device"],
                "sg_window": config["sg_window"], "sg_order": config["sg_order"], "checkpoints": {}}
    for key, source in config["checkpoints"].items():
        relative = Path("checkpoints") / f"{key}{Path(source).suffix}"
        print(f"Copying {key}", flush=True)
        copy(Path(source), relative)
        portable["checkpoints"][key] = relative.as_posix()
    for name in METADATA_FILES:
        copy(Path(config["metadata_dir"]) / name, Path("metadata") / name)
    write_json(output / "harmony_mcp/deployment.json", portable)
    # Don't ship a misleading machine-specific example TOML.
    (output / "harmony_mcp/codex.example.toml").unlink(missing_ok=True)
    files = sorted(set(files) - {"harmony_mcp/codex.example.toml"})
    packages = {}
    for name in ("torch", "torch-geometric", "e3nn", "numpy", "rdkit", "ase", "mcp"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    write_json(output / "environment.json", {"python": platform.python_version(), "packages": packages,
                                            "note": "Source interpreter versions, not a cross-platform lockfile."})
    files.append("environment.json")
    manifest = {"schema": "harmony-mcp-bundle-v1", "status": "complete",
                "files": {name: {"bytes": (output / name).stat().st_size,
                                 "sha256": sha256(output / name)} for name in files}}
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"bundle": str(output), "files": len(files),
                      "bytes": sum(row["bytes"] for row in manifest["files"].values())}))


def verify(bundle):
    bundle = bundle.resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("schema") != "harmony-mcp-bundle-v1" or manifest.get("status") != "complete":
        raise ValueError("Incomplete or unsupported bundle")
    for name, expected in manifest["files"].items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle):
            raise ValueError(f"Unsafe manifest path: {name}")
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Integrity check failed: {name}")
    validate_assets(load_config(bundle / "harmony_mcp/deployment.json"))
    print(json.dumps({"verified": True, "files": len(manifest["files"]), "bundle": str(bundle)}))


def codex_config(bundle, python):
    bundle = bundle.resolve()
    python = python.resolve() if python else bundle / ".venv/bin/python"
    print('[mcp_servers.harmony]')
    print(f'command = {json.dumps(str(python))}')
    print('args = ["-m", "harmony_mcp.server"]')
    print(f'cwd = {json.dumps(str(bundle))}')
    print('[mcp_servers.harmony.env]')
    print(f'HARMONY_DEPLOYMENT_CONFIG = {json.dumps(str(bundle / "harmony_mcp/deployment.json"))}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    packing = sub.add_parser("pack")
    packing.add_argument("--output", required=True, type=Path)
    packing.add_argument("--config", type=Path)
    checking = sub.add_parser("verify")
    checking.add_argument("--bundle", required=True, type=Path)
    settings = sub.add_parser("codex-config")
    settings.add_argument("--bundle", required=True, type=Path)
    settings.add_argument("--python", type=Path)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.output, args.config)
    elif args.action == "verify":
        verify(args.bundle)
    else:
        codex_config(args.bundle, args.python)


if __name__ == "__main__":
    main()
