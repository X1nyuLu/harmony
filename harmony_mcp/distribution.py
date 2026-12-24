"""Package the forward/inverse STDIO MCP without datasets or host credentials."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import time

from .configuration import (
    ROOT, METADATA_FILES, load_config, load_vib2mol_config, validate_assets,
)
from .deploy import sha256


RUNTIME_MODULES = (
    "__init__.py", "server.py", "backend.py", "configuration.py", "analysis.py",
    "chemistry.py", "guidance.py", "proposal.py", "provenance.py",
    "verification.py", "worker.py", "inverse_worker.py", "smoke.py",
    "integration_smoke.py", "distribution.py", "deploy.py",
)
TOOLS = (
    "inspect_spectrum", "compare_spectra", "get_job_status", "submit_prediction",
    "rank_candidate_spectra", "submit_candidate_verification", "propose_structures",
    "extract_spectral_peaks", "validate_structures",
)


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or name in {"", "."}:
        raise ValueError(f"Unsafe bundle path: {name}")
    return path


def collect_files(config, include_weights=False, root=ROOT):
    """Explicit code/resource allowlist; never traverse results or training data."""
    root = Path(root)
    native = load_vib2mol_config(config)
    legacy = Path(native["repo"])
    files = {}

    def add(source, destination):
        source = Path(source)
        safe_relative(destination)
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Missing file or unsupported symlink: {source}")
        files[destination] = source

    for source in sorted(root.glob("*.py")):
        add(source, source.name)
    for folder in ("models", "utils", "physical_validation", "trainers", "scripts/conformers"):
        for source in sorted((root / folder).rglob("*")):
            if "__pycache__" in source.parts:
                continue
            if source.is_file() and (source.suffix == ".py" or
                                     (folder == "models" and source.suffix == ".pt")):
                add(source, source.relative_to(root).as_posix())
    for name in ("scripts/__init__.py", "scripts/harmospec/__init__.py", "config.yaml",
                 "scripts/harmospec/predict_smiles.py", "scripts/harmospec/build_full_ml_dataset.py"):
        if (root / name).is_file():
            add(root / name, name)
    for name in RUNTIME_MODULES:
        add(root / "harmony_mcp" / name, "harmony_mcp/" + name)
    for name in ("requirements.txt", "requirements-runtime.txt", "requirements-inverse.txt", "DEPLOYMENT.md"):
        add(root / "harmony_mcp" / name, "harmony_mcp/" + name)
    add(root / "harmony_mcp/launch.py", "launch.py")
    add(root / "harmony_mcp/DEPLOYMENT.md", "README.md")
    add(root / "harmony_mcp/DISTRIBUTION_NOTICE.md", "DISTRIBUTION_NOTICE.md")
    for folder in ("models", "utils"):
        for source in sorted((legacy / folder).rglob("*.py")):
            if "__pycache__" not in source.parts:
                add(source, "vib2mol_runtime/" + source.relative_to(legacy).as_posix())
    for tokenizer in ("MolTokenizer", "FormulaTokenizer"):
        for source in sorted((legacy / "models" / tokenizer).iterdir()):
            if source.suffix in {".json", ".txt"}:
                add(source, f"vib2mol_runtime/models/{tokenizer}/{source.name}")
        directory = legacy / "models" / tokenizer
        if not (directory / "tokenizer_config.json").is_file() or not any(
            (directory / name).is_file() for name in ("tokenizer.json", "vocab.json", "vocab.txt")
        ):
            raise ValueError(f"Incomplete tokenizer: {tokenizer}")
    add(legacy / "scripts/infer_lm.py", "vib2mol_runtime/scripts/infer_lm.py")
    add(legacy / "LICENSE", "vib2mol_runtime/LICENSE")
    for name in ("LICENSE", "NOTICE"):
        if (root / name).is_file():
            add(root / name, name)
    for source in sorted((root / "licenses").glob("*.txt")):
        add(source, "licenses/" + source.name)
    for name in METADATA_FILES:
        add(Path(config["metadata_dir"]) / name, "metadata/" + name)

    portable = {
        "schema": config["schema"], "base_dir": "..", "device": config["device"],
        "metadata_dir": "metadata", "output_dir": "results/harmony_mcp",
        "sg_window": config["sg_window"], "sg_order": config["sg_order"],
        "checkpoints": {key: f"checkpoints/{key}{Path(value).suffix}"
                        for key, value in config["checkpoints"].items()},
        "vib2mol": {"repo": "vib2mol_runtime", "python": ".venv-inverse/bin/python",
                    "default_generator": "best",
                    "checkpoints": {key: f"checkpoints/{key}.pth" for key in native["checkpoints"]}},
    }
    required = {portable["checkpoints"][key]: Path(value) for key, value in config["checkpoints"].items()}
    required.update({f"vib2mol_runtime/checkpoints/{key}.pth": Path(value)
                     for key, value in native["checkpoints"].items()})
    if include_weights:
        validate_assets(config)
        for name, source in required.items():
            add(source, name)
    generated = {
        "harmony_mcp/deployment.json": json_bytes(portable),
        "opencode.example.json": json_bytes(client_config(Path("/PATH/TO/harmony-mcp"), "opencode")),
        "mcp-client.example.json": json_bytes(client_config(Path("/PATH/TO/harmony-mcp"), "generic")),
    }
    resources = [{"path": name, "included": include_weights} for name in sorted(required)]
    return files, generated, resources


def client_config(bundle, client="opencode", python=None, inverse_python=None, device="cuda:0"):
    bundle = Path(bundle).resolve()
    python = Path(python).resolve() if python else bundle / ".venv/bin/python"
    inverse_python = Path(inverse_python).resolve() if inverse_python else bundle / ".venv-inverse/bin/python"
    environment = {
        "HARMONY_DEPLOYMENT_CONFIG": str(bundle / "harmony_mcp/deployment.json"),
        "HARMONY_VIB2MOL_PYTHON": str(inverse_python),
        "HARMONY_TOOL_SETTING": "both", "HARMONY_DEVICE": device,
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }
    if device == "cpu":
        environment["HARMONY_CPU_ONLY"] = "1"
    command = [str(python), str(bundle / "launch.py")]
    if client == "opencode":
        return {"$schema": "https://opencode.ai/config.json", "mcp": {"harmony": {
            "type": "local", "command": command, "enabled": True,
            "environment": environment, "timeout": 30000}}}
    return {"mcpServers": {"harmony": {"command": command[0], "args": command[1:], "env": environment}}}


def build(output, config_path=None, include_weights=False):
    output = Path(output).resolve()
    if not output.name.endswith(".tar.gz"):
        raise ValueError("Archive output must end with .tar.gz")
    checksum_path = output.with_name(output.name + ".sha256")
    if output.exists() or checksum_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing distribution: {output}")
    config = load_config(config_path)
    files, generated, resources = collect_files(config, include_weights)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    manifest = {
        "schema": "harmony-mcp-distribution-v2", "status": "complete",
        "mode": "full" if include_weights else "source", "transport": "stdio",
        "created_at_unix": time.time(), "git_head": git.stdout.strip() if git.returncode == 0 else None,
        "snapshot": "Current working-tree files; not a claim of a clean commit.",
        "tools": list(TOOLS), "resources": resources,
        "protocol": {"seam_checkpoint": True, "sg_window": config["sg_window"], "sg_order": config["sg_order"],
                     "default_generator": "best", "expanded_generator": "final"},
        "files": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".harmony-pack-", dir=output.parent) as temporary:
        archive_path = Path(temporary) / "archive.tar.gz"
        with tarfile.open(archive_path, "w:gz", compresslevel=1) as archive:
            for name, source in sorted(files.items()):
                before = source.stat()
                if source.suffix in {".pth", ".safetensors"}:
                    print(json.dumps({"packing": name, "bytes": before.st_size}), flush=True)
                digest = sha256(source)
                info = archive.gettarinfo(str(source), arcname="harmony-mcp/" + name)
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with source.open("rb") as handle:
                    archive.addfile(info, handle)
                after = source.stat()
                if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise RuntimeError(f"Source changed while packing: {name}")
                manifest["files"][name] = {"bytes": before.st_size, "sha256": digest}
            for name, content in sorted(generated.items()):
                _add_bytes(archive, name, content)
                manifest["files"][name] = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            _add_bytes(archive, "manifest.json", json_bytes(manifest))
        checksum = sha256(archive_path)
        # Exclusive publish: another process cannot silently replace a distribution.
        os.link(archive_path, output)
        with checksum_path.open("x") as handle:
            handle.write(f"{checksum}  {output.name}\n")
    report = {"archive": str(output), "mode": manifest["mode"], "bytes": output.stat().st_size,
              "files": len(manifest["files"]), "sha256": checksum}
    print(json.dumps(report), flush=True)
    return report


def _add_bytes(archive, name, content):
    info = tarfile.TarInfo("harmony-mcp/" + str(safe_relative(name)))
    info.size = len(content)
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(content))


def verify(bundle):
    bundle = Path(bundle).resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("schema") != "harmony-mcp-distribution-v2" or manifest.get("status") != "complete":
        raise ValueError("Unsupported or incomplete distribution")
    for name, expected in manifest["files"].items():
        safe_relative(name)
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or not path.is_file() or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Integrity check failed: {name}")
    if manifest["mode"] == "full":
        # Validation of interpreter installation is separate from archive integrity.
        config = load_config(bundle / "harmony_mcp/deployment.json")
        validate_assets(config)
        native = load_vib2mol_config(config)
        for filename in native["checkpoints"].values():
            if not Path(filename).is_file():
                raise FileNotFoundError(filename)
    report = {"verified": True, "mode": manifest["mode"], "files": len(manifest["files"]),
              "weights_included": manifest["mode"] == "full",
              "note": "File integrity only; run smoke and integration_smoke to test the installed runtime."}
    print(json.dumps(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    packing = sub.add_parser("build")
    packing.add_argument("--output", type=Path, required=True)
    packing.add_argument("--config", type=Path)
    packing.add_argument("--include-weights", action="store_true")
    checking = sub.add_parser("verify")
    checking.add_argument("--bundle", type=Path, required=True)
    settings = sub.add_parser("client-config")
    settings.add_argument("--bundle", type=Path, required=True)
    settings.add_argument("--client", choices=("opencode", "generic"), default="opencode")
    settings.add_argument("--python", type=Path)
    settings.add_argument("--inverse-python", type=Path)
    settings.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "build":
        build(args.output, args.config, args.include_weights)
    elif args.action == "verify":
        verify(args.bundle)
    else:
        print(json.dumps(client_config(args.bundle, args.client, args.python, args.inverse_python, args.device), indent=2))


if __name__ == "__main__":
    main()
