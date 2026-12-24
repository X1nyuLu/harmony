"""Content fingerprints captured before execution; no claim of unseen-test performance."""
import hashlib
import json
import os
import fcntl
import time
import subprocess
from pathlib import Path

from .configuration import ROOT, METADATA_FILES


def file_identity(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def fingerprint(path):
    """Cache content hashes across processes; invalidate on filesystem identity changes."""
    path = Path(path).resolve()
    cache = Path(os.environ.get("HARMONY_FINGERPRINT_CACHE", ROOT / "results/harmony_mcp_fingerprints"))
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / (hashlib.sha256(str(path).encode()).hexdigest() + ".json")
    with entry.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity = file_identity(path)
        try:
            saved = json.loads(entry.read_text())
            # Some mounted filesystems coarsen timestamps: do not cache fresh writes.
            settled = time.time_ns() - max(identity[3:]) > 2_000_000_000
            if settled and saved["identity"] == identity and saved["result"]["path"] == str(path):
                return saved["result"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        result = _hash_file(path)
        if identity != file_identity(path):
            raise RuntimeError(f"Asset changed while hashing: {path}")
        temporary = entry.with_suffix(".tmp")
        temporary.write_text(json.dumps({"identity": identity, "result": result}))
        temporary.replace(entry)
        return result


def _hash_file(path):
    path = Path(path).resolve()
    before = file_identity(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if before != file_identity(path):
        raise RuntimeError(f"Asset changed while hashing: {path}")
    return {"path": str(path), "bytes": after.st_size, "sha256": digest.hexdigest()}


def runtime_files(files):
    """Separate executable dependencies from benchmark authoring/audit-only code.

    Keep model/physics/utils trees conservatively; only filter MCP orchestration
    and dataset authoring scripts with explicit inference entry-point allowlists.
    """
    mcp = {"__init__.py", "backend.py", "configuration.py", "analysis.py",
           "provenance.py", "worker.py", "verification.py", "inverse_worker.py",
           "proposal.py"}
    scripts = {"predict_smiles.py", "build_full_ml_dataset.py"}
    selected = {}
    for key, value in files.items():
        if key.startswith("code:harmony_mcp/") and key.removeprefix("code:harmony_mcp/") not in mcp:
            continue
        if key.startswith("code:scripts/harmospec/") and key.removeprefix("code:scripts/harmospec/") not in scripts:
            continue
        selected[key] = value
    return selected


def capture(state, directory):
    request_file = directory / "request.json"
    import json
    request = json.loads(request_file.read_text()) if request_file.is_file() else {}
    config = state.get("deployment") or request.get("config")
    files = {}
    if config:
        files.update({f"checkpoint:{k}": fingerprint(v) for k, v in config["checkpoints"].items()})
        files.update({f"metadata:{name}": fingerprint(Path(config["metadata_dir"]) / name) for name in METADATA_FILES})
    elif request.get("checkpoint"):
        files["checkpoint:generator"] = fingerprint(request["checkpoint"])
        legacy = Path(request["legacy_repo"])
        for folder in ("models", "utils"):
            for path in sorted((legacy / folder).rglob("*")):
                if path.is_file() and path.suffix in {".py", ".json", ".txt"}:
                    files[f"legacy:{path.relative_to(legacy)}"] = fingerprint(path)
        files["legacy:inference"] = fingerprint(legacy / "scripts/infer_lm.py")
        if request.get('peptide_profile'):
            files['peptide:library'] = fingerprint(request['peptide_profile']['library'])
            files['peptide:projection'] = fingerprint(ROOT/'scripts/peptide/bleu_projection.py')
    if request_file.exists():
        files["request"] = fingerprint(request_file)
    for modality, spec in request.get("observed", {}).items():
        files[f"input:{modality}"] = fingerprint(spec["path"])
    folders = ["harmony_mcp"] + (["models", "utils", "physical_validation", "scripts/conformers", "scripts/harmospec"] if config else [])
    for folder in folders:
        for path in sorted((ROOT / folder).rglob("*.py")):
            files[f"code:{path.relative_to(ROOT)}"] = fingerprint(path)
    if config:
        for name in ("pred_spectrum.py", "regression_eval.py"):
            files[f"code:{name}"] = fingerprint(ROOT / name)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return {"git_head": git.stdout.strip() if git.returncode == 0 else None,
            "files": files, "scope": "Pre-execution content hashes; working tree may differ from git HEAD. No training-overlap guarantee."}
