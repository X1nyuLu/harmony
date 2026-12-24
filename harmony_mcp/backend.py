"""File-based spectra and asynchronous jobs; no MCP dependency here."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

import numpy as np

from .configuration import CHECKPOINT_FLAGS, load_config, resolve_device, validate_assets, validate_metadata

ROOT = Path(__file__).resolve().parents[1]
JOBS = None  # Optional override for isolated tests; production uses deployment.json.
DEFAULT_HARMONET_CKPT = ROOT.parent / "harmony-hf/checkpoints/harmonet.safetensors"
DEFAULT_METADATA_DIR = ROOT.parent / "harmony-hf/metadata"


def resolve_spectrum_path(path):
    """Use the same input root for reading spectra and recording their provenance."""
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = Path(os.environ.get('HARMONY_INPUT_DIR', ROOT)) / path
    return path.resolve()


def spectrum(path, column=1):
    """Read numeric TXT/CSV or HARMONY CSV; never convert transmittance silently."""
    path = resolve_spectrum_path(path)
    with path.open() as handle:
        first = handle.readline().strip()
    skiprows = int(first.split(",")[0].strip() == "wavenumber_cm1")
    values = np.loadtxt(path, delimiter="," if path.suffix.lower() == ".csv" else None,
                        skiprows=skiprows, ndmin=2)
    if column < 1 or column >= values.shape[1] or len(values) < 3:
        raise ValueError("Need at least three rows: wavenumber then intensity; choose a valid column.")
    values = values[:, [0, column]]
    if not np.isfinite(values).all():
        raise ValueError("Spectrum contains NaN/Inf.")
    values = values[np.argsort(values[:, 0])]
    if np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("Duplicate wavenumbers are not supported.")
    return values


def inspect_spectrum(path: str, column: int = 1) -> dict:
    """Inspect numeric TXT/CSV or HARMONY CSV: cm^-1 in column 0, intensity in selected column."""
    values = spectrum(path, column)
    return {"points": len(values), "wavenumber_cm1": [float(values[0, 0]), float(values[-1, 0])],
            "intensity_range": [float(values[:, 1].min()), float(values[:, 1].max())],
            "assumption": "Column 0 is cm^-1; selected intensity must already be absorbance/Raman intensity."}


def compare_spectra(reference: str, prediction: str, reference_column: int = 1,
                    prediction_column: int = 1) -> dict:
    """Compare two numeric spectrum files over their shared range; report coverage."""
    a, b = spectrum(reference, reference_column), spectrum(prediction, prediction_column)
    mask = (a[:, 0] >= b[0, 0]) & (a[:, 0] <= b[-1, 0])
    if mask.sum() < 3:
        raise ValueError("Fewer than three reference points in shared range.")
    x = a[mask, 1]
    y = np.interp(a[mask, 0], b[:, 0], b[:, 1])
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if norm == 0:
        raise ValueError("Cosine is undefined for a zero spectrum.")
    pearson = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
    return {"cosine": float(np.dot(x, y) / norm), "pearson": pearson,
            "points": int(mask.sum()), "reference_coverage": float(mask.mean()),
            "range_cm1": [float(a[mask, 0][0]), float(a[mask, 0][-1])],
            "protocol": "Linear interpolation onto reference points in shared range; no smoothing or shifts."}


def job_directory(job_id):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("Invalid job_id.")
    return (JOBS or Path(load_config()["output_dir"])) / job_id


def save_state(directory, state):
    temporary = directory / "state.tmp"
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(directory / "state.json")


def get_job_status(job_id: str, wait_seconds: float = 0, compact: bool = False) -> dict:
    """Return status and completed results. Prefer wait_seconds=20, compact=True when polling.

    Wait is bounded to 30 seconds and returns early on completion/failure.
    compact=False includes deployment details and recent logs for debugging.
    """
    if not 0 <= wait_seconds <= 30:
        raise ValueError("wait_seconds must be between 0 and 30.")
    directory = job_directory(job_id)
    state = json.loads((directory / "state.json").read_text())
    deadline = time.monotonic() + wait_seconds
    while state["status"] not in {"completed", "failed"} and time.monotonic() < deadline:
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
        state = json.loads((directory / "state.json").read_text())
    log = directory / "run.log"
    if log.exists() and (not compact or state["status"] == "failed"):
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 4000))
            state["log_tail"] = handle.read().decode(errors="replace")
    report = directory / state.get("report_path", "prediction/report.json")
    if state["status"] == "completed":
        state["report"] = json.loads(report.read_text())
        state["artifacts"] = [str(p) for p in sorted(report.parent.iterdir()) if p.is_file()]
    if compact:
        state = {k: v for k, v in state.items() if k not in {"command", "deployment"}}
    return state


def submit_prediction(smiles: str, metadata: dict | None = None, device: str | None = None) -> dict:
    """Submit SMILES -> harmonic and experimental IR/Raman using seam + configured SG (default 14,3).

    Missing metadata means unknown.

    Scientific fields: sample_phase, preparation, matrix_high, matrix_low,
    matrix_boundary_cm1. Use ir/raman keys for modality-specific conditions.
    unknown means unspecified; none means explicitly no matrix (matrix fields only).
    'Solid powder' alone sets solid/powder, not matrix=none; leave matrices unknown.
    'KBr pellet' sets preparation=kbr_disc and both matrices=kbr, not a presumed phase.
    Returns job_id immediately; use get_job_status to retrieve results.
    """
    if not smiles.strip() or len(smiles) > 10000:
        raise ValueError("Provide a nonempty SMILES of at most 10000 characters.")
    config = load_config()
    device = resolve_device(device, config["device"])
    if not re.fullmatch(r"cpu|cuda(?::\d+)?", device):
        raise ValueError("Use cpu, cuda, or cuda:N.")
    # An explicit empty condition means unknown, rather than selecting common conditions.
    metadata = {} if metadata is None else metadata
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object, optionally keyed by ir/raman.")
    validate_assets(config)
    metadata = validate_metadata(metadata, config)
    job_id = uuid.uuid4().hex
    directory = job_directory(job_id)
    directory.mkdir(parents=True)
    command = [os.environ.get("HARMONY_PYTHON", sys.executable), "-u",
               str(ROOT / "scripts/harmospec/predict_smiles.py"), "--smiles", smiles,
               "--metadata-json", json.dumps(metadata), "--device", device,
               "--output-dir", str(directory), "--molecule-id", "prediction",
               "--metadata-dataset-dir", config["metadata_dir"],
               "--sg-window", str(config["sg_window"]), "--sg-order", str(config["sg_order"])]
    from .configuration import forward_render_flags
    command.extend(forward_render_flags(config))
    for key, flag in CHECKPOINT_FLAGS.items():
        command.extend([flag, config["checkpoints"][key]])
    state = {"job_id": job_id, "status": "queued", "created_at": time.time(),
             "command": command, "output_dir": str(directory), "deployment": config}
    save_state(directory, state)
    try:
        with (directory / "run.log").open("ab") as log:
            subprocess.Popen([sys.executable, "-m", "harmony_mcp.worker", job_id],
                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, "HARMONY_DEPLOYMENT_CONFIG": config["config_path"]})
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        save_state(directory, state)
        raise
    return {"job_id": job_id, "status": "submitted", "output_dir": str(directory)}
