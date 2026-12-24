"""Candidate verification worker using the configured seam+SG forward route."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from . import backend
from .analysis import load_channels, rank_candidate_spectra
from .configuration import CHECKPOINT_FLAGS, load_config, resolve_device, validate_assets, validate_metadata, forward_render_flags


def submit_candidate_verification(observed: dict, candidates: list[str],
                                  metadata: dict | None = None, device: str | None = None) -> dict:
    """Predict and rank 1–20 supplied SMILES against observed IR and/or Raman.

    observed: {ir: {path, column}, raman: {path, column}}; omit absent modalities.
    Input must be nonnegative absorbance/Raman intensity. Only supplied modalities score.
    metadata: common scientific fields, or one condition per ir/raman; missing means unknown.
    unknown is unspecified; none is explicitly no medium, for matrix fields only.
    'Solid powder' alone does not imply matrix=none. Keep each modality's conditions separate.
    Does NOT generate structures, filter by formula or validate peptide sequence inference.
    Returns a job ID; predictions run serially. Poll get_job_status for report and failures.
    Agent-proposed structures are allowed, but this tool does NOT validate their formula.
    Do not describe those candidates as formula-confirmed without an independent check.
    Across search rounds keep observed spectra, modalities and metadata unchanged.
    Reuse prior predictions; 20 candidates is a per-call cap, not a total-search budget.
    """
    config = load_config()
    validate_assets(config)
    device = resolve_device(device, config["device"])
    if not re.fullmatch(r"cpu|cuda(?::\d+)?", device):
        raise ValueError("Invalid device")
    if not candidates or len(candidates) > 20 or any(not isinstance(s, str) or not s.strip() or len(s) > 10000 for s in candidates):
        raise ValueError("Supply 1–20 nonempty candidate SMILES.")
    metadata = {} if metadata is None else metadata
    metadata = validate_metadata(metadata, config, allow_lists=False)
    if not isinstance(metadata, dict) or any(isinstance(v, list) for v in metadata.values()):
        raise ValueError("Specify one metadata condition per modality, not a list.")
    arrays, input_provenance = load_channels(observed)
    job_id = uuid.uuid4().hex
    directory = backend.job_directory(job_id)
    directory.mkdir(parents=True)
    # Freeze observed inputs; changes to source files cannot change a running job.
    import numpy as np
    frozen = {}
    for modality, values in arrays.items():
        path = directory / f"observed_{modality}.txt"
        np.savetxt(path, values)
        frozen[modality] = {"path": str(path), "column": 1}
    request = {"observed": frozen, "candidates": list(dict.fromkeys(candidates)),
               "metadata": metadata, "device": device, "config": config,
               "input_provenance": input_provenance}
    (directory / "request.json").write_text(json.dumps(request, indent=2))
    state = {"job_id": job_id, "status": "queued", "created_at": time.time(),
             "output_dir": str(directory), "report_path": "verification/report.json",
             "command": [sys.executable, "-m", "harmony_mcp.verification", str(directory)]}
    backend.save_state(directory, state)
    try:
        with (directory / "run.log").open("ab") as log:
            subprocess.Popen([sys.executable, "-m", "harmony_mcp.worker", job_id], cwd=backend.ROOT,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, "HARMONY_DEPLOYMENT_CONFIG": config["config_path"]})
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        backend.save_state(directory, state)
        raise
    return {"job_id": job_id, "status": "submitted", "device": device, "modalities": list(arrays),
            "unique_smiles": len(request["candidates"]), "output_dir": str(directory)}


def run(directory, runtime=None):
    request = json.loads((directory / "request.json").read_text())
    config = request["config"]
    rows, failures = [], []
    for index, smiles in enumerate(request["candidates"]):
        identifier = f"candidate_{index:03d}"
        cached = None
        if config.get('profile') == 'peptide' and config.get('fixed_cache_dir'):
            import hashlib
            from rdkit import Chem
            from .provenance import fingerprint
            pool = Path(config['fixed_cache_dir'])
            protocol = json.loads((pool/'forward_protocol.json').read_text())
            if any(protocol['checkpoints'][k] != fingerprint(v) for k,v in config['checkpoints'].items()):
                raise ValueError('Fixed forward cache checkpoint mismatch')
            if (protocol['wavelength'], protocol['sg'], protocol['fwhm'], protocol['scale']) != (
                    config['render']['raman_wavelength_nm'], [config['sg_window'],config['sg_order']],
                    [config['render']['ir_fwhm_cm1'],config['render']['raman_fwhm_cm1']],
                    config['render']['frequency_scale']):
                raise ValueError('Fixed forward cache rendering mismatch')
            from .configuration import METADATA_FILES
            if protocol['metadata'] != [fingerprint(Path(config['metadata_dir'])/f) for f in METADATA_FILES]:
                raise ValueError('Fixed forward cache metadata mismatch')
            if protocol['predictor'] != fingerprint(backend.ROOT/'scripts/harmospec/predict_smiles.py'):
                raise ValueError('Fixed forward cache predictor code mismatch')
            mol = Chem.MolFromSmiles(smiles)
            condition = request['metadata'].get('raman', request['metadata'])
            simple = {k: condition.get(k, 'unknown') for k in
                      ('sample_phase','preparation','matrix_high','matrix_low')}
            # A non-null split boundary is outside this fixed-cache contract.
            if mol is not None and condition.get('matrix_boundary_cm1') is None:
                normalized = Chem.MolToSmiles(mol,isomericSmiles=False,kekuleSmiles=True)
                digest = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
                key = hashlib.sha256(json.dumps([normalized,simple],sort_keys=True).encode()).hexdigest()[:24]
                entry = pool/'forward_cache'/digest/key
                if (entry/'complete.json').is_file() and (entry/'spectra.csv').is_file():
                    cached = entry/'spectra.csv'
        command = [os.environ.get("HARMONY_PYTHON", sys.executable), "-u",
                   str(backend.ROOT / "scripts/harmospec/predict_smiles.py"), "--smiles", smiles,
                   "--metadata-json", json.dumps(request["metadata"]), "--device", request["device"],
                   "--output-dir", str(directory), "--molecule-id", identifier,
                   "--metadata-dataset-dir", config["metadata_dir"],
                   "--sg-window", str(config["sg_window"]), "--sg-order", str(config["sg_order"]), "--no-plot"]
        command.extend(forward_render_flags(config))
        for key, flag in CHECKPOINT_FLAGS.items():
            command.extend([flag, config["checkpoints"][key]])
        print(json.dumps({"candidate": identifier, "smiles": smiles}), flush=True)
        if cached is not None:
            print(f'Reuse fixed peptide prediction: {cached}', flush=True)
            result = subprocess.CompletedProcess(command, 0)
        elif runtime is None:
            result = subprocess.run(command, cwd=backend.ROOT, check=False)
        else:
            from scripts.harmospec.predict_smiles import main as predict
            try:
                predict(command[3:], runtime=runtime)
                result = subprocess.CompletedProcess(command, 0)
            except Exception as exc:
                print(f"Candidate failed: {exc}", flush=True)
                result = subprocess.CompletedProcess(command, 1)
        path = cached or directory / identifier / "spectra.csv"
        if result.returncode or not path.is_file():
            failures.append({"id": identifier, "smiles": smiles, "returncode": result.returncode})
        rows.append({"id": identifier, "smiles": smiles,
                     "spectra": {m: {"path": str(path), "column": 3 if m == "ir" else 4}
                                 for m in request["observed"]}})
    report = rank_candidate_spectra(request["observed"], rows)
    report["prediction_failures"] = failures
    report["deployment"] = config
    report["metadata"] = request["metadata"]
    output = directory / "verification"
    output.mkdir()
    (output / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
