"""Submit target-independent legacy mask-model proposals for user-supplied spectra."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from typing import Literal

import numpy as np

from . import backend
from .analysis import load_channels
from .configuration import load_config, load_vib2mol_config, resolve_device


def propose_structures(observed: dict, formula: str | None = None, beam_size: int = 10,
                       temperature: float = 3.5, max_length: int = 128,
                       device: str = "cuda:0",
                       generator: Literal["best", "final"] = "best") -> dict:
    """Submit deployment-configured Vib2Mol proposals; no target structure required.

    observed: {ir: {path, column}, raman: {path, column}}, omit missing modalities.
    Requires nonnegative absorbance/Raman intensity covering 400–4000 cm^-1.
    Each channel is interpolated to 1024 points and peak normalized. No SG is applied.
    Optional formula must use RDKit/Hill order (e.g. C2H6O or C7H6NO4+);
    exact formula filtering follows generation. Charged formulas may be outside
    the legacy generator's training distribution; empty output remains possible.
    generator="best" (default): pseudo-pretrained mask epoch590, selected on validation.
    generator="final": epoch999 from the same training run, for complementary pool expansion.
    No metadata conditioning, no validated peptide generation. Checkpoint paths are host-configured.
    Returns job ID; poll get_job_status. Empty candidates is possible and must not be hidden.
    Search controls: beam_size 1–40 (default 10), temperature (0,10] (default 3.5),
    max_length 8–256 (default 128). Fixed seed 624: repeating identical successful
    requests generally repeats the same pool. Changing temperature is not random sampling.
    When the valid pool is small or verification is inconclusive, first consider
    generator="final" with the same spectra, formula and decoding settings;
    then a larger beam or changed temperature within the search budget. Merge returned full
    InChIKeys, preserve job/beam provenance, and reuse already scored candidates.
    """
    if generator not in {"best", "final"}:
        raise ValueError("generator must be best or final; checkpoint paths are not accepted")
    if not 1 <= beam_size <= 40 or not 8 <= max_length <= 256 or not 0 < temperature <= 10:
        raise ValueError("Require beam 1–40, max_length 8–256, temperature (0,10].")
    if not re.fullmatch(r"cpu|cuda(?::\d+)?", device):
        raise ValueError("Invalid device")
    config = load_config()
    device = resolve_device(device, config["device"])
    if formula is not None and not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+(?:[+-](?:[2-9]\d*)?)?", formula):
        raise ValueError("Provide an RDKit Hill molecular formula, e.g. C2H6O or C7H6NO4+, or omit it.")
    arrays, provenance = load_channels(observed)
    if config.get('profile') == 'peptide':
        if set(arrays) != {'raman'}:
            raise ValueError('This peptide profile accepts Raman only')
        if config.get('peptide_formula', False) != bool(formula):
            raise ValueError('This peptide profile requires formula' if config.get('peptide_formula')
                             else 'This peptide profile accepts Raman only, without formula')
    for modality, values in arrays.items():
        if config.get('profile') != 'peptide' and (values[0, 0] > 400 or values[-1, 0] < 4000):
            raise ValueError(f"{modality}: generation requires full 400–4000 cm^-1 coverage; no silent extrapolation")
    inverse = load_vib2mol_config(config)
    legacy = Path(inverse["repo"])
    python = Path(inverse["python"])
    checkpoint = Path(inverse["checkpoints"][generator])
    for path in (python, checkpoint, legacy / "scripts/infer_lm.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    job_id = uuid.uuid4().hex
    directory = backend.job_directory(job_id)
    directory.mkdir(parents=True)
    frozen = {}
    for modality, values in arrays.items():
        path = directory / f"observed_{modality}.txt"
        np.savetxt(path, values)
        frozen[modality] = {"path": str(path), "column": 1}
    request = {"observed": frozen, "input_provenance": provenance, "formula": formula,
               "beam_size": beam_size, "temperature": temperature, "max_length": max_length,
               "device": device, "seed": 624, "legacy_repo": str(legacy),
               "generator": generator, "checkpoint": str(checkpoint)}
    if config.get('profile') == 'peptide':
        request['peptide_profile'] = {'library': config['peptide_library'],
                                      'policy': 'standard-linear-BLEU4-v1'}
    (directory / "request.json").write_text(json.dumps(request, indent=2))
    state = {"job_id": job_id, "status": "queued", "created_at": time.time(), "output_dir": str(directory),
             "report_path": "proposal/report.json", "command": [str(python), "-u",
                 str(backend.ROOT / "harmony_mcp/inverse_worker.py"), str(directory)]}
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
    return {"job_id": job_id, "status": "submitted", "device": device, "generator": generator,
            "output_dir": str(directory)}
