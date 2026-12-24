"""Task-D Raman tools. Each session receives only its own fold/condition predictions."""
import hashlib
import os
from functools import lru_cache
from pathlib import Path

from mcp.server.fastmcp import FastMCP
import numpy as np
from scipy.signal import find_peaks

from scripts.peptide.agent_server import inspect_raman

TOOLS = ("inspect_raman", "predict_raman")
mcp = FastMCP("harmony", instructions="Use the observed spectrum, references and optional "
              "HARMONY predictions at your discretion. A cosine similarity measures spectral "
              "agreement. You decide the final sequence ranking.")
mcp.tool()(inspect_raman)


@lru_cache(maxsize=1)
def session_spectra():
    path = Path(os.environ["PEPTIDE_HARMONY_BANK"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != os.environ["PEPTIDE_HARMONY_BANK_SHA256"]:
        raise ValueError("The frozen predictions changed")
    observed = np.loadtxt(Path(os.environ["HARMONY_INPUT_DIR"]) / "raman.csv",
                          delimiter=",", skiprows=1, ndmin=2)
    with np.load(path, allow_pickle=False) as bank:
        x = bank["wavenumber"]
        if not np.allclose(x, observed[:, 0], rtol=0, atol=.00006):
            raise ValueError("Prediction and observation grids differ")
        spectra = dict(zip(bank["sequences"].tolist(), bank["predicted"], strict=True))
    return x, observed[:, 1], spectra


@mcp.tool()
def predict_raman(sequences: list[str], low: float = 400, high: float = 4000,
                  raw_points: bool = False) -> dict:
    """Compare proposed N-to-C sequences with the measured Raman spectrum under its sample conditions.
    Supply distinct permutations of the given composition. Returns full-range and regional masked
    cosines and predicted peaks. Request raw_points for aligned predicted and measured intensities.
    Bounds are Raman shifts in cm^-1. Predictions use SG(14,3).
    """
    x, observed, spectra = session_spectra()
    if not sequences or len(sequences) > 24 or len(set(sequences)) != len(sequences):
        raise ValueError("Supply 1–24 distinct sequences")
    if any(seq not in spectra for seq in sequences):
        raise ValueError("Each sequence must match the residue counts in the question")
    keep = (x >= low) & (x <= high)
    if not 400 <= low < high <= 4000 or keep.sum() < 2:
        raise ValueError("Select an interval containing at least two measured points")
    selected = np.flatnonzero(keep)
    result = {"candidates": []}
    if raw_points:
        result.update(wavenumber_cm1=x[keep].tolist(), observed=observed[keep].tolist())
    for seq in sequences:
        pred = spectra[seq].astype(float)
        norm = np.linalg.norm(pred) * np.linalg.norm(observed)
        regional = np.linalg.norm(pred[keep]) * np.linalg.norm(observed[keep])
        # Search contiguous measured regions separately so a mask gap cannot create a peak.
        segments = np.split(selected, np.where(np.diff(x[selected]) > 4)[0] + 1)
        peaks = [i for seg in segments for i in seg[find_peaks(pred[seg], prominence=.01)[0]]]
        peaks = sorted(peaks, key=lambda i: -pred[i])[:20]
        row = dict(sequence=seq, cosine=float(pred @ observed / norm) if norm else None,
                   regional_cosine=float(pred[keep] @ observed[keep] / regional) if regional else None,
                   peaks_cm1_intensity=[[float(x[i]), float(pred[i])] for i in peaks])
        if raw_points:
            row["predicted"] = pred[keep].tolist()
        result["candidates"].append(row)
    return result


if __name__ == "__main__":
    mcp.run(transport="stdio")
