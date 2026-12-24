"""Session-scoped MCP tools for autonomous Raman peptide sequencing with Vib2Mol."""
import json
import os
from pathlib import Path
import subprocess

from mcp.server.fastmcp import FastMCP
import numpy as np
from scipy.signal import find_peaks

from scripts.peptide import vib2mol_python
from scripts.peptide.agent_models import ROOT

mcp = FastMCP("vib2mol", instructions=(
    "Use the current sample and available tools at your discretion. You can form your own hypotheses, "
    "revise or expand searches, or return sequences you proposed yourself. Only conditions in the "
    "question are observations. Embedding cosine is a retrieval score, not an identity probability."
))


@mcp.tool()
def inspect_raman(residue: str | None = None, low: float = 400, high: float = 4000,
                  raw_points: bool = False) -> dict:
    """Inspect measured Raman points or peaks in a region. Omit residue for the sample; supply a one-letter code for a free amino-acid reference."""
    folder = Path(os.environ["HARMONY_INPUT_DIR"])
    if residue is None:
        path, col = folder / "raman.csv", 1
    else:
        path = folder / "amino_acid_references.csv"
        with path.open() as f:
            columns = f.readline().strip().split(",")[1:]
        col = columns.index(residue.upper()) + 1
    values = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(0, col))
    x, y = values.T
    valid = np.isfinite(y) & (x >= low) & (x <= high)
    x, y = x[valid], y[valid]
    if raw_points:
        return {"points": list(map(list, zip(x.tolist(), y.tolist())))}
    peaks, _ = find_peaks(y, prominence=.01)
    peaks = sorted(peaks, key=lambda i: -y[i])[:50]
    return {"measured_points": len(x), "peaks_cm1_intensity": [[float(x[i]), float(y[i])] for i in peaks]}


def inference(**arguments):
    cmd = [str(vib2mol_python()), "-m", "scripts.peptide.agent_inference",
           os.environ["PEPTIDE_AGENT_FOLD"], os.environ["PEPTIDE_AGENT_DEVICE"],
           str(Path(os.environ["HARMONY_INPUT_DIR"]) / "raman.csv")]
    result = subprocess.run(cmd, cwd=ROOT, input=json.dumps(arguments), capture_output=True, text=True,
                            timeout=500, env={**os.environ, "OMP_NUM_THREADS":"2", "OPENBLAS_NUM_THREADS":"1"})
    if result.returncode:
        raise ValueError("Vib2Mol failed: " + result.stderr[-1200:])
    return json.loads(result.stdout)


@mcp.tool()
def generate_peptides(beam_size: int = 10, temperature: float = 3.5) -> dict:
    """Generate structures from this sample's Raman spectrum. Adjust beam (1–40) or temperature. Exact sequence annotations are supplied when available."""
    return inference(action="generate", beam_size=beam_size, temperature=temperature)


@mcp.tool()
def retrieve_peptides(length: int, formula: str | None = None, composition: str | None = None,
                      top_k: int = 10, offset: int = 0) -> dict:
    """Rank an exhaustive index at a supplied or hypothesized length (2, 3 or 4) by Raman embedding cosine. Optional neutral formula or residue multiset (e.g. AAG). Request additional ranks using offset."""
    return inference(action="retrieve", length=length, formula=formula, composition=composition,
                     top_k=top_k, offset=offset)


@mcp.tool()
def score_sequences(sequences: list[str]) -> dict:
    """Score your own proposed N-to-C sequences against the sample using Vib2Mol retrieval. Mixed lengths allowed."""
    return inference(action="score", sequences=sequences)


if __name__ == "__main__":
    mcp.run(transport="stdio")
