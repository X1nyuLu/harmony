"""Raman evidence for the paired second-pass Task D experiment."""
import argparse

import numpy as np
from mcp.server.fastmcp import FastMCP

from scripts.peptide.agent_server import inspect_raman
from scripts.peptide.harmony_agent_server import session_spectra

ARM_TOOLS = {"control": ("inspect_raman",),
             "harmony": ("inspect_raman", "compare_predictions", "prediction_cosines")}


def difference_windows(x, first, second):
    """Select up to three disjoint 21-bin windows by predicted RMS difference alone."""
    delta = first - second
    width = 21  # About 70 cm^-1 on the HarmoSpec grid.
    starts = np.arange(len(x) - width + 1)
    if not len(starts):
        return []
    rms = np.sqrt(np.convolve(delta**2, np.ones(width) / width, mode="valid"))
    # Measured grid steps are ~3.52 cm^-1. Exclude windows spanning a mask gap.
    continuous = np.convolve((np.diff(x) > 4).astype(int), np.ones(width - 1), mode="valid") == 0
    available = starts[continuous & (rms > 0)]
    result = []
    for i in available[np.argsort(-rms[available], kind="stable")]:
        if any(abs(i - start) < width for start in result):
            continue
        result.append(int(i))
        if len(result) == 3:
            break
    return [slice(i, i + width) for i in result]


def make_server(arm):
    server = FastMCP("harmony", instructions="Review the preliminary answer using the current sample. "
                     "You decide whether the available evidence distinguishes sequence order.")
    server.tool()(inspect_raman)
    if arm == "control":
        return server
    if arm != "harmony":
        raise ValueError(f"Unknown review arm: {arm}")
    compared = set()

    @server.tool()
    def compare_predictions(first: str, second: str) -> dict:
        """Contrast two proposed orderings. Returns predicted curves in up to three regions with
        the largest differences, without using measured intensities to select regions. Compare
        these with inspect_raman(raw_points=True). Curves are peak-normalized over measured bins.
        A small predicted difference can provide little evidence about order.
        """
        x, _, spectra = session_spectra()
        if first == second or first not in spectra or second not in spectra:
            raise ValueError("Supply two distinct permutations of the given composition")
        a = spectra[first].astype(float)
        b = spectra[second].astype(float)
        a /= a.max()
        b /= b.max()
        windows = []
        for region in difference_windows(x, a, b):
            windows.append({"wavenumber_cm1": x[region].round(3).tolist(),
                            "predicted": {first: a[region].round(6).tolist(), second: b[region].round(6).tolist()}})
        compared.update((first, second))
        return {"sequences": [first, second], "max_abs_predicted_difference": float(np.max(np.abs(a-b))),
                "windows": windows}

    @server.tool()
    def prediction_cosines(sequences: list[str]) -> dict:
        """Optional full-spectrum measured-versus-predicted cosines for hypotheses you have
        already examined with compare_predictions. Returns scores in the requested order.
        """
        if not sequences or len(set(sequences)) != len(sequences) or not set(sequences) <= compared:
            raise ValueError("Compare the proposed sequences first")
        _, observed, spectra = session_spectra()
        observed = observed / np.linalg.norm(observed)
        return {"cosines": {s: float(observed @ (spectra[s] / np.linalg.norm(spectra[s]))) for s in sequences}}

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARM_TOOLS)
    make_server(parser.parse_args().arm).run(transport="stdio")
