"""Compare an ethanol quick-start prediction to the supplied CPU example."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path,
                        default=Path("results/smiles_predictions/ethanol"))
    args = parser.parse_args()
    report = json.loads((args.folder / "report.json").read_text())
    config = report["configuration"]
    if report["canonical_smiles"] != "CCO" or not report["optimization"]["converged"]:
        raise SystemExit("Expected a converged ethanol geometry")
    if (config["output_savgol_window"], config["output_savgol_order"]) != (14, 3):
        raise SystemExit("Expected SG(14,3)")
    expected = json.loads(Path(__file__).with_name("ethanol.json").read_text())
    for modality in ("ir", "raman"):
        values = report["metadata_conditions"][modality][0]["values"]
        if not expected.items() <= values.items():
            raise SystemExit("Use the conditions in examples/ethanol.json")
    reference = np.loadtxt(Path(__file__).with_name("ethanol.csv"), delimiter=",", skiprows=1)
    actual = np.loadtxt(args.folder / "spectra.csv", delimiter=",", skiprows=1)
    if actual.shape != (1024, 5) or not np.isfinite(actual).all():
        raise SystemExit("Expected a finite 1024 × 5 spectrum table")
    np.testing.assert_allclose(actual[:, 0], reference[:, 0], rtol=0, atol=1e-3)
    for column, name in ((3, "IR"), (4, "Raman")):
        a, b = actual[:, column], reference[:, column]
        if a.min() < 0 or a.max() > 1.0001 or a.max() <= 0:
            raise SystemExit(f"Invalid normalized {name} intensities")
        similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        print(f"{name} cosine against the bundled prediction = {similarity:.8f}")
        if similarity < 0.99:
            raise SystemExit("Check the model files, environment and conformer diagnostics.")


if __name__ == "__main__":
    main()
