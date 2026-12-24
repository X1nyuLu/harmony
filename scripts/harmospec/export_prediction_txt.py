"""Export the exact normalized curves plotted by predict_smiles.py to two-column TXT."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


def token(value):
    return re.sub(r"[^a-z0-9_-]+", "_", str(value).lower()).strip("_")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--name", required=True, help="Molecule name for filenames")
    args = parser.parse_args()
    report = json.loads((args.prediction_dir / "report.json").read_text())
    output = args.prediction_dir / "txt"
    output.mkdir(exist_ok=True)
    entries = []
    with np.load(args.prediction_dir / "spectra.npz") as data:
        x = data["wavenumber_cm1"]
        curves = {}
        for modality in ("ir", "raman"):
            name = f"{token(args.name)}_eqv3_harmonic_{modality}_shared.txt"
            curves[name] = data[f"theory_{modality}"]
            entries.append({"file": name, "kind": "shared harmonic input", "modality": modality})
            for i, condition in enumerate(report["metadata_conditions"][modality]):
                values = condition["values"]
                high, low = values["matrix_high"], values["matrix_low"]
                matrix = high if high == low else f"{high}_{low}_split"
                name = (f"{token(args.name)}_harmonet_predicted_{modality}_"
                        f"{token(values['sample_phase'])}_{token(values['preparation'])}_"
                        f"{token(matrix)}.txt")
                if name in curves:
                    raise ValueError(f"Ambiguous filename: {name}")
                curves[name] = data[f"predicted_{modality}"][i]
                entries.append({"file": name, "kind": "normalized plotted prediction",
                                "modality": modality, "metadata": values})
        for name, y in curves.items():
            array = np.column_stack((x, y))
            if array.shape != (len(x), 2) or not np.isfinite(array).all():
                raise ValueError(f"Invalid spectrum: {name}")
            np.savetxt(output / name, array, delimiter="\t", fmt="%.17g")
            assert np.array_equal(np.loadtxt(output / name), array)
            print(output / name)
    (output / "manifest.json").write_text(json.dumps({
        "source": "../spectra.npz", "rows_per_file": len(x),
        "columns": ["wavenumber_cm-1", "normalized_intensity"],
        "format": "Tab-separated, two numeric columns, no header",
        "note": "Exact plotted curves; no additional smoothing or normalization. Harmonic inputs are shared between solvents, not solvent-specific calculations.",
        "files": entries,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
