"""Audit retrospective NIST condition assignments before benchmark use.

These labels used reference identity and spectral similarity during recovery.
They are inferred annotations, not independently verified measurement labels.
Never expose recovery candidates, reference structures or matching scores to an agent.
"""
import hashlib
import json
import math
from pathlib import Path

from rdkit import Chem


FIELDS = ("sample_phase", "preparation", "matrix_high", "matrix_low", "matrix_boundary_cm1")
SELECTED_STATUSES = {"unique_spectrum_supported", "spectrum_inferred", "candidate_metadata_agree"}
UNKNOWN_STATUSES = {"unresolved", "unmatched"}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid NIST identity in metadata audit")
    return Chem.MolToSmiles(Chem.RemoveHs(molecule), isomericSmiles=True)


def load_conditions(sidecar, originals, source):
    """Return values/status by native numeric LMDB index; never by cursor position."""
    sidecar = Path(sidecar)
    summary = json.loads((sidecar.parent / "summary.json").read_text())
    if summary["source_sha256"]["test"] != file_sha256(source):
        raise ValueError("NIST metadata sidecar refers to a different source LMDB")
    rows = [json.loads(line) for line in sidecar.read_text().splitlines() if line.strip()]
    if len(rows) != len(originals):
        raise ValueError("NIST metadata/source record counts differ")
    result = {}
    for row in rows:
        index = row["legacy_index"]
        if (type(index) is not int or not 0 <= index < len(originals)
                or index in result or row["legacy_split"] != "test"):
            raise ValueError("Duplicate, invalid or wrong-split NIST metadata index")
        old = originals[index]
        if canonical(old.get("norm_smiles") or old["smiles"]) != row["canonical_smiles"]:
            raise ValueError(f"NIST metadata identity differs at index {index}")
        selected, status = row["selected_metadata"], row["match_status"]
        if status not in SELECTED_STATUSES | UNKNOWN_STATUSES:
            raise ValueError(f"Unsupported NIST metadata match status: {status}")
        if (selected is not None) != (status in SELECTED_STATUSES):
            raise ValueError(f"Inconsistent NIST metadata selection at index {index}")
        values = dict.fromkeys(FIELDS[:-1], "unknown")
        values["matrix_boundary_cm1"] = None
        if selected is not None:
            if set(selected) != set(FIELDS):
                raise ValueError(f"Unexpected NIST metadata fields at index {index}")
            values.update(selected)
            if any(not isinstance(values[k], str) for k in FIELDS[:-1]):
                raise ValueError("NIST categorical metadata must be strings")
            boundary = values["matrix_boundary_cm1"]
            if boundary is not None and (isinstance(boundary, bool)
                    or not isinstance(boundary, (int, float))
                    or not math.isfinite(boundary) or not 400 <= boundary <= 4000):
                raise ValueError("Invalid NIST matrix boundary")
        result[index] = {"values": values, "match_status": status,
                         "inferred": selected is not None}
    return result


def condition_text(condition):
    """Describe all known semantic values without claiming missing ones are known."""
    v = condition["values"]
    if not condition["inferred"]:
        return "The measurement conditions are not provided."
    parts = []
    phases = {"gas": "gas phase", "liquid": "liquid phase", "solid": "solid phase"}
    preparations = {"gas_cell": "a gas cell", "kbr_disc": "a KBr pellet",
                    "ki_disc": "a KI pellet", "nujol_mull": "a Nujol mull",
                    "split_mull": "a split-mull preparation", "solution_cell": "a solution cell",
                    "neat": "a neat sample", "film": "a film sample", "powder": "a powder sample"}
    media = {"ccl4": "carbon tetrachloride", "cs2": "carbon disulfide", "kbr": "KBr",
             "ki": "KI", "nujol": "Nujol", "fluorolube": "Fluorolube", "water": "water",
             "organic_solvent": "an unspecified organic solvent", "n2": "nitrogen"}
    if v["sample_phase"] != "unknown":
        parts.append(phases.get(v["sample_phase"], v["sample_phase"]))
    if v["preparation"] != "unknown":
        parts.append("measured using " + preparations.get(v["preparation"], v["preparation"]))
    high, low = v["matrix_high"], v["matrix_low"]
    if high == low and high != "unknown":
        parts.append("no matrix medium" if high == "none" else "medium: " + media.get(high, high))
    elif high != low:
        for region, value in (("high-wavenumber", high), ("low-wavenumber", low)):
            if value != "unknown":
                parts.append(f"{region} region: " + (
                    "no matrix medium" if value == "none" else media.get(value, value)))
    if v["matrix_boundary_cm1"] is not None:
        parts.append(f"the two regions are separated at {v['matrix_boundary_cm1']:g} cm⁻¹")
    description = "; ".join(parts) if parts else "measurement details unspecified"
    return (f"The inferred measurement conditions are: {description}. "
            "These conditions were recovered by retrospective record matching, not verified original "
            "measurement labels. Unspecified conditions remain unknown.")
