"""Offline, target-free evidence for independent candidate proposal."""
import re

import numpy as np

from .analysis import file_evidence
from .backend import spectrum


def extract_spectral_peaks(path: str, column: int = 1, max_peaks: int = 30,
                           min_prominence: float = 0.03) -> dict:
    """Extract measured local maxima from nonnegative absorbance/Raman data.

    No smoothing, shifts, baseline correction or functional-group assignment.
    min_prominence is relative to the maximum intensity (0–1); max_peaks 1–100.
    Peaks are ranked by prominence. Broad bands, weak peaks and boundary maxima
    may be missed; an absent returned peak is not evidence of an absent group.
    """
    from scipy.signal import find_peaks

    if not 1 <= max_peaks <= 100 or not 0 <= min_prominence <= 1:
        raise ValueError("Use max_peaks 1–100 and min_prominence 0–1.")
    values = spectrum(path, column)
    if np.any(values[:, 1] < 0) or values[:, 1].max() <= 0:
        raise ValueError("Need nonnegative, nonzero absorbance/Raman intensities.")
    y = values[:, 1] / values[:, 1].max()
    indices, properties = find_peaks(y, prominence=min_prominence)
    order = np.argsort(-properties['prominences'], kind='stable')[:max_peaks]
    return {"peaks": [{"wavenumber_cm1": float(values[indices[j], 0]),
                       "relative_intensity": float(y[indices[j]]),
                       "relative_prominence": float(properties['prominences'][j])}
                      for j in order],
            "detected_peaks": len(indices), "truncated": len(indices) > max_peaks,
            "range_cm1": values[[0, -1], 0].tolist(),
            "provenance": {**file_evidence(path), "column": column},
            "protocol": "Raw-grid local maxima, peak normalization only; no smoothing or assignments.",
            "caveat": "Grid-limited peak positions; boundary maxima excluded. Absence is not diagnostic."}


def validate_structures(candidates: list[str], formula: str | None = None) -> dict:
    """Validate 1–20 SMILES offline, report formula/charge/fragments and InChIKey.

    Optional formula uses RDKit Hill notation, e.g. C14H18O4 or C7H6NO4+;
    comparison is exact to RDKit CalcMolFormula. No target
    lookup. Deduplication uses full standard InChIKey (may merge tautomers).
    Eligibility requires one component and an exact formula match when supplied;
    without a formula it requires a neutral molecule. Valid chemistry/formula
    does NOT establish observed identity.
    """
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors

    if not 1 <= len(candidates) <= 20:
        raise ValueError("Supply 1–20 candidate SMILES.")
    if formula is not None and not re.fullmatch(r'(?:[A-Z][a-z]?\d*)+(?:[+-](?:[2-9]\d*)?)?', formula):
        raise ValueError("Use an RDKit Hill formula, e.g. C14H18O4 or C7H6NO4+.")
    rows, seen = [], {}
    for index, smiles in enumerate(candidates):
        row = {"index": index, "smiles": smiles, "valid": False, "eligible": False}
        try:
            if not isinstance(smiles, str) or not smiles.strip() or len(smiles) > 10000:
                raise ValueError("Provide a nonempty SMILES of at most 10000 characters.")
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError("Invalid SMILES.")
            key = Chem.MolToInchiKey(molecule)
            if not key:
                raise ValueError("Unable to compute standard InChIKey.")
            actual = rdMolDescriptors.CalcMolFormula(molecule)
            charge = Chem.GetFormalCharge(molecule)
            fragments = len(Chem.GetMolFrags(molecule))
            matches = actual == formula if formula is not None else None
            row.update(valid=True, canonical_smiles=Chem.MolToSmiles(molecule),
                       formula=actual, formula_matches=matches, formal_charge=charge,
                       fragments=fragments, inchikey=key, duplicate_of=seen.get(key),
                       eligible=fragments == 1 and matches is not False
                       and (formula is not None or charge == 0))
            seen.setdefault(key, index)
        except Exception as exc:
            row['error'] = str(exc)
        rows.append(row)
    return {"candidates": rows, "requested_formula": formula,
            "eligible_unique_smiles": [r['canonical_smiles'] for r in rows
                                       if r['eligible'] and r['duplicate_of'] is None],
            "scope": "Chemical validity and formula only, not experimental identification."}
