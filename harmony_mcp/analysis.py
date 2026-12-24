"""Target-free spectral evidence: explicit modalities, shared grids, no hidden shifts."""
import hashlib
from pathlib import Path

import numpy as np

from .backend import ROOT, spectrum, resolve_spectrum_path


def file_evidence(path):
    path = resolve_spectrum_path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "sha256": digest}


def load_channels(channels):
    if not isinstance(channels, dict) or not channels or set(channels) - {"ir", "raman"}:
        raise ValueError("Provide ir and/or raman, each as {path, column}; no inferred modality.")
    arrays, provenance = {}, {}
    for modality, spec in channels.items():
        arrays[modality] = spectrum(spec["path"], spec.get("column", 1))
        if np.any(arrays[modality][:, 1] < 0):
            raise ValueError("Provide nonnegative absorbance/Raman intensity, not transmittance or raw baseline.")
        arrays[modality] = arrays[modality][(arrays[modality][:, 0] >= 400) & (arrays[modality][:, 0] <= 4000)]
        if len(arrays[modality]) < 3 or np.linalg.norm(arrays[modality][:, 1]) == 0:
            raise ValueError("Need a nonzero spectrum with >=3 points in 400–4000 cm^-1.")
        provenance[modality] = {**file_evidence(spec["path"]), "column": spec.get("column", 1)}
    return arrays, provenance


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 0 else None


def rank_candidate_spectra(observed: dict, candidates: list[dict]) -> dict:
    """Rank supplied candidate spectra, using ONLY observed IR/Raman modalities.

    observed: {ir: {path, column}, raman: {path, column}}; omit unavailable channels.
    candidates: [{id, smiles (optional), spectra: {ir: {path, column}, ...}}].
    Files must contain cm^-1 and nonnegative absorbance/Raman intensity, NOT transmittance.
    Uses equal-weight cosine over supplied modalities, no additional SG or peak shifts.
    Does not generate candidates, infer metadata, establish identity or calibrated confidence.
    """
    arrays, provenance = load_channels(observed)
    if not candidates or len(candidates) > 100:
        raise ValueError("Supply 1–100 candidates.")
    ids = [row["id"] for row in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be unique.")
    ranked, failures = [], []
    for candidate in candidates:
        try:
            channels, evidence = {}, {}
            for modality, reference in arrays.items():
                spec = candidate["spectra"][modality]
                predicted = spectrum(spec["path"], spec.get("column", 1))
                # Never reward incomplete predictions by scoring a smaller range.
                if predicted[0, 0] > reference[0, 0] or predicted[-1, 0] < reference[-1, 0]:
                    raise ValueError(f"{modality}: prediction does not cover the observed analysis range")
                values = np.interp(reference[:, 0], predicted[:, 0], predicted[:, 1])
                if np.any(values < 0):
                    raise ValueError("Prediction contains negative intensities")
                score = cosine(reference[:, 1], values)
                if score is None:
                    raise ValueError(f"{modality}: zero predicted spectrum")
                regions = []
                for low, high in ((400, 800), (800, 1800), (1800, 2800), (2800, 4000)):
                    mask = (reference[:, 0] >= low) & (reference[:, 0] < high if high < 4000 else reference[:, 0] <= high)
                    regions.append({"range_cm1": [low, high], "points": int(mask.sum()),
                                    "cosine": cosine(reference[mask, 1], values[mask]) if mask.sum() >= 3 else None})
                channels[modality] = {"cosine": score, "regions": regions,
                                      "points": len(reference), "range_cm1": reference[[0, -1], 0].tolist()}
                evidence[modality] = {**file_evidence(spec["path"]), "column": spec.get("column", 1)}
            ranked.append({"id": candidate["id"], "smiles": candidate.get("smiles"),
                           "score": float(np.mean([v["cosine"] for v in channels.values()])),
                           "channels": channels, "provenance": evidence})
        except (ValueError, KeyError, OSError) as exc:
            failures.append({"id": candidate["id"], "error": str(exc)})
    ranked.sort(key=lambda row: -row["score"])
    for position, row in enumerate(ranked, 1):
        row["rank"] = position
    return {"ranking": ranked, "failures": failures, "candidate_coverage": len(ranked) / len(candidates),
            "complete": not failures, "modalities": list(arrays), "observed_provenance": provenance,
            "top_two_score_gap": ranked[0]["score"] - ranked[1]["score"] if len(ranked) > 1 else None,
            "protocol": "Equal modality weights; cosine on the same observed grid per modality within 400–4000 cm^-1; no smoothing/shifts",
            "limitations": ["Ranking is conditional on the supplied candidate pool, not proof of molecular identity.",
                            "Score gaps are not calibrated probabilities; no confidence threshold is assumed.",
                            "Failed candidates are unranked, not assigned a low scientific score.",
                            "Regional cosine is descriptive evidence, not a vibrational-mode assignment."]}
