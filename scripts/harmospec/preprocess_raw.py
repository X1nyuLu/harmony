#!/usr/bin/env python3
"""Rebuild and quality-audit NIST/SDBS spectra from archived raw data.

NIST JCAMP files are parsed from the ZIP without extraction. SDBS curves are
digitized from the archived plot images. Both outputs use the common
400--4000 cm^-1, 1024-point grid and carry an explicit validity mask and QC
provenance. Quality control is deliberately experimental-only: agreement with
the matched DFT spectrum is not used to accept or reject a record. Existing
outputs are never overwritten.
"""

import argparse
import concurrent.futures as futures
import io
import json
import os
import pickle
import re
import tarfile
import zipfile
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, RDLogger
from scipy.signal import find_peaks, savgol_filter
from scipy.sparse import csc_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from tqdm import tqdm


GRID = np.linspace(400.0, 4000.0, 1024)
VERSION = "harmospec-v3-sg9p2-adaptive-zhang-edge-qc"
METADATA_VERSION = "harmospec-metadata-v3"
SG_WINDOW = 9
SG_ORDER = 2
TRACE_THRESHOLD = 96
DEFAULT_WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))
RDLogger.DisableLog("rdApp.*")


def _metadata_text(*values):
    return " ".join(str(value).strip() for value in values
                    if value is not None and str(value).strip()).upper()


def _legacy_physical_context(text):
    """Retain v1 aliases while v2 models migrate to the factorized schema."""
    if "NUJOL" in text or "MINERAL OIL" in text or " MULL" in text:
        return "mull", "nujol_mull", "mineral_oil"
    if "KBR" in text and any(token in text for token in
                             ("DISC", "DISK", "PELLET", "PLATE")):
        return "solid", "kbr_disc", "kbr"
    if "POWDER" in text:
        return "solid", "powder", "none"
    if "FILM" in text:
        return "film", "liquid_film", "none"
    if "CCl4".upper() in text or "CARBON TETRACHLORIDE" in text:
        return "solution", "solution_cell", "ccl4"
    if "H2O" in text or "WATER" in text or "AQUEOUS" in text:
        return "solution", "solution_cell", "water"
    organic = ("CHCL3", "CH2CL2", "METHANOL", "ETHANOL", "HEXANE",
               "BENZENE", "TOLUENE", "ACETONITRILE", "SOLUTION")
    if any(token in text for token in organic):
        return "solution", "solution_cell", "organic_solvent"
    if "GAS" in text or "VAPOR" in text or "VAPOUR" in text:
        return "gas", "gas_cell", "none"
    if "LIQUID" in text or "NEAT" in text:
        return "liquid", "neat", "none"
    if "SOLID" in text or "SOLIDIFIED" in text:
        return "solid", "unknown", "unknown"
    return "unknown", "unknown", "unknown"


def _explicit_phase(phase):
    """Return only a phase explicitly stated by the source record."""
    text = _metadata_text(phase)
    if re.search(r"\b(?:GAS|VAPOU?R)\b", text):
        return "gas"
    if re.search(r"\b(?:LIQUID|NEAT|MELT)\b", text):
        return "liquid"
    if re.search(r"\b(?:SOLID|SOLIDIFIED|SEMI-SOLID)\b", text):
        return "solid"
    return "unknown"


def _split_boundary(text, default=np.nan):
    """Find the repeated boundary in descriptions of two spectral regions."""
    numbers = [float(value) for value in re.findall(r"(?<![.\d])(\d{3,4})(?![.\d])", text)]
    candidates = [value for value in numbers if 600 <= value <= 2000]
    for value in candidates:
        if sum(abs(other - value) <= 5 for other in candidates) >= 2:
            return value
    return default


def _sample_context(phase, condition):
    """Factor preparation and frequency-dependent matrix from source text."""
    text = _metadata_text(phase, condition)
    boundary = np.nan
    if (("FLUOROLUBE" in text and ("NUJOL" in text or "MINERAL OIL" in text))
            or "SPLIT MULL" in text):
        preparation = "split_mull"
        matrix_high, matrix_low = "fluorolube", "nujol"
        boundary = _split_boundary(text)
    elif "NUJOL" in text or "MINERAL OIL" in text or re.search(r"\bMULL\b", text):
        preparation = "nujol_mull"
        matrix_high = matrix_low = "nujol"
    elif "KI" in text and any(token in text for token in
                               ("DISC", "DISK", "PELLET", "PLATE")):
        preparation = "ki_disc"
        matrix_high = matrix_low = "ki"
    elif "KBR" in text and any(token in text for token in
                                ("DISC", "DISK", "PELLET", "PLATE", "PRESSING")):
        preparation = "kbr_disc"
        matrix_high = matrix_low = "kbr"
    elif "POWDER" in text or "GRAIN" in text:
        preparation = "powder"
        matrix_high = matrix_low = "none"
    elif "FILM" in text:
        preparation = "film"
        matrix_high = matrix_low = "none"
    elif "CCL4" in text and "CS2" in text:
        preparation = "solution_cell"
        matrix_high, matrix_low = "ccl4", "cs2"
        boundary = _split_boundary(text)
    elif "CCL4" in text or "CARBON TETRACHLORIDE" in text:
        preparation = "solution_cell"
        matrix_high = matrix_low = "ccl4"
    elif "CS2" in text or "CARBON DISULFIDE" in text:
        preparation = "solution_cell"
        matrix_high = matrix_low = "cs2"
    elif any(token in text for token in ("H2O", "WATER", "AQUEOUS")):
        preparation = "solution_cell"
        matrix_high = matrix_low = "water"
    elif any(token in text for token in (
            "CHCL3", "CH2CL2", "METHANOL", "ETHANOL", "HEXANE",
            "HEPTANE", "BENZENE", "TOLUENE", "ACETONITRILE", "SOLUTION")):
        preparation = "solution_cell"
        matrix_high = matrix_low = "organic_solvent"
    elif re.search(r"\b(?:GAS|VAPOU?R)\b", text):
        preparation = "gas_cell"
        matrix_high = matrix_low = "n2" if "N2" in text else "none"
    elif re.search(r"\b(?:LIQUID|NEAT|MELT)\b", text):
        preparation = "neat"
        matrix_high = matrix_low = "none"
    else:
        preparation = "unknown"
        matrix_high = matrix_low = "unknown"
    return preparation, matrix_high, matrix_low, boundary


def _measurement_mode(text):
    if "TRANSMISSION" in text:
        return "transmission"
    if re.search(r"\bATR\b", text):
        return "atr"
    if "DRIFTS" in text or "DIFFUSE REFLECT" in text:
        return "drifts"
    if "REFLECT" in text:
        return "reflectance"
    return "unknown"


def _instrument_metadata(text):
    coupled = ("gc_ir" if any(token in text for token in (
        "GC/MS/IRD", "GC-IR", "GC IR", "GC/FTIR", "GC-FTIR"))
        else "none" if text else "unknown")
    if "HYBRID" in text or ("PRISM" in text and "GRATING" in text):
        architecture = "prism_grating"
    elif any(token in text for token in ("FTIR", "FT-IR", "BRUKER", "IFS")):
        architecture = "ftir"
    elif "GRATING" in text:
        architecture = "grating"
    elif "PRISM" in text:
        architecture = "prism"
    else:
        architecture = "unknown"
    return architecture, coupled


def _resolution_metadata(value):
    match = re.search(r"(?:^|\s)(\d+(?:\.\d+)?)", str(value or ""))
    if not match:
        return np.nan, "unknown"
    resolution = float(match.group(1))
    if resolution <= 0.5:
        category = "le_0p5"
    elif resolution <= 1:
        category = "0p5_1"
    elif resolution <= 2:
        category = "1_2"
    elif resolution <= 4:
        category = "2_4"
    else:
        category = "gt_4"
    return resolution, category


def _native_sampling_metadata(wavenumbers):
    """Estimate native digital spacing without using the 1024-point grid."""
    values = np.unique(np.asarray(wavenumbers, dtype=np.float64))
    values = values[np.isfinite(values)]

    def interval(subset):
        differences = np.diff(subset)
        differences = differences[differences > 1e-8]
        return float(np.median(differences)) if len(differences) else np.nan

    low = interval(values[values <= 2000.0])
    high = interval(values[values >= 2000.0])
    boundary = (2000.0 if np.isfinite(low) and np.isfinite(high)
                and not np.isclose(low, high, rtol=0.05, atol=1e-4)
                else np.nan)
    return {
        "sampling_interval_high_cm1": high,
        "sampling_interval_low_cm1": low,
        "sampling_boundary_cm1": boundary,
        "sampling_interval_raw": "estimated_from_native_x",
    }


def _processing_metadata(text, *, image_extracted=False):
    flags = {
        "digitized_hardcopy": "DIGITIZED" in text or "HARD COPY" in text,
        "two_segment_digitization": "TWO SEGMENT" in text,
        "image_extracted": bool(image_extracted),
    }
    if "TRIANGULAR" in text:
        apodization = "triangular"
    elif "BOXCAR" in text:
        apodization = "boxcar"
    elif "STRONG APODIZATION" in text:
        apodization = "strong"
    elif "APODIZATION" in text or "APODIZED" in text:
        apodization = "other"
    else:
        apodization = "none" if text else "unknown"
    return flags, apodization


def _collection_metadata(owner, origin, processing):
    text = _metadata_text(owner, origin)
    processing_text = _metadata_text(processing)
    if "COBLENTZ" in text:
        return "coblentz"
    if "PNNL" in text:
        return "pnnl"
    if re.search(r"\bEPA\b", text):
        return "epa"
    if "NIST" in text:
        return "nist"
    # Some JCAMP exports omit OWNER but retain an explicit Coblentz batch in
    # the processing note. This is provenance recovery, not a processing flag.
    if "COBLENTZ" in processing_text:
        return "coblentz"
    return "unknown"


def _laser_metadata(text):
    match = re.search(r"\b(\d{4})\s*(?:A|ANGSTROM)\b", text)
    wavelength = float(match.group(1)) / 10.0 if match else np.nan
    if not np.isfinite(wavelength):
        category = "unknown"
    elif 470 <= wavelength < 500:
        category = "488_nm"
    elif 500 <= wavelength < 550:
        category = "514_532_nm"
    elif 610 <= wavelength < 680:
        category = "633_nm"
    elif 750 <= wavelength < 820:
        category = "785_nm"
    else:
        category = "other"
    return wavelength, category


def _environment_metadata(text):
    """Parse only numerical conditions whose units are explicit."""
    temperature = pressure = flow_rate = concentration = np.nan
    concentration_unit = "unknown"
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:DEG(?:REE)?S?\s*)?C\b", text)
    if match:
        temperature = float(match.group(1)) + 273.15
    match = re.search(r"(\d+(?:\.\d+)?)\s*MM\s*HG\b|"
                      r"(\d+(?:\.\d+)?)\s*MMHG\b", text)
    if match:
        pressure = float(next(value for value in match.groups() if value))
    match = re.search(r"(\d+(?:\.\d+)?)\s*L\s*/\s*MIN\b", text)
    if match:
        flow_rate = float(match.group(1))
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if match:
        concentration = float(match.group(1))
        concentration_unit = "percent"
    else:
        match = re.search(r"(\d+(?:\.\d+)?)\s*G\s*/\s*L\b", text)
        if match:
            concentration = float(match.group(1))
            concentration_unit = "g_per_l"
    return {
        "concentration_value": concentration,
        "concentration_unit": concentration_unit,
        "temperature_k": temperature,
        "pressure_mmhg": pressure,
        "flow_rate_l_min": flow_rate,
    }


def _canonical_metadata(source, modality, phase="", condition="",
                        spectrometer="", resolution="", processing="",
                        owner="", origin="", sampling=None):
    context = _metadata_text(phase, condition)
    legacy_state, legacy_preparation, legacy_matrix = _legacy_physical_context(context)
    sample_phase = _explicit_phase(phase)
    phase_inferred = False
    # SDBS stores Raman sample state in the condition header rather than a
    # separate phase field.  "liquid" is an explicit source statement;
    # "powder" describes preparation, from which solid phase is inferred.
    if source == "sdbs" and modality == "raman" and sample_phase == "unknown":
        condition_phase = _explicit_phase(condition)
        if condition_phase != "unknown":
            sample_phase = condition_phase
        elif re.search(r"\bPOWDER\b", _metadata_text(condition)):
            sample_phase = "solid"
            phase_inferred = True
    preparation, matrix_high, matrix_low, matrix_boundary = _sample_context(
        phase, condition)
    resolution_value, resolution_bin = _resolution_metadata(resolution)
    laser_value, laser_bin = _laser_metadata(_metadata_text(condition))
    instrument_architecture, coupled_technique = _instrument_metadata(
        _metadata_text(spectrometer))
    processing_flags, apodization_type = _processing_metadata(
        _metadata_text(processing), image_extracted=(source == "sdbs"))
    environment = _environment_metadata(context)
    sampling = {
        "sampling_interval_high_cm1": np.nan,
        "sampling_interval_low_cm1": np.nan,
        "sampling_boundary_cm1": np.nan,
        "sampling_interval_raw": "",
        **(sampling or {}),
    }
    availability = {
        "sample_phase": sample_phase != "unknown",
        "preparation": preparation != "unknown",
        "matrix_high": matrix_high != "unknown",
        "matrix_low": matrix_low != "unknown",
        "matrix_boundary_cm1": np.isfinite(matrix_boundary),
        "measurement_mode": _measurement_mode(_metadata_text(condition)) != "unknown",
        "instrument_architecture": instrument_architecture != "unknown",
        "coupled_technique": bool(str(spectrometer).strip()),
        "resolution_cm1": np.isfinite(resolution_value),
        "sampling_interval_high_cm1": np.isfinite(
            sampling["sampling_interval_high_cm1"]),
        "sampling_interval_low_cm1": np.isfinite(
            sampling["sampling_interval_low_cm1"]),
        "sampling_boundary_cm1": np.isfinite(sampling["sampling_boundary_cm1"]),
        "laser_wavelength_nm": modality == "raman" and np.isfinite(laser_value),
        "concentration_value": np.isfinite(environment["concentration_value"]),
        "temperature_k": np.isfinite(environment["temperature_k"]),
        "pressure_mmhg": np.isfinite(environment["pressure_mmhg"]),
        "flow_rate_l_min": np.isfinite(environment["flow_rate_l_min"]),
        "processing": bool(str(processing).strip()),
        "processing_flags": (
            bool(str(processing).strip()) or source == "sdbs"),
        "collection": _collection_metadata(owner, origin, processing) != "unknown",
    }
    return {
        # v2 semantic metadata
        "metadata_source": source,
        "sample_phase": sample_phase,
        "preparation": preparation,
        "matrix_high": matrix_high,
        "matrix_low": matrix_low,
        "matrix_boundary_cm1": matrix_boundary,
        "measurement_mode": _measurement_mode(_metadata_text(condition)),
        "instrument_architecture": instrument_architecture,
        "coupled_technique": coupled_technique,
        "instrument_model_canonical": str(spectrometer or "").strip(),
        "resolution_cm1": resolution_value,
        **sampling,
        "laser_wavelength_nm": laser_value,
        **environment,
        "raman_setting_raw": str(condition or "") if modality == "raman" else "",
        "processing_flags": processing_flags,
        "apodization_type": apodization_type,
        "collection": _collection_metadata(owner, origin, processing),
        "signal_origin": "digital_jcamp" if source == "nist" else "image_trace",
        "metadata_availability": availability,
        "metadata_inferred": {
            "sample_phase": phase_inferred,
            "preparation": preparation != "unknown",
            "matrix_high": matrix_high != "unknown",
            "matrix_low": matrix_low != "unknown",
            "matrix_boundary_cm1": np.isfinite(matrix_boundary),
            "instrument_architecture": False,
            "sampling_interval_high_cm1": False,
            "sampling_interval_low_cm1": False,
            "sampling_boundary_cm1": False,
            "processing_flags": source == "sdbs",
        },
        "phase_raw": str(phase or ""),
        "condition_raw": str(condition or ""),
        "spectrometer_raw": str(spectrometer or ""),
        "resolution_raw": str(resolution or ""),
        "data_processing_raw": str(processing or ""),
        "collection_raw": _metadata_text(owner, origin),
        # v1 aliases retained for checkpoint/data-loader compatibility.
        "physical_state_canonical": legacy_state,
        "preparation_canonical": legacy_preparation,
        "matrix_canonical": legacy_matrix,
        "instrument_family": (
            "hybrid" if instrument_architecture == "prism_grating"
            else "gc_ir" if coupled_technique == "gc_ir"
            else instrument_architecture),
        "resolution_bin": resolution_bin,
        "processing_origin": (
            "coblentz_digitized" if _collection_metadata(owner, origin, processing) == "coblentz"
            else "digitized_hardcopy" if processing_flags["digitized_hardcopy"]
            else "apodized" if apodization_type not in {"none", "unknown"}
            else "unknown"),
        "laser_bin": laser_bin if modality == "raman" else "not_applicable",
        "metadata_version": METADATA_VERSION,
    }


def _normalize(values, mask):
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(values)
    # Keep frequencies outside the measured range explicitly missing.  A zero
    # here would look like an observed flat baseline and can silently leak into
    # plots or metrics that forget to apply ``mask``.
    result = np.full(values.shape, np.nan, dtype=np.float32)
    if mask.sum() < 2:
        return result
    lo, hi = np.percentile(values[mask], [0.5, 99.5])
    if np.isfinite(hi - lo) and hi > lo:
        result[mask] = np.clip((values[mask] - lo) / (hi - lo), 0, 1)
    return result


def _whittaker_smooth(values, weights, strength):
    identity = eye(len(values), format="csc")
    difference = identity[1:] - identity[:-1]
    weight_matrix = diags(weights, 0, shape=(len(values), len(values)))
    system = csc_matrix(weight_matrix + strength * difference.T * difference)
    rhs = csc_matrix(weight_matrix * np.asmatrix(values).T)
    return np.asarray(spsolve(system, rhs)).reshape(-1)


def _zhang_fit(values, strength=100.0, repetitions=15):
    """Adaptive iteratively reweighted Whittaker baseline used by the old build."""
    original = np.asarray(values, dtype=np.float64)
    weights = np.ones(len(original), dtype=np.float64)
    background = np.zeros_like(original)
    scale = max(abs(original).sum(), np.finfo(np.float64).eps)
    for iteration in range(1, repetitions + 1):
        background = _whittaker_smooth(original, weights, strength)
        difference = original - background
        negatives = difference[difference < 0]
        negative_sum = abs(negatives.sum())
        if not len(negatives) or negative_sum <= 0.001 * scale:
            break
        weights[difference >= 0] = 0
        weights[difference < 0] = np.exp(
            np.clip(iteration * abs(negatives) / negative_sum, None, 50))
        endpoint_weight = np.exp(np.clip(
            iteration * negatives.max() / negative_sum, -50, 0))
        weights[0] = weights[-1] = endpoint_weight
    return original - background


def _longest_true_run(mask):
    longest = current = 0
    for value in np.asarray(mask, dtype=bool):
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def _baseline_candidate_metrics(values, reference_span):
    """Diagnose Zhang over-subtraction before clipping or normalization."""
    values = np.asarray(values, dtype=np.float64)
    differences = np.diff(values)
    noise = 1.4826 * np.median(
        np.abs(differences - np.median(differences))) if len(differences) else 0.0
    tolerance = max(3.0 * noise, 0.005 * reference_span)
    below = values < -tolerance
    negative_excess = np.maximum(-values - tolerance, 0.0)
    # A residual linear ramp is another common baseline failure which is not
    # captured by negative-area statistics alone.
    coordinate = np.linspace(-1.0, 1.0, len(values))
    slope = (float(np.polyfit(coordinate, values, 1)[0])
             if len(values) >= 3 else 0.0)
    return {
        "negative_fraction": float(below.mean()) if len(values) else 1.0,
        "negative_area_ratio": float(
            negative_excess.sum() / max(np.abs(values).sum(), 1e-12)),
        "longest_negative_run": int(_longest_true_run(below)),
        "noise_fraction": float(noise / max(reference_span, 1e-12)),
        "residual_trend_ratio": float(abs(slope) / max(reference_span, 1e-12)),
    }


def _passes_baseline_qc(metrics, points):
    return (
        metrics["negative_fraction"] <= 0.02
        and metrics["negative_area_ratio"] <= 0.001
        and metrics["longest_negative_run"] <= max(12, round(0.02 * points))
        and metrics["residual_trend_ratio"] <= 0.20
    )


def _robust_unit_scale(values):
    values = np.asarray(values, dtype=np.float64)
    lo, hi = np.percentile(values, [0.5, 99.5])
    if not np.isfinite(hi - lo) or hi <= lo:
        return np.zeros_like(values)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _preserves_stretch_region(raw, candidate, grid):
    """Supplemental guard against erasing a clearly present X-H envelope."""
    grid = np.asarray(grid, dtype=np.float64)
    silent = (grid >= 1800.0) & (grid <= 2600.0)
    stretch = (grid >= 2800.0) & (grid <= 3200.0)
    if silent.sum() < 4 or stretch.sum() < 4:
        return True
    raw_scaled = _robust_unit_scale(raw)
    candidate_scaled = _robust_unit_scale(candidate)
    raw_margin = float(np.median(raw_scaled[stretch]) - np.mean(raw_scaled[silent]))
    candidate_margin = float(
        np.median(candidate_scaled[stretch]) - np.mean(candidate_scaled[silent]))
    return not (raw_margin > 0.02 and candidate_margin < 0.0)


def _adaptive_zhang_fit(values, grid, strengths=(100.0, 500.0, 1000.0)):
    """Select the weakest Zhang correction that passes experimental-only QC.

    Candidates are evaluated before clipping/normalization.  If every Zhang
    candidate over-subtracts, the SG-only signal is retained.  No theoretical
    spectrum participates in this decision.
    """
    original = np.asarray(values, dtype=np.float64)
    reference_span = max(float(np.ptp(original)), np.finfo(np.float64).eps)
    diagnostics = {}
    for strength in strengths:
        corrected = _zhang_fit(original, strength=strength)
        metrics = _baseline_candidate_metrics(corrected, reference_span)
        metrics["preserves_stretch_region"] = _preserves_stretch_region(
            original, corrected, grid)
        metrics["passes"] = (
            _passes_baseline_qc(metrics, len(corrected))
            and metrics["preserves_stretch_region"])
        diagnostics[str(int(strength))] = metrics
        if metrics["passes"]:
            return corrected, "adaptive_zhang", float(strength), diagnostics
    return original, "none", None, diagnostics


def _clean_covered_signal(values, mask, use_sg=True, use_baseline=True):
    cleaned = np.asarray(values, dtype=np.float64).copy()
    indices = np.flatnonzero(mask)
    if len(indices) < SG_WINDOW:
        return cleaned, "none", None, {}
    covered = cleaned[indices]
    if use_sg:
        covered = savgol_filter(covered, window_length=SG_WINDOW,
                                polyorder=SG_ORDER,
                                mode="interp")
    method, strength, diagnostics = "none", None, {}
    if use_baseline:
        covered, method, strength, diagnostics = _adaptive_zhang_fit(
            covered, GRID[indices])
    cleaned[indices] = covered
    return cleaned, method, strength, diagnostics


def _standardize(x, y, use_sg=True, use_baseline=True):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[valid], np.asarray(y)[valid]
    order = np.argsort(x)
    x, y = x[order], y[order]
    x, unique = np.unique(x, return_index=True)
    y = y[unique]
    mask = (GRID >= x[0]) & (GRID <= x[-1]) if len(x) > 1 else np.zeros(1024, bool)
    interpolated = np.full(1024, np.nan)
    if mask.any():
        interpolated[mask] = np.interp(GRID[mask], x, y)
        interpolated, method, strength, diagnostics = _clean_covered_signal(
            interpolated, mask, use_sg=use_sg, use_baseline=use_baseline)
    else:
        method, strength, diagnostics = "none", None, {}
    return _normalize(interpolated, mask), mask, method, strength, diagnostics


def _spectrum_qc(spectrum, mask, trace=None, observed=None, confidence=None,
                 modality=None):
    """Compute experimental-only signal and image-trace diagnostics."""
    spectrum = np.asarray(spectrum, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(spectrum)
    coverage = float(mask.mean())
    values = spectrum[mask]
    dynamic_range = float(np.ptp(values)) if len(values) else 0.0
    edge_points = max(2, int(round(0.02 * len(spectrum))))
    edge_mask = np.zeros_like(mask)
    valid_indices = np.flatnonzero(mask)
    if len(valid_indices):
        edge_mask[valid_indices[:edge_points]] = True
        edge_mask[valid_indices[-edge_points:]] = True
    edge_amplitude = (float(np.nanmax(spectrum[edge_mask]))
                      if edge_mask.any() else np.nan)
    left_edge_excursion = right_edge_excursion = np.nan
    peak_count = active_block_count = 0
    snr_db = -np.inf
    if len(valid_indices) >= 40:
        covered = spectrum[valid_indices]
        smooth_window = min(31, len(covered) - (1 - len(covered) % 2))
        smooth_window = max(5, smooth_window)
        smooth = savgol_filter(
            covered, window_length=smooth_window, polyorder=2, mode="interp")
        residual = covered - smooth
        noise = 1.4826 * np.median(
            np.abs(residual - np.median(residual)))
        signal = np.percentile(covered, 99) - np.percentile(covered, 5)
        snr_db = float(20.0 * np.log10(
            max(signal, 1e-12) / max(noise, 1e-12)))
        # Integrated boundary derivative: compare the endpoint with a robust
        # interior shoulder. This detects a ramp spread across several SG-
        # smoothed bins, which a pointwise maximum derivative can miss.
        left_edge_excursion = float(abs(
            covered[0] - np.nanmedian(covered[24:40])))
        right_edge_excursion = float(abs(
            covered[-1] - np.nanmedian(covered[-40:-24])))
        peak_count = int(len(find_peaks(
            covered, prominence=0.1, distance=3)[0]))
        active_block_count = int(sum(
            np.nanmax(block) > 0.1 for block in np.array_split(covered, 32)))
    metrics = {
        "grid_coverage": coverage,
        "dynamic_range": dynamic_range,
        "edge_amplitude": edge_amplitude,
        "left_edge_excursion": left_edge_excursion,
        "right_edge_excursion": right_edge_excursion,
        "peak_count": peak_count,
        "active_block_count": active_block_count,
        "snr_db": snr_db,
        "observed_fraction": np.nan,
        "large_jump_fraction": np.nan,
        "flat_fraction": np.nan,
    }
    flags = []
    if coverage < 0.5:
        flags.append("low_grid_coverage")
    if dynamic_range < 0.05:
        flags.append("low_dynamic_range")
    if np.isfinite(edge_amplitude) and edge_amplitude > 0.8:
        flags.append("high_edge_amplitude")
    # The 400 cm^-1 boundary often contains legitimate fingerprint intensity
    # (and the Raman cutoff), so retain it as a diagnostic. The observed image
    # tracing artifact is a high-wavenumber jump at the 4000 cm^-1 boundary.
    if left_edge_excursion > 0.2:
        flags.append("left_edge_discontinuity")
    if right_edge_excursion > 0.2:
        flags.append("right_edge_discontinuity")
    if (modality == "ir" and peak_count < 5 and active_block_count < 8):
        flags.append("sparse_ir")
    if trace is not None:
        trace = np.asarray(trace, dtype=np.float64)
        observed = np.asarray(observed, dtype=bool)
        differences = np.abs(np.diff(trace))
        metrics["observed_fraction"] = float(observed.mean())
        metrics["large_jump_fraction"] = float(np.mean(differences > 8.0))
        metrics["flat_fraction"] = float(np.mean(differences < 0.5))
        if confidence is not None and confidence < 0.75:
            flags.append("low_trace_confidence")
        if metrics["observed_fraction"] < 0.75:
            flags.append("low_trace_coverage")
        if metrics["large_jump_fraction"] > 0.3:
            flags.append("many_large_jumps")
        if metrics["flat_fraction"] > 0.9:
            flags.append("trace_too_flat")
    # A successfully returned image trace is AI-readable. ``signal_pass`` is
    # the stricter, recommended training qualification. Morphology statistics
    # and edge amplitude remain diagnostic because sharp/edge peaks can be
    # chemically real and should not be silently deleted.
    read_failures = {"low_trace_coverage", "trace_too_flat"}
    signal_failures = read_failures | {"low_trace_confidence",
                                      "low_grid_coverage", "low_dynamic_range",
                                      "right_edge_discontinuity", "sparse_ir"}
    metrics["ai_read_pass"] = not bool(read_failures.intersection(flags))
    metrics["signal_pass"] = not bool(signal_failures.intersection(flags))
    metrics["qc_flags"] = flags
    return metrics


def _jcamp_fields(text):
    fields, data = {}, []
    in_data = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("##"):
            key, _, value = line[2:].partition("=")
            fields[key.strip().upper()] = value.strip()
            in_data = key.strip().upper() in {"XYDATA", "XYPOINTS", "PEAK TABLE"}
        elif in_data and line and not line.startswith("$$"):
            try:
                data.append([float(v) for v in re.split(r"[\s,;]+", line) if v])
            except ValueError:
                continue
    return fields, data


def _decode_jcamp(text):
    fields, rows = _jcamp_fields(text)
    xf = float(fields.get("XFACTOR", 1) or 1)
    yf = float(fields.get("YFACTOR", 1) or 1)
    dx = float(fields.get("DELTAX", 0) or 0) * xf
    x, y = [], []
    compressed = "X++" in fields.get("XYDATA", "").upper()
    for row in rows:
        if len(row) < 2:
            continue
        if compressed:
            step = dx or ((float(fields.get("LASTX", row[0])) * xf - row[0] * xf) /
                          max(int(fields.get("NPOINTS", len(row))) - 1, 1))
            x.extend(row[0] * xf + step * np.arange(len(row) - 1))
            y.extend(np.asarray(row[1:]) * yf)
        else:
            x.append(row[0] * xf)
            y.append(row[1] * yf)
    return fields, np.asarray(x), np.asarray(y)


def preprocess_nist(source, mapping_csv, output, limit=None, use_sg=True,
                    use_baseline=True):
    mapping = pd.read_csv(mapping_csv).set_index("compound_id")
    records = []
    with zipfile.ZipFile(source) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(('.jdx', '.dx'))]
        for member in tqdm(members[:limit], desc="NIST JCAMP"):
            fields, x, y = _decode_jcamp(archive.read(member).decode("latin-1", "replace"))
            raw_id = fields.get("$NIST ID") or Path(member).stem.split("_IR_")[0]
            if raw_id not in mapping.index or len(x) < 2:
                continue
            x_units = fields.get("XUNITS", "").upper()
            y_units = fields.get("YUNITS", "").upper()
            flags = []
            if "MICROM" in x_units:
                good = x > 0
                x, y = 10000.0 / x[good], y[good]
            elif not ("1/CM" in x_units or "CM-1" in x_units or "WAVENUM" in x_units):
                flags.append("unknown_x_units")
            if "TRANSMITTANCE" in y_units:
                if np.nanpercentile(y, 95) > 1.5:
                    y = y / 100.0
                y = -np.log10(np.clip(y, 1e-4, 1.0))
            elif "ABSORBANCE" not in y_units:
                flags.append("unknown_y_units")
            spectrum, mask, baseline_method, baseline_strength, baseline_qc = (
                _standardize(x, y, use_sg, use_baseline))
            qc = _spectrum_qc(spectrum, mask, modality="ir")
            flags.extend(qc.pop("qc_flags"))
            meta = mapping.loc[raw_id]
            phase = fields.get("STATE", "")
            condition = fields.get("SAMPLING PROCEDURE", "")
            spectrometer = fields.get("SPECTROMETER/DATA SYSTEM", "")
            resolution = fields.get("RESOLUTION", "")
            processing = fields.get("DATA PROCESSING", "")
            owner = fields.get("OWNER", fields.get("$OWNER", ""))
            origin = fields.get("ORIGIN", "")
            canonical = _canonical_metadata(
                "nist", "ir", phase, condition, spectrometer, resolution,
                processing, owner=owner, origin=origin,
                sampling=(
                    _native_sampling_metadata(x)
                    if ("1/CM" in x_units or "CM-1" in x_units
                        or "WAVENUM" in x_units)
                    else None))
            records.append({
                "inchi": meta.inchi, "modality": "ir", "wavenumber": GRID.astype(np.float32),
                "spectrum": spectrum, "mask": mask, "preprocessed": True,
                "experimental_id": f"nist:{raw_id}:{Path(member).stem}",
                "file_id": member, "source_record_id": str(raw_id),
                "source": "nist", "raw_x_units": x_units,
                "raw_y_units": y_units, "phase": phase,
                "condition": condition, "spectrometer": spectrometer,
                "resolution": resolution, "data_processing": processing,
                "instrument_parameters_raw": fields.get(
                    "INSTRUMENT PARAMETERS", ""),
                "raw_points": len(x), **qc,
                "qc_flags": flags, "preprocessing_version": VERSION,
                "sg_window": SG_WINDOW if use_sg else None,
                "sg_order": SG_ORDER if use_sg else None,
                "baseline_method": baseline_method,
                "baseline_strength": baseline_strength,
                "baseline_qc": baseline_qc,
                **canonical,
            })
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(output, index=False)
    print(f"NIST: wrote {len(records)} records to {output}")
    return records


def _load_sdbs_inchi(path):
    result = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                key, value = json.loads("{" + line.strip().rstrip(",") + "}").popitem()
                result[str(key)] = value
            except (json.JSONDecodeError, ValueError):
                continue
    return result


def _count_lines(path, chunk_size=16 * 1024 * 1024):
    """Count JSONL records with chunked binary reads for tqdm's total."""
    count = 0
    last_byte = b""
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            count += chunk.count(b"\n")
            last_byte = chunk[-1:]
    return count + int(bool(last_byte) and last_byte != b"\n")


def _trace_image(blob, modality, use_sg=True, use_baseline=True):
    image = np.asarray(Image.open(io.BytesIO(blob)).convert("L"))
    height, width = image.shape
    aspect_ratio = width / height
    if modality == "ir" and 1.25 <= aspect_ratio <= 1.35:
        # Legacy NIDA sheet: header + plot + peak table.  Some archived images
        # are an 80% resize of the canonical 553 x 715 layout, so crop by
        # relative coordinates rather than absolute pixels.
        y0, y1 = round(95 / 553 * height), round(415 / 553 * height)
        x0, x_end = round(31 / 715 * width), round(714 / 715 * width)
        crop = image[y0:y1, x0:x_end]
        split, x1, x2 = round(0.382 * crop.shape[1]), (4000, 2000), (1999, 400)
    elif modality == "ir" and 1.75 <= aspect_ratio <= 1.90:
        # Compact IR...TK plot without header/table.  Canonical images are
        # 441 x 800; 528 x 959 is the same template at a higher resolution.
        y0, y1 = round(21 / 441 * height), round(393 / 441 * height)
        x0, x_end = round(66 / 800 * width), round(778 / 800 * width)
        crop = image[y0:y1, x0:x_end]
        split, x1, x2 = round(0.384 * crop.shape[1]), (4000, 2000), (1999, 400)
    elif modality == "raman" and image.shape[0] >= 279 and image.shape[1] > 25:
        # The archived Raman plot continues to zero shift. Mapping its right
        # edge directly to 400 cm^-1 compresses the Rayleigh-cutoff rise into
        # the training grid and creates an artificial boundary spike.
        crop, split, x1, x2 = image[95:279, 24:-1], 237, (4000, 2000), (1999, 0)
    else:
        raise ValueError(f"unsupported image layout {image.shape}")
    dark = crop < TRACE_THRESHOLD
    dark[dark.mean(axis=1) > 0.65, :] = False
    dark[:, dark.mean(axis=0) > 0.65] = False
    # The compact IR template leaves tick glyphs immediately inside the plot
    # crop.  If tracing starts there, the greedy initializer can lock onto the
    # bottom tick/axis and jump to the real curve a few columns later, creating
    # a false 3900--4000 cm^-1 spike.  Ignore a small, resolution-scaled frame
    # margin and reconstruct it later from the first/last genuine trace point.
    if modality == "ir" and 1.75 <= aspect_ratio <= 1.90:
        # The y-axis lies roughly 14 px inside the canonical crop in some TK
        # exports. Twenty pixels removes the complete frame/tick region while
        # discarding only about 1% of the 4000--2000 cm^-1 segment.
        frame_margin = max(3, round(20 / 712 * crop.shape[1]))
        dark[:, :frame_margin] = False
        dark[:, -frame_margin:] = False
    trace = np.full(dark.shape[1], np.nan, dtype=np.float64)
    previous = None
    for col in range(dark.shape[1]):
        candidates = np.flatnonzero(dark[:, col])
        if len(candidates):
            # IR source images are transmittance plots whose trace normally
            # enters from the upper baseline; Raman traces enter from the
            # lower baseline. Source-aware initialization avoids locking onto
            # a tick glyph at the opposite edge of the first usable column.
            initial = candidates[0] if modality == "ir" else candidates[-1]
            chosen = (initial if previous is None else
                      candidates[np.argmin(abs(candidates - previous))])
            # Grayscale-weighted centroid gives a sub-pixel trace and reduces
            # staircase artifacts without smoothing along the frequency axis.
            neighborhood = candidates[np.abs(candidates - chosen) <= 2]
            weights = np.maximum(
                TRACE_THRESHOLD - crop[neighborhood, col].astype(np.float64),
                1.0)
            previous = float(np.average(neighborhood, weights=weights))
            trace[col] = previous
    observed = np.isfinite(trace)
    if observed.sum() < 0.5 * len(trace):
        raise ValueError("insufficient traced columns")
    cols = np.arange(len(trace))
    trace = np.interp(cols, cols[observed], trace[observed])
    x = np.r_[np.linspace(*x1, min(split, len(trace)), endpoint=True),
              np.linspace(*x2, max(len(trace) - split, 0), endpoint=True)]
    signal = trace if modality == "ir" else -trace
    spectrum, mask, baseline_method, baseline_strength, baseline_qc = (
        _standardize(x, signal, use_sg, use_baseline))
    jumps = np.abs(np.diff(trace))
    confidence = float(observed.mean() * np.exp(-np.median(jumps) / 8.0))
    qc = _spectrum_qc(spectrum, mask, trace, observed, confidence,
                      modality=modality)
    qc["crop_shape"] = tuple(crop.shape)
    qc["baseline_method"] = baseline_method
    qc["baseline_strength"] = baseline_strength
    qc["baseline_qc"] = baseline_qc
    return spectrum, mask, confidence, image.shape, qc


def _trace_image_task(task):
    """Pickle-friendly worker entry point for CPU-heavy image processing."""
    blob, modality, use_sg, use_baseline = task
    return _trace_image(blob, modality, use_sg, use_baseline)


def _is_spectral_attachment(entry, modality):
    """Reject formula/assignment thumbnails misplaced in spectrum lists."""
    source = str(entry.get("src", "")).lower()
    if not source:
        return True
    expected = "spectraltype=ir" if modality == "ir" else "spectraltype=rm"
    return expected in source and "filetype=spectrl" in source


def _write_lmdb(records, output):
    temporary = Path(str(output) + ".incomplete")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Refusing to overwrite {output} or {temporary}")
    output.parent.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(temporary), subdir=False, map_size=int(1e12), meminit=False)
    with env.begin(write=True) as txn:
        for index, record in enumerate(records):
            txn.put(str(index).encode(), pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
        txn.put(b"length", pickle.dumps(len(records)))
    env.sync(); env.close()
    os.replace(temporary, output)
    lock = Path(str(temporary) + "-lock")
    if lock.exists():
        lock.unlink()


def preprocess_sdbs(jsonl, images_tar, inchi_file, output, limit=None,
                    use_sg=True, use_baseline=True, reject_unreadable=False,
                    workers=DEFAULT_WORKERS):
    """Digitize SDBS images with bounded process-level parallelism.

    Only the parent reads ``images.tar`` and writes LMDB. Workers receive image
    bytes and perform decoding, tracing, smoothing, baseline subtraction, and
    QC. Bounding pending work avoids retaining the full archive in memory.
    """
    inchi = _load_sdbs_inchi(inchi_file)
    records, audit, failures = [], [], 0
    seen_identifiers = set()

    def failed_audit(meta, error):
        return {
            **meta, "error": str(error), "ai_read_pass": False,
            "signal_pass": False, "qc_flags": ["image_trace_failed"],
            "preprocessing_version": VERSION,
        }

    def consume(meta, result=None, error=None):
        nonlocal failures
        if error is not None:
            failures += 1
            audit.append(failed_audit(meta, error))
            return
        spectrum, mask, confidence, shape, qc = result
        keep_record = not reject_unreadable or qc["signal_pass"]
        flags = qc.pop("qc_flags")
        baseline_method = qc.pop("baseline_method")
        baseline_strength = qc.pop("baseline_strength")
        baseline_qc = qc.pop("baseline_qc")
        record = {
            **meta,
            "spectrum": spectrum, "mask": mask,
            "spec_type": meta["modality"], "preprocessed": True,
            "image_shape": shape, "trace_confidence": confidence,
            **qc, "qc_flags": flags, "preprocessing_version": VERSION,
            "sg_window": SG_WINDOW if use_sg else None,
            "sg_order": SG_ORDER if use_sg else None,
            "baseline_method": baseline_method,
            "baseline_strength": baseline_strength,
            "baseline_qc": baseline_qc,
        }
        audit.append(record)
        if keep_record:
            records.append(record)
        else:
            failures += 1

    executor = (futures.ProcessPoolExecutor(max_workers=workers)
                if workers > 1 else None)
    pending = {}
    max_pending = max(1, workers * 4)
    total_compounds = _count_lines(jsonl)
    if limit is not None:
        total_compounds = min(total_compounds, limit)
    submitted = 0

    def drain(wait_for_all=False):
        if not pending:
            return
        if wait_for_all:
            completed = list(futures.as_completed(tuple(pending)))
        else:
            completed, _ = futures.wait(
                tuple(pending), return_when=futures.FIRST_COMPLETED)
        for future in completed:
            meta = pending.pop(future)
            try:
                consume(meta, result=future.result())
            except Exception as exc:
                consume(meta, error=exc)

    with tarfile.open(images_tar) as images, open(jsonl, encoding="utf-8", errors="replace") as source:
        try:
            progress = tqdm(
                source, total=total_compounds,
                desc=f"SDBS compounds ({workers} workers)", unit="compound")
            for line_no, line in enumerate(progress):
                if limit is not None and line_no >= limit:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    failures += 1
                    continue
                sdbs_id = str(row.get("SDBSNo", ""))
                identifier = inchi.get(sdbs_id)
                mol = Chem.MolFromInchi(identifier) if identifier else None
                if mol is None:
                    continue
                smiles = Chem.MolToSmiles(
                    mol, canonical=True, isomericSmiles=False,
                    kekuleSmiles=True)
                for key, entries in row.get("images", {}).items():
                    modality = "ir" if key.upper().startswith("IR") else (
                        "raman" if key.upper().startswith("RAMAN") else None)
                    if modality is None:
                        continue
                    condition = key.split("_", 1)[0].split(":", 1)[-1].strip()
                    for entry in entries:
                        image_hash = entry.get("img_hash")
                        experimental_id = (
                            f"sdbs:{sdbs_id}:{modality}:{image_hash}")
                        if experimental_id in seen_identifiers:
                            continue
                        seen_identifiers.add(experimental_id)
                        meta = {
                            "inchi": identifier, "kekule_smiles": smiles,
                            "source": "sdbs", "file_id": sdbs_id,
                            "source_record_id": sdbs_id,
                            "image_hash": image_hash, "modality": modality,
                            "experimental_id": experimental_id,
                            "condition": condition,
                            "compound_name": row.get("CompoundName", ""),
                            "formula": row.get("MolecularFormula", ""),
                            **_canonical_metadata(
                                "sdbs", modality, condition=condition),
                        }
                        if not _is_spectral_attachment(entry, modality):
                            consume(meta, error="non-spectral attachment")
                            continue
                        try:
                            member = images.getmember(f"image/{image_hash}")
                            blob = images.extractfile(member).read()
                        except (KeyError, OSError) as exc:
                            consume(meta, error=exc)
                            continue
                        task = (blob, modality, use_sg, use_baseline)
                        if executor is None:
                            submitted += 1
                            try:
                                consume(meta, result=_trace_image_task(task))
                            except Exception as exc:
                                consume(meta, error=exc)
                        else:
                            submitted += 1
                            pending[executor.submit(_trace_image_task, task)] = meta
                            if len(pending) >= max_pending:
                                drain()
                progress.set_postfix(images=submitted, pending=len(pending),
                                     valid=len(records), failed=failures)
            drain(wait_for_all=True)
            progress.set_postfix(images=submitted, pending=0,
                                 valid=len(records), failed=failures,
                                 refresh=True)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
    # Completion order differs across worker counts; stable IDs keep the LMDB
    # byte-level ordering reproducible and simplify QC diffs between runs.
    records.sort(key=lambda item: item["experimental_id"])
    audit.sort(key=lambda item: item["experimental_id"])
    _write_lmdb(records, output)
    print(f"SDBS: wrote {len(records)} records to {output}; skipped {failures} images")
    return records, audit


def _write_qc_report(records, destination):
    """Write compact per-spectrum diagnostics without array-valued fields."""
    columns = (
        "experimental_id", "source", "file_id", "image_hash", "modality",
        "condition", "error", "image_shape", "crop_shape", "trace_confidence",
        "grid_coverage", "observed_fraction", "large_jump_fraction",
        "flat_fraction", "edge_amplitude", "dynamic_range", "ai_read_pass",
        "left_edge_excursion", "right_edge_excursion", "signal_pass",
        "peak_count", "active_block_count", "snr_db",
        "baseline_method", "baseline_strength",
        "sample_phase", "preparation", "matrix_high", "matrix_low",
        "matrix_boundary_cm1", "measurement_mode",
        "instrument_architecture", "coupled_technique", "collection",
        "signal_origin", "resolution_cm1", "sampling_interval_high_cm1",
        "sampling_interval_low_cm1", "sampling_boundary_cm1",
        "laser_wavelength_nm", "apodization_type",
        "physical_state_canonical", "preparation_canonical",
        "matrix_canonical", "instrument_family", "resolution_bin",
        "processing_origin", "laser_bin", "metadata_version",
        "qc_flags", "preprocessing_version",
    )
    rows = [{key: record.get(key) for key in columns} for record in records]
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(destination, index=False)
    summary = {key: float(frame[key].mean()) for key in
               ("ai_read_pass", "signal_pass") if key in frame and len(frame)}
    print(f"QC: wrote {len(frame)} rows to {destination}; {summary}")


def _write_metadata_report(records, destination):
    """Write category counts for successfully preprocessed spectra."""
    fields = (
        "sample_phase", "preparation", "matrix_high", "matrix_low",
        "measurement_mode", "instrument_architecture", "coupled_technique",
        "collection", "signal_origin", "apodization_type",
    )
    usable = [record for record in records if record.get("preprocessed", False)]
    rows = []
    for source in ("nist", "sdbs"):
        source_records = [record for record in usable
                          if record.get("source") == source]
        modalities = sorted({record.get("modality", "unknown")
                             for record in source_records})
        for modality in modalities:
            subset = [record for record in source_records
                      if record.get("modality", "unknown") == modality]
            for field in fields:
                counts = pd.Series(
                    [record.get(field, "unknown") for record in subset],
                    dtype="object").fillna("unknown").value_counts()
                for category, count in counts.items():
                    rows.append({
                        "source": source, "modality": modality,
                        "field": field, "category": category,
                        "count": int(count),
                        "fraction": float(count / max(len(subset), 1)),
                    })
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(destination, index=False)
    print(f"Metadata: wrote {len(frame)} category rows to {destination}")
    if len(frame):
        known = frame[~frame.category.isin(
            ["unknown", "not_applicable"])].groupby(
                ["source", "modality", "field"], as_index=False)["count"].sum()
        totals = {(source, modality): sum(
            record.get("source") == source and
            record.get("modality", "unknown") == modality
            for record in usable)
            for source, modality in known[["source", "modality"]]
            .drop_duplicates().itertuples(index=False, name=None)}
        known["coverage"] = [row["count"] / totals[(row["source"], row["modality"])]
                             for _, row in known.iterrows()]
        print("Metadata known-category coverage:")
        print(known.pivot_table(
            index=["source", "modality"], columns="field",
            values="coverage", fill_value=0).round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("nist", "sdbs", "all"), default="all")
    parser.add_argument("--raw-root", type=Path, default=Path("datasets/expspec/raw_sources"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("datasets/harmospec-raw-v3"))
    parser.add_argument("--limit", type=int, help="Debug limit per source (archive members/JSON rows)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"SDBS image worker processes (default: {DEFAULT_WORKERS})")
    parser.add_argument("--no-sg", action="store_true",
                        help="Disable the default SG(9, 2) smoothing ablation")
    parser.add_argument("--no-baseline", action="store_true",
                        help="Disable the default Zhang baseline subtraction ablation")
    parser.add_argument("--reject-unreadable", action="store_true",
                        help="Exclude SDBS traces failing signal QC (default: flag only)")
    parser.add_argument("--qc-report", type=Path,
                        help="Optional CSV with per-spectrum QC diagnostics")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    use_sg, use_baseline = not args.no_sg, not args.no_baseline
    all_records = []
    if args.source in {"nist", "all"}:
        all_records.extend(preprocess_nist(
            args.raw_root / "nist/nist_IR.zip",
            args.raw_root / "nist/nist_inchi.csv",
            args.output_dir / "nist_exp.parquet", args.limit,
            use_sg, use_baseline))
    if args.source in {"sdbs", "all"}:
        records, audit = preprocess_sdbs(
            args.raw_root / "sdbs/en-database-sdbs.jsonl",
            args.raw_root / "sdbs/images.tar",
            args.raw_root / "sdbs/inchis.txt",
            args.output_dir / "sdbs_exp.lmdb", args.limit,
            use_sg, use_baseline, args.reject_unreadable, args.workers)
        all_records.extend(audit)
    _write_qc_report(all_records, args.qc_report or
                     args.output_dir / "qc_report.csv")
    _write_metadata_report(all_records, args.output_dir /
                           "metadata_distribution.csv")


if __name__ == "__main__":
    main()
