#!/usr/bin/env python3
"""Preprocess numeric peptide Raman spectra stored in a ZIP archive.

The pipeline is deliberately separate from NIST/SDBS ingestion: these spectra
are already numeric and need no image tracing.  It performs robust spike
replacement, Savitzky--Golay smoothing, configurable Zhang/ModPoly/IModPoly
baseline removal, edge-artifact masking, interpolation onto a common grid,
and explicit QC.
Values outside the measured support are retained as NaN with ``mask=False``.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, medfilt, savgol_filter
from scipy.sparse import csc_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from tqdm import tqdm


VERSION = "peptide-raman-v7-sg-zhang-segmented-postsg-mask3200-snr-qc"
AMINO_ACID_ALIASES = {
    "ala": "A", "arg": "R", "aspacid": "D", "aspagine": "N",
    "cys": "C", "gln": "Q", "gluacid": "E", "gly": "G",
    "iso": "I", "leu": "L", "lys": "K", "met": "M", "phe": "F",
    "pro": "P", "ser": "S", "thr": "T", "try": "W", "tyr": "Y",
    "val": "V", "组氨酸": "H", "蛋氨酸": "M", "赖氨酸": "K",
}
VALID_RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess numeric 785-nm powder peptide Raman spectra")
    parser.add_argument("--input", type=Path, required=True,
                        help="ZIP archive containing raw/*.txt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid-min", type=float, default=400.0)
    parser.add_argument("--grid-max", type=float, default=4000.0)
    parser.add_argument("--grid-points", type=int, default=1024)
    parser.add_argument("--sg-window", type=int, default=7)
    parser.add_argument("--sg-order", type=int, default=3)
    parser.add_argument(
        "--post-sg-window", type=int, default=7,
        help="Savitzky--Golay window after baseline subtraction; 0 disables it.")
    parser.add_argument(
        "--post-sg-order", type=int, default=3,
        help="Savitzky--Golay order after baseline subtraction.")
    parser.add_argument(
        "--baseline", choices=("zhang", "modpoly", "imodpoly", "none"),
        default="zhang")
    parser.add_argument("--baseline-strength", type=float, default=100.0)
    parser.add_argument("--baseline-iterations", type=int, default=30)
    parser.add_argument(
        "--baseline-degree", type=int, default=2,
        help="Polynomial degree for ModPoly/IModPoly.")
    parser.add_argument(
        "--baseline-gradient", type=float, default=0.001,
        help="Relative convergence threshold for ModPoly/IModPoly.")
    parser.add_argument(
        "--segment-baseline-start", type=float, default=2600.0,
        help=("Start a second baseline pass at this Raman shift. "
              "Use a negative value to disable the segmented pass."))
    parser.add_argument("--segment-baseline-strength", type=float, default=1.0)
    parser.add_argument("--segment-baseline-iterations", type=int, default=20)
    parser.add_argument("--spike-threshold", type=float, default=10.0,
                        help="MAD threshold for isolated positive cosmic spikes")
    parser.add_argument("--edge-window", type=int, default=32,
                        help="Maximum grid bins masked at each abnormal edge")
    parser.add_argument("--edge-threshold", type=float, default=0.30,
                        help="Endpoint excursion relative to robust signal range")
    parser.add_argument(
        "--detector-cutoff", type=float, default=3200.0,
        help=("Mark grid points above this Raman shift invalid while retaining "
              "the aligned 400--4000 cm^-1 grid; use a negative value to "
              "disable."))
    parser.add_argument("--min-coverage", type=float, default=0.60)
    parser.add_argument("--min-peaks", type=int, default=3)
    parser.add_argument(
        "--min-snr-db", type=float, default=40.0,
        help=("Minimum robust signal-to-noise ratio in dB. Noise is estimated "
              "from adjacent differences in the low-intensity half of the "
              "processed spectrum; use a negative value to disable."))
    parser.add_argument(
        "--manual-reject-file", type=Path,
        help="Optional CSV containing a sample_id column of manual rejections.")
    parser.add_argument(
        "--select-best-per-sequence", action="store_true",
        help=("After automatic and manual QC, retain only the highest-SNR "
              "measurement for each sample_class/sequence pair."))
    parser.add_argument("--laser-wavelength", type=float, default=785.0)
    parser.add_argument("--sample-phase", default="solid")
    parser.add_argument("--preparation", default="powder")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args):
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.grid_min >= args.grid_max or args.grid_points < 2:
        raise ValueError("Invalid output grid")
    if args.sg_window < 3 or args.sg_window % 2 == 0:
        raise ValueError("--sg-window must be an odd integer >= 3")
    if args.sg_order >= args.sg_window:
        raise ValueError("--sg-order must be smaller than --sg-window")
    if args.post_sg_window != 0:
        if args.post_sg_window < 3 or args.post_sg_window % 2 == 0:
            raise ValueError("--post-sg-window must be 0 or an odd integer >= 3")
        if args.post_sg_order >= args.post_sg_window:
            raise ValueError(
                "--post-sg-order must be smaller than --post-sg-window")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{args.output_dir} is not empty; pass --overwrite to replace outputs")
    if args.detector_cutoff >= 0 and args.detector_cutoff <= args.grid_min:
        raise ValueError("--detector-cutoff must exceed --grid-min or be negative to disable")
    if args.segment_baseline_start >= 0 and args.segment_baseline_start >= args.grid_max:
        raise ValueError("--segment-baseline-start must be below --grid-max or negative")
    if args.segment_baseline_strength <= 0:
        raise ValueError("--segment-baseline-strength must be positive")
    if args.baseline_degree < 1:
        raise ValueError("--baseline-degree must be a positive integer")
    if args.baseline_gradient <= 0:
        raise ValueError("--baseline-gradient must be positive")
    if args.manual_reject_file is not None and not args.manual_reject_file.is_file():
        raise FileNotFoundError(args.manual_reject_file)


def robust_snr(values, eps=1e-8):
    """Estimate Raman SNR without treating broad bands as noise.

    Signal is the robust P99-P10 amplitude. Noise is estimated from the MAD
    of adjacent differences for pairs that both lie in the low-intensity half
    of the spectrum. Dividing by sqrt(2) converts difference noise back to a
    per-bin standard deviation. The estimator is scale invariant and robust
    to isolated peaks and residual cosmic rays.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 16:
        return np.nan, np.nan, np.nan

    signal_amplitude = float(
        np.percentile(values, 99) - np.percentile(values, 10))
    low_intensity = values <= np.percentile(values, 50)
    differences = np.diff(values)
    background_pairs = low_intensity[:-1] & low_intensity[1:]
    noise_differences = differences[background_pairs]
    if len(noise_differences) < 8:
        return signal_amplitude, np.nan, np.nan

    center = np.median(noise_differences)
    noise_sigma = float(
        1.4826 * np.median(np.abs(noise_differences - center)) / np.sqrt(2))
    snr = signal_amplitude / max(noise_sigma, eps)
    snr_db = float(20.0 * np.log10(max(snr, eps)))
    return signal_amplitude, noise_sigma, snr_db


def parse_numeric_text(blob):
    pairs = []
    text = blob.decode("utf-8-sig", errors="ignore")
    for line in text.splitlines():
        fields = re.split(r"[\s,;]+", line.strip())
        if len(fields) < 2:
            continue
        try:
            x, y = float(fields[0]), float(fields[1])
        except ValueError:
            continue
        if np.isfinite(x) and np.isfinite(y):
            pairs.append((x, y))
    if len(pairs) < 16:
        raise ValueError(f"only {len(pairs)} numeric rows")
    values = np.asarray(pairs, dtype=np.float64)
    x, y = values[:, 0], values[:, 1]
    order = np.argsort(x)
    x, y = x[order], y[order]
    unique, inverse = np.unique(x, return_inverse=True)
    if len(unique) != len(x):
        sums = np.bincount(inverse, weights=y)
        counts = np.bincount(inverse)
        x, y = unique, sums / counts
    return x, y


def decoded_member_name(info):
    """Recover UTF-8 names from ZIPs written without the UTF-8 flag."""
    name = info.filename
    if info.flag_bits & 0x800:
        return name
    try:
        return name.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def parse_identity(member):
    stem = Path(member).stem
    lowered = stem.lower()
    alias = next((key for key in AMINO_ACID_ALIASES
                  if lowered == key or lowered.startswith(key + "-")), None)
    if alias is not None:
        sequence = AMINO_ACID_ALIASES[alias]
        sample_class = "amino_acid_control"
    else:
        token = re.split(r"[-_\s]", stem, maxsplit=1)[0].upper()
        if 2 <= len(token) <= 20 and set(token) <= VALID_RESIDUES:
            sequence = token
            sample_class = "peptide"
        else:
            sequence = ""
            sample_class = "unresolved"
    match = re.search(r"-(\d+)(?:\.[^.]+)?$", stem)
    replicate = int(match.group(1)) if match else 1
    return stem, sequence, sample_class, replicate


def replace_cosmic_spikes(values, threshold):
    values = np.asarray(values, dtype=np.float64).copy()
    if len(values) < 7:
        return values, 0
    local = medfilt(values, kernel_size=5)
    residual = values - local
    center = np.median(residual)
    mad = 1.4826 * np.median(np.abs(residual - center))
    if not np.isfinite(mad) or mad <= np.finfo(float).eps:
        return values, 0
    candidates = residual > center + threshold * mad
    # Require an isolated maximum; broad legitimate Raman bands are retained.
    isolated = candidates.copy()
    isolated[1:-1] &= (values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])
    isolated[[0, -1]] = False
    values[isolated] = local[isolated]
    return values, int(isolated.sum())


def whittaker_smooth(values, weights, strength):
    identity = eye(len(values), format="csc")
    difference = identity[1:] - identity[:-1]
    system = csc_matrix(
        diags(weights, 0) + strength * difference.T * difference)
    rhs = csc_matrix(diags(weights, 0) * np.asmatrix(values).T)
    return np.asarray(spsolve(system, rhs)).reshape(-1)


def zhang_baseline(values, strength=100.0, repetitions=15):
    original = np.asarray(values, dtype=np.float64)
    weights = np.ones(len(original), dtype=np.float64)
    background = np.zeros_like(original)
    scale = max(abs(original).sum(), np.finfo(float).eps)
    for iteration in range(1, repetitions + 1):
        background = whittaker_smooth(original, weights, strength)
        difference = original - background
        negatives = difference[difference < 0]
        negative_sum = abs(negatives.sum())
        if not len(negatives) or negative_sum <= 0.001 * scale:
            break
        weights[difference >= 0] = 0
        weights[difference < 0] = np.exp(
            np.clip(iteration * abs(negatives) / negative_sum, None, 50))
        weights[0] = weights[-1] = np.exp(np.clip(
            iteration * negatives.max() / negative_sum, -50, 0))
    return background


def _polynomial_fit(values, keep, degree):
    """Fit on a normalized abscissa to avoid an ill-conditioned Vandermonde."""
    values = np.asarray(values, dtype=np.float64)
    x = np.linspace(-1.0, 1.0, len(values))
    degree = min(int(degree), max(1, int(np.count_nonzero(keep)) - 1))
    coefficients = np.polynomial.polynomial.polyfit(
        x[keep], values[keep], degree)
    return np.polynomial.polynomial.polyval(x, coefficients)


def modpoly_baseline(values, degree=2, repetitions=100, gradient=0.001):
    """Modified polynomial fluorescence baseline (Lieber et al., 2003)."""
    original = np.asarray(values, dtype=np.float64)
    work = original.copy()
    keep = np.ones(len(original), dtype=bool)
    scale = max(np.mean(np.abs(original)), np.finfo(float).eps)
    baseline = np.zeros_like(original)
    for _ in range(repetitions):
        baseline = _polynomial_fit(work, keep, degree)
        updated = np.minimum(original, baseline)
        improvement = np.mean(np.abs(updated - work)) / scale
        work = updated
        if improvement < gradient:
            break
    return baseline


def imodpoly_baseline(values, degree=2, repetitions=100, gradient=0.001):
    """Noise-robust improved ModPoly baseline (Zhao et al., 2007)."""
    original = np.asarray(values, dtype=np.float64)
    keep = np.ones(len(original), dtype=bool)
    baseline = _polynomial_fit(original, keep, degree)
    previous_deviation = np.std(original - baseline)
    for _ in range(max(1, repetitions - 1)):
        keep = original <= baseline + previous_deviation
        if np.count_nonzero(keep) <= degree:
            break
        baseline = _polynomial_fit(original, keep, degree)
        deviation = np.std((original - baseline)[keep])
        denominator = max(deviation, np.finfo(float).eps)
        if abs(deviation - previous_deviation) / denominator < gradient:
            break
        previous_deviation = deviation
    return baseline


def estimate_baseline(values, args, strength=None, repetitions=None):
    """Return the selected method's estimated background."""
    if args.baseline == "zhang":
        return zhang_baseline(
            values,
            args.baseline_strength if strength is None else strength,
            args.baseline_iterations if repetitions is None else repetitions,
        )
    if args.baseline == "modpoly":
        return modpoly_baseline(
            values, args.baseline_degree,
            args.baseline_iterations if repetitions is None else repetitions,
            args.baseline_gradient,
        )
    if args.baseline == "imodpoly":
        return imodpoly_baseline(
            values, args.baseline_degree,
            args.baseline_iterations if repetitions is None else repetitions,
            args.baseline_gradient,
        )
    return np.zeros_like(values, dtype=np.float64)


def edge_artifact_mask(values, valid, max_width, threshold):
    valid = valid.copy()
    indices = np.flatnonzero(valid)
    removed_left = removed_right = 0
    if len(indices) < max(64, 2 * max_width):
        return valid, removed_left, removed_right
    covered = values[indices]
    robust_range = np.percentile(covered, 99) - np.percentile(covered, 1)
    if robust_range <= 0:
        return valid, removed_left, removed_right
    width = min(max_width, max(4, len(indices) // 12))
    derivative = np.abs(np.diff(covered))
    interior = derivative[width:-width]
    slope_scale = np.median(interior) + 1e-12

    left_reference = np.median(covered[width:2 * width])
    left_excursion = abs(covered[0] - left_reference) / robust_range
    if left_excursion > threshold and derivative[:width].max() > 6 * slope_scale:
        local = derivative[:width]
        stable = np.flatnonzero(local < 3 * slope_scale)
        removed_left = int(stable[0] + 1 if len(stable) else width)
        valid[indices[:removed_left]] = False

    right_reference = np.median(covered[-2 * width:-width])
    right_excursion = abs(covered[-1] - right_reference) / robust_range
    if right_excursion > threshold and derivative[-width:].max() > 6 * slope_scale:
        local = derivative[-width:][::-1]
        stable = np.flatnonzero(local < 3 * slope_scale)
        removed_right = int(stable[0] + 1 if len(stable) else width)
        valid[indices[-removed_right:]] = False
    return valid, removed_left, removed_right


def normalize(values, mask):
    output = np.full(values.shape, np.nan, dtype=np.float32)
    if mask.sum() < 2:
        return output
    low, high = np.percentile(values[mask], (0.5, 99.5))
    if high > low:
        output[mask] = np.clip((values[mask] - low) / (high - low), 0, 1)
    return output


def process_spectrum(x, y, grid, args, *, spikes_already_removed=False):
    if spikes_already_removed:
        y, spike_count = np.asarray(y, dtype=np.float64).copy(), 0
    else:
        y, spike_count = replace_cosmic_spikes(y, args.spike_threshold)
    support = (grid >= x.min()) & (grid <= x.max())
    raw_grid = np.full(grid.shape, np.nan, dtype=np.float64)
    raw_grid[support] = np.interp(grid[support], x, y)
    cleaned = raw_grid.copy()
    indices = np.flatnonzero(support)
    covered = cleaned[indices]
    if len(covered) >= args.sg_window:
        covered = savgol_filter(
            covered, args.sg_window, args.sg_order, mode="interp")
    baseline = np.zeros_like(covered)
    segment_baseline = np.zeros_like(covered)
    if args.baseline != "none" and len(covered) >= 16:
        baseline = estimate_baseline(covered, args)
        covered = covered - baseline
        # A global fit can under-correct a slowly varying detector/background
        # component in the high-wavenumber tail.  Re-fit only that tail after
        # the global subtraction, then splice it back at the same grid points.
        segment = np.arange(len(covered))
        segment_mask = grid[indices] >= args.segment_baseline_start
        if args.segment_baseline_start >= 0 and segment_mask.sum() >= 16:
            segment_values = covered[segment_mask]
            segment_baseline[segment_mask] = estimate_baseline(
                segment_values,
                args,
                strength=args.segment_baseline_strength,
                repetitions=args.segment_baseline_iterations,
            )
            covered[segment_mask] = segment_values - segment_baseline[segment_mask]
    # Smooth once more after subtraction to suppress small high-frequency
    # oscillations introduced by the fitted baseline.  Restrict this pass to
    # the trusted detector range so the discarded right-edge artifact cannot
    # leak back into valid bins through the SG window.
    post_sg_mask = np.ones(len(covered), dtype=bool)
    if args.detector_cutoff >= 0:
        post_sg_mask = grid[indices] <= args.detector_cutoff
    if (args.post_sg_window > 0
            and np.count_nonzero(post_sg_mask) >= args.post_sg_window):
        covered[post_sg_mask] = savgol_filter(
            covered[post_sg_mask], args.post_sg_window,
            args.post_sg_order, mode="interp")
    covered = np.clip(covered, 0, None)
    cleaned[indices] = covered
    mask, trim_left, trim_right = edge_artifact_mask(
        cleaned, support, args.edge_window, args.edge_threshold)
    detector_bins_removed = 0
    if args.detector_cutoff >= 0:
        detector_invalid = support & (grid > args.detector_cutoff)
        detector_bins_removed = int(np.count_nonzero(mask & detector_invalid))
        mask[detector_invalid] = False
    spectrum = normalize(cleaned, mask)
    baseline_fraction = float(
        np.sum(np.abs(baseline)) /
        max(np.sum(np.abs(raw_grid[support])), np.finfo(float).eps))
    segment_baseline_fraction = float(
        np.sum(np.abs(segment_baseline)) /
        max(np.sum(np.abs(raw_grid[support])), np.finfo(float).eps))
    values = spectrum[mask]
    peak_count = int(len(find_peaks(
        values, prominence=0.05, distance=3)[0])) if len(values) else 0
    coverage = float(mask.mean())
    nonzero_fraction = float(np.mean(values > 0.01)) if len(values) else 0.0
    signal_amplitude, noise_sigma, snr_db = robust_snr(values)
    snr_pass = bool(
        args.min_snr_db < 0
        or (np.isfinite(snr_db) and snr_db >= args.min_snr_db))
    signal_pass = bool(
        coverage >= args.min_coverage and peak_count >= args.min_peaks
        and nonzero_fraction >= 0.01 and np.nanmax(values, initial=0) > 0
        and snr_pass)
    qc = {
        "native_min_cm1": float(x.min()),
        "native_max_cm1": float(x.max()),
        "native_points": int(len(x)),
        "native_interval_cm1": float(np.median(np.diff(x))),
        "coverage": coverage,
        "peak_count": peak_count,
        "nonzero_fraction": nonzero_fraction,
        "signal_amplitude": signal_amplitude,
        "noise_sigma": noise_sigma,
        "snr_db": snr_db,
        "snr_pass": snr_pass,
        "cosmic_spikes_replaced": spike_count,
        "edge_bins_removed_left": trim_left,
        "edge_bins_removed_right": trim_right,
        "detector_cutoff_cm1": (float(args.detector_cutoff)
                                 if args.detector_cutoff >= 0 else np.nan),
        "detector_bins_removed": detector_bins_removed,
        "baseline_fraction": baseline_fraction,
        "segment_baseline_fraction": segment_baseline_fraction,
        "signal_pass": signal_pass,
    }
    return spectrum, mask, raw_grid.astype(np.float32), qc


def replicate_cosines(spectra, masks, sequences):
    """Median pairwise cosine for repeated measurements of each sequence."""
    result = np.full(len(spectra), np.nan, dtype=np.float64)
    sequences = np.asarray(sequences, dtype=object)
    for sequence in sorted(set(value for value in sequences if value)):
        group = np.flatnonzero(sequences == sequence)
        if len(group) < 2:
            continue
        pair_values = []
        for position, left in enumerate(group[:-1]):
            for right in group[position + 1:]:
                valid = masks[left] & masks[right]
                if valid.sum() < 2:
                    continue
                first = np.nan_to_num(spectra[left, valid], nan=0.0)
                second = np.nan_to_num(spectra[right, valid], nan=0.0)
                denominator = np.linalg.norm(first) * np.linalg.norm(second)
                if denominator > 0:
                    pair_values.append(float(np.dot(first, second) / denominator))
        if pair_values:
            result[group] = float(np.median(pair_values))
    return result


def main():
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(args.grid_min, args.grid_max, args.grid_points)

    records, qc_rows = [], []
    spectra, masks, raw_spectra = [], [], []
    with zipfile.ZipFile(args.input) as archive:
        members = [
            info for info in archive.infolist()
            if decoded_member_name(info).startswith("raw/")
            and decoded_member_name(info).lower().endswith(".txt")
            and not decoded_member_name(info).startswith("__MACOSX/")]
        members.sort(key=decoded_member_name)
        for info in tqdm(members, desc="Peptide Raman spectra", unit="spectrum"):
            member = decoded_member_name(info)
            sample_id, sequence, sample_class, replicate = parse_identity(member)
            try:
                x, y = parse_numeric_text(archive.read(info))
                spectrum, mask, raw_grid, qc = process_spectrum(x, y, grid, args)
                error = ""
            except Exception as exc:
                spectrum = np.full(args.grid_points, np.nan, dtype=np.float32)
                raw_grid = spectrum.copy()
                mask = np.zeros(args.grid_points, dtype=bool)
                qc = {
                    "native_min_cm1": np.nan, "native_max_cm1": np.nan,
                    "native_points": 0, "native_interval_cm1": np.nan,
                    "coverage": 0.0, "peak_count": 0,
                    "nonzero_fraction": 0.0, "cosmic_spikes_replaced": 0,
                    "signal_amplitude": np.nan, "noise_sigma": np.nan,
                    "snr_db": np.nan, "snr_pass": False,
                    "edge_bins_removed_left": 0, "edge_bins_removed_right": 0,
                    "baseline_fraction": np.nan, "signal_pass": False,
                }
                error = f"{type(exc).__name__}: {exc}"
            index = len(records)
            base = {
                "index": index, "sample_id": sample_id,
                "sequence": sequence, "sequence_length": len(sequence),
                "sample_class": sample_class, "replicate_id": replicate,
                "raw_file": member, "modality": "raman",
                "laser_wavelength_nm": args.laser_wavelength,
                "sample_phase": args.sample_phase,
                "preparation": args.preparation,
            }
            records.append({
                **base,
                "snr_db": qc["snr_db"],
                "signal_pass": qc["signal_pass"],
            })
            qc_rows.append({**base, **qc, "error": error})
            spectra.append(spectrum)
            masks.append(mask)
            raw_spectra.append(raw_grid)

    manifest = pd.DataFrame(records)
    qc_report = pd.DataFrame(qc_rows)
    spectra_array = np.stack(spectra)
    masks_array = np.stack(masks)
    replicate_similarity = replicate_cosines(
        spectra_array, masks_array, manifest["sequence"].fillna("").to_numpy())
    qc_report["replicate_cosine_median"] = replicate_similarity
    manifest["replicate_cosine_median"] = replicate_similarity
    review_flags = []
    for row in qc_report.itertuples():
        flags = []
        if row.sample_class == "unresolved":
            flags.append("unresolved_identity")
        if row.baseline_fraction > 0.95:
            flags.append("high_baseline_fraction")
        if row.cosmic_spikes_replaced > 10:
            flags.append("many_cosmic_spikes")
        if not row.snr_pass:
            flags.append("low_snr")
        if row.edge_bins_removed_left + row.edge_bins_removed_right > 16:
            flags.append("large_edge_mask")
        if (np.isfinite(row.replicate_cosine_median)
                and row.replicate_cosine_median < 0.70):
            flags.append("low_replicate_consistency")
        review_flags.append(";".join(flags))
    qc_report["review_flags"] = review_flags
    manifest["review_required"] = np.asarray(review_flags) != ""
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    qc_report.to_csv(args.output_dir / "qc_report.csv", index=False)
    np.savez_compressed(
        args.output_dir / "spectra.npz",
        grid=grid.astype(np.float32),
        spectra=spectra_array, masks=masks_array,
        raw_spectra=np.stack(raw_spectra),
        sample_ids=manifest["sample_id"].to_numpy(dtype=str),
        sequences=manifest["sequence"].fillna("").to_numpy(dtype=str),
    )
    # Retain the complete arrays above for audit, and expose pass-only files
    # that downstream dataset builders can consume without reimplementing QC.
    passed = manifest["signal_pass"].to_numpy(dtype=bool)
    passed_manifest = manifest.loc[passed].copy().reset_index(drop=True)
    passed_manifest["source_index"] = passed_manifest["index"]
    passed_manifest["index"] = np.arange(len(passed_manifest))
    passed_manifest.to_csv(
        args.output_dir / "manifest_pass.csv", index=False)
    np.savez_compressed(
        args.output_dir / "spectra_pass.npz",
        grid=grid.astype(np.float32),
        spectra=spectra_array[passed], masks=masks_array[passed],
        raw_spectra=np.stack(raw_spectra)[passed],
        sample_ids=passed_manifest["sample_id"].to_numpy(dtype=str),
        sequences=passed_manifest["sequence"].fillna("").to_numpy(dtype=str),
    )

    manual_reject_ids = set()
    if args.manual_reject_file is not None:
        manual_qc = pd.read_csv(args.manual_reject_file)
        if "sample_id" not in manual_qc:
            raise ValueError("Manual rejection CSV must contain a sample_id column")
        manual_reject_ids = set(manual_qc["sample_id"].dropna().astype(str))
        unknown_ids = manual_reject_ids - set(manifest["sample_id"].astype(str))
        if unknown_ids:
            raise ValueError(
                "Unknown sample_id values in manual rejection CSV: "
                + ", ".join(sorted(unknown_ids)))

    manifest["manual_reject"] = manifest["sample_id"].isin(manual_reject_ids)
    selected = manifest["signal_pass"] & ~manifest["manual_reject"]
    selection_reason = np.full(len(manifest), "selected", dtype=object)
    selection_reason[~manifest["signal_pass"].to_numpy()] = "automatic_qc"
    selection_reason[manifest["manual_reject"].to_numpy()] = "manual_qc"
    if args.select_best_per_sequence:
        candidates = manifest.loc[selected]
        best_indices = set(candidates.groupby(
            ["sample_class", "sequence"], dropna=False)["snr_db"].idxmax())
        lower_snr = selected & ~manifest.index.isin(best_indices)
        selected &= manifest.index.isin(best_indices)
        selection_reason[lower_snr.to_numpy()] = "lower_snr_replicate"
    manifest["selected"] = selected
    manifest["selection_reason"] = selection_reason

    selected_manifest = manifest.loc[selected].copy().reset_index(drop=True)
    selected_manifest["source_index"] = selected_manifest["index"]
    selected_manifest["index"] = np.arange(len(selected_manifest))
    selected_manifest.to_csv(
        args.output_dir / "manifest_selected.csv", index=False)
    np.savez_compressed(
        args.output_dir / "spectra_selected.npz",
        grid=grid.astype(np.float32),
        spectra=spectra_array[selected], masks=masks_array[selected],
        raw_spectra=np.stack(raw_spectra)[selected],
        sample_ids=selected_manifest["sample_id"].to_numpy(dtype=str),
        sequences=selected_manifest["sequence"].fillna("").to_numpy(dtype=str),
    )
    # Rewrite audit tables with the manual/selection decisions included.
    qc_report = qc_report.merge(
        manifest[["index", "manual_reject", "selected", "selection_reason"]],
        on="index", how="left", validate="one_to_one")
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    qc_report.to_csv(args.output_dir / "qc_report.csv", index=False)
    metadata = {
        "version": VERSION, "input": str(args.input),
        "records": len(manifest),
        "signal_pass": int(manifest["signal_pass"].sum()),
        "signal_pass_rate": float(manifest["signal_pass"].mean()),
        "peptide_records": int((manifest["sample_class"] == "peptide").sum()),
        "peptide_signal_pass": int((
            manifest["signal_pass"]
            & manifest["sample_class"].eq("peptide")).sum()),
        "amino_acid_control_records": int(
            manifest["sample_class"].eq("amino_acid_control").sum()),
        "amino_acid_control_signal_pass": int((
            manifest["signal_pass"]
            & manifest["sample_class"].eq("amino_acid_control")).sum()),
        "selected_records": int(manifest["selected"].sum()),
        "selected_peptide_records": int((
            manifest["selected"]
            & manifest["sample_class"].eq("peptide")).sum()),
        "selected_amino_acid_control_records": int((
            manifest["selected"]
            & manifest["sample_class"].eq("amino_acid_control")).sum()),
        "unique_peptide_sequences": int(manifest.loc[
            manifest["sample_class"] == "peptide", "sequence"].nunique()),
        "grid": {"min": args.grid_min, "max": args.grid_max,
                 "points": args.grid_points},
        "preprocessing": {
            "sg_window": args.sg_window, "sg_order": args.sg_order,
            "post_sg_window": args.post_sg_window,
            "post_sg_order": args.post_sg_order,
            "baseline": args.baseline,
            "baseline_strength": args.baseline_strength,
            "baseline_iterations": args.baseline_iterations,
            "baseline_degree": args.baseline_degree,
            "baseline_gradient": args.baseline_gradient,
            "segment_baseline_start_cm1": (args.segment_baseline_start
                                            if args.segment_baseline_start >= 0
                                            else None),
            "segment_baseline_strength": args.segment_baseline_strength,
            "segment_baseline_iterations": args.segment_baseline_iterations,
            "spike_threshold_mad": args.spike_threshold,
            "edge_window": args.edge_window,
            "edge_threshold": args.edge_threshold,
            "detector_cutoff_cm1": (args.detector_cutoff
                                     if args.detector_cutoff >= 0 else None),
            "snr_definition": "20log10((P99-P10)/(MAD(diff(low-half))/sqrt(2)))",
            "min_snr_db": args.min_snr_db,
            "manual_reject_file": (str(args.manual_reject_file)
                                     if args.manual_reject_file else None),
            "select_best_per_sequence": args.select_best_per_sequence,
        },
        "experimental_domain": {
            "laser_wavelength_nm": args.laser_wavelength,
            "sample_phase": args.sample_phase,
            "preparation": args.preparation,
        },
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
