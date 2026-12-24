"""Gaussian 16 frequency-log parsing and normal-mode reconstruction."""

import math
import re
from pathlib import Path

import numpy as np
from rdkit import Chem


HARTREE_J = 4.3597447222071e-18
BOHR_M = 5.29177210903e-11
AMU_KG = 1.66053906660e-27
C_CM_S = 2.99792458e10
FREQUENCY_SCALE = 0.965
_FLOAT = r"[-+]?\d+(?:\.\d*)?(?:[DEde][-+]?\d+)?"


def _numbers(value):
    return np.asarray(
        [float(x.replace("D", "E").replace("d", "e"))
         for x in re.findall(_FLOAT, value)],
        dtype=np.float64,
    )


def _last_archive(text):
    start = text.rfind(r"1\1\GINC")
    if start < 0:
        raise ValueError("Gaussian archive section was not found")
    end = text.find(r"\@", start)
    if end < 0:
        raise ValueError("Gaussian archive terminator was not found")
    archive = "".join(line.strip() for line in text[start:end].splitlines())
    fields = archive.split(r"\\")
    if len(fields) < 6:
        raise ValueError(f"Incomplete Gaussian frequency archive ({len(fields)} fields)")
    return fields


def _parse_geometry(field):
    entries = field.split("\\")
    if not entries or "," not in entries[0]:
        entries = entries[1:]
    atoms, coordinates = [], []
    for entry in entries:
        parts = entry.split(",")
        if len(parts) != 4:
            continue
        symbol = re.sub(r"\(.*\)$", "", parts[0]).strip()
        atom = Chem.Atom(symbol)
        atoms.append(atom.GetAtomicNum())
        coordinates.append([float(x) for x in parts[1:]])
    if not atoms:
        raise ValueError("No atoms found in Gaussian archive geometry")
    return np.asarray(atoms, dtype=np.int64), np.asarray(coordinates, dtype=np.float64)


def _parse_properties(field):
    parsed = {}
    for item in field.split("\\"):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        parsed[key] = _numbers(value)
    return parsed


def _unpack_lower_triangle(values, dimension):
    expected = dimension * (dimension + 1) // 2
    if len(values) != expected:
        raise ValueError(f"Hessian has {len(values)} values; expected {expected}")
    matrix = np.zeros((dimension, dimension), dtype=np.float64)
    rows, cols = np.tril_indices(dimension)
    matrix[rows, cols] = values
    matrix[cols, rows] = values
    return matrix


def _printed_modes(text):
    def collect(label):
        values = []
        for line in re.findall(rf"{label}\s+([^\n\r]+)", text):
            values.extend(_numbers(line).tolist())
        return np.asarray(values, dtype=np.float64)

    frequency = collect(r"Frequencies --")
    ir_intensity = collect(r"IR Inten\s+--")
    raman_activity = collect(r"Raman Activ --")
    if not (len(frequency) and len(frequency) == len(ir_intensity) == len(raman_activity)):
        raise ValueError(
            f"Incomplete printed modes: frequency={len(frequency)}, "
            f"IR={len(ir_intensity)}, Raman={len(raman_activity)}"
        )
    return frequency, ir_intensity, raman_activity


def _printed_mode_displacements(text, atomic_numbers):
    """Parse Gaussian's rounded ``Atom AN X Y Z`` normal-mode tables."""
    lines = text.splitlines()
    frequencies, blocks = [], []
    num_atoms = len(atomic_numbers)
    for index, line in enumerate(lines):
        if "Frequencies --" not in line:
            continue
        block_frequency = _numbers(line.split("--", 1)[1])
        num_modes = len(block_frequency)
        cursor = index + 1
        while cursor < len(lines) and "Atom  AN" not in lines[cursor]:
            if "Frequencies --" in lines[cursor]:
                break
            cursor += 1
        if cursor >= len(lines) or "Atom  AN" not in lines[cursor]:
            continue
        rows = []
        for atom_index in range(num_atoms):
            fields = lines[cursor + 1 + atom_index].split()
            if len(fields) < 2 + 3 * num_modes:
                rows = []
                break
            if int(fields[0]) != atom_index + 1 or int(fields[1]) != int(atomic_numbers[atom_index]):
                raise ValueError("Atom order differs between archive and normal-mode table")
            rows.append([float(value) for value in fields[2:2 + 3 * num_modes]])
        if rows:
            block = np.asarray(rows, dtype=np.float64)
            blocks.append(block.reshape(num_atoms, num_modes, 3).transpose(1, 0, 2))
            frequencies.extend(block_frequency.tolist())
    if not blocks:
        raise ValueError("Gaussian normal-mode displacement tables were not found")
    return np.asarray(frequencies), np.concatenate(blocks, axis=0)


def compare_mode_displacements(reconstructed, gaussian, frequencies, degeneracy_tolerance=5.0):
    """Compare modes with sign- and degenerate-subspace-invariant metrics."""
    if reconstructed.shape != gaussian.shape:
        raise ValueError(
            f"Mode displacement shapes differ: {reconstructed.shape} vs {gaussian.shape}"
        )
    left = reconstructed.reshape(len(reconstructed), -1).astype(np.float64)
    right = gaussian.reshape(len(gaussian), -1).astype(np.float64)
    left /= np.linalg.norm(left, axis=1, keepdims=True).clip(min=1e-15)
    right /= np.linalg.norm(right, axis=1, keepdims=True).clip(min=1e-15)
    vector_overlap = np.abs(np.einsum("ki,ki->k", left, right))

    group_ids = np.zeros(len(frequencies), dtype=np.int64)
    group = 0
    for index in range(1, len(frequencies)):
        if frequencies[index] - frequencies[index - 1] > degeneracy_tolerance:
            group += 1
        group_ids[index] = group
    subspace_overlap = []
    for group_id in range(group + 1):
        members = group_ids == group_id
        left_basis = np.linalg.qr(left[members].T, mode="reduced")[0]
        right_basis = np.linalg.qr(right[members].T, mode="reduced")[0]
        # Singular values are cosines of principal angles between the two
        # mode subspaces; the minimum catches a missing/mismatched direction.
        singular_values = np.linalg.svd(left_basis.T @ right_basis, compute_uv=False)
        subspace_overlap.append(float(singular_values.min()))
    return vector_overlap, group_ids, np.asarray(subspace_overlap, dtype=np.float64)


def _external_basis(atomic_numbers, coordinates):
    periodic_table = Chem.GetPeriodicTable()
    masses = np.asarray(
        [periodic_table.GetAtomicWeight(int(z)) for z in atomic_numbers], dtype=np.float64)
    sqrt_mass = np.sqrt(masses)
    centered = coordinates - np.average(coordinates, axis=0, weights=masses)
    vectors = []
    for axis in np.eye(3):
        vectors.append((sqrt_mass[:, None] * axis).reshape(-1))
    for axis in np.eye(3):
        rotation = np.cross(np.broadcast_to(axis, centered.shape), centered)
        vectors.append((sqrt_mass[:, None] * rotation).reshape(-1))
    candidates = np.stack(vectors, axis=1)
    u, singular_values, _ = np.linalg.svd(candidates, full_matrices=False)
    tolerance = singular_values.max() * max(candidates.shape) * np.finfo(np.float64).eps
    rank = int((singular_values > tolerance).sum())
    if rank not in (5, 6):
        raise ValueError(f"Unexpected translation/rotation rank: {rank}")
    return u[:, :rank], masses


def normal_modes_from_hessian(hessian, atomic_numbers, coordinates, scale=FREQUENCY_SCALE):
    """Mass-weight and diagonalize an archive Hessian.

    The Hessian is expected in Hartree/Bohr² and coordinates in Å. External
    translation/rotation vectors are projected out before diagonalization.
    Returns signed frequencies and sign-canonicalized Cartesian displacement
    vectors. Imaginary modes have negative frequencies.
    """
    external, masses = _external_basis(atomic_numbers, coordinates)
    coordinate_masses = np.repeat(masses, 3)
    inv_sqrt_mass = coordinate_masses ** -0.5
    mass_weighted = hessian * inv_sqrt_mass[:, None] * inv_sqrt_mass[None, :]
    projector = np.eye(len(coordinate_masses)) - external @ external.T
    projected = projector @ mass_weighted @ projector
    projected = 0.5 * (projected + projected.T)
    eigenvalues, eigenvectors = np.linalg.eigh(projected)

    external_indices = np.argsort(np.abs(eigenvalues))[:external.shape[1]]
    keep = np.ones(len(eigenvalues), dtype=bool)
    keep[external_indices] = False
    eigenvalues = eigenvalues[keep]
    eigenvectors = eigenvectors[:, keep]

    conversion = math.sqrt(HARTREE_J / (BOHR_M ** 2 * AMU_KG)) / (2 * math.pi * C_CM_S)
    frequencies_raw = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * conversion
    order = np.argsort(frequencies_raw)
    frequencies_raw = frequencies_raw[order]
    eigenvectors = eigenvectors[:, order]

    # This is the physical normal coordinate used by the chain rule.  Do not
    # Euclidean-normalize it: its mass-dependent magnitude is required for
    # Gaussian-compatible IR and Raman activities.
    physical = -(eigenvectors * inv_sqrt_mass[:, None]).T
    normalized = physical / np.linalg.norm(physical, axis=1, keepdims=True).clip(min=1e-15)
    for index, mode in enumerate(normalized):
        pivot = np.argmax(np.abs(mode))
        if mode[pivot] < 0:
            normalized[index] *= -1
            physical[index] *= -1
    physical = physical.reshape(len(physical), len(atomic_numbers), 3)
    normalized = normalized.reshape(len(normalized), len(atomic_numbers), 3)
    return frequencies_raw * scale, frequencies_raw, physical, normalized, masses


def chain_rule_ir(dipole_derivative, physical_modes):
    """Compute Gaussian-compatible IR intensities in km/mol."""
    projected = (
        physical_modes[..., None] * dipole_derivative[None, :, :, :]
    ).reshape(len(physical_modes), -1, 3).sum(axis=1)
    return np.linalg.norm(projected, axis=-1) ** 2 * 42.2561


def chain_rule_raman(polarizability_derivative_6, physical_modes):
    """Project Cartesian polarizability derivatives to six Raman components."""
    projected = (
        physical_modes[..., None] * polarizability_derivative_6[None, :, :, :]
    ).reshape(len(physical_modes), -1, 6)
    return projected.sum(axis=1)


def get_raman_activity(raman_tensor_6):
    """Return Raman activity in Å⁴/amu from XX,XY,YY,XZ,YZ,ZZ components."""
    xx, xy, yy, xz, yz, zz = raman_tensor_6.T
    alpha = (xx + yy + zz) / 3.0
    gamma_sq = (
        0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
        + 3.0 * (xy ** 2 + xz ** 2 + yz ** 2)
    )
    return (45.0 * alpha ** 2 + 7.0 * gamma_sq) * 0.021958718449


def parse_g16_frequency_log(
    path, frequency_scale=FREQUENCY_SCALE, audit_g16_output=False,
    frequency_tolerance=2.0, subspace_tolerance=0.95,
):
    """Build vibrational properties from the G16 archive tensors.

    The production path depends only on geometry, Hessian, DipoleDeriv and
    PolarDeriv from the archive.  Printed frequency/intensity/displacement
    tables are read only when ``audit_g16_output=True``.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    fields = _last_archive(text)
    atomic_numbers, coordinates = _parse_geometry(fields[3])
    properties = _parse_properties(fields[4])
    dimension = 3 * len(atomic_numbers)
    hessian = _unpack_lower_triangle(_numbers(fields[5]), dimension)
    frequency, frequency_raw, physical_modes, normalized_modes, masses = normal_modes_from_hessian(
        hessian, atomic_numbers, coordinates, scale=frequency_scale)

    if "DipoleDeriv" not in properties or "PolarDeriv" not in properties:
        raise ValueError("Archive must contain both DipoleDeriv and PolarDeriv")
    dipole_raw = properties["DipoleDeriv"].reshape(len(atomic_numbers), 3, 3)
    dipole_derivative = dipole_raw * 4.8032
    polar_raw = properties["PolarDeriv"].reshape(len(atomic_numbers), 3, 6)
    polar_derivative_6 = polar_raw * 1.8897
    polar_derivative = np.zeros((len(atomic_numbers), 3, 3, 3), dtype=np.float64)
    for component, (row, column) in enumerate(
        ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2))
    ):
        polar_derivative[:, :, row, column] = polar_derivative_6[:, :, component]
        polar_derivative[:, :, column, row] = polar_derivative_6[:, :, component]
    ir_intensity = chain_rule_ir(dipole_derivative, physical_modes)
    raman_tensor = chain_rule_raman(polar_derivative_6, physical_modes)
    raman_activity = get_raman_activity(raman_tensor)

    result = {
        "filename": str(path),
        "atomic_numbers": atomic_numbers.astype(np.int32),
        "coordinates": coordinates.astype(np.float32),
        "atomic_masses": masses.astype(np.float32),
        "hessian": hessian.astype(np.float32),
        "mode_id": np.arange(len(frequency), dtype=np.int64),
        "mode_frequency_raw": frequency_raw.astype(np.float32),
        "mode_frequency": frequency.astype(np.float32),
        "mode_displacements": physical_modes.astype(np.float32),
        "mode_displacements_normalized": normalized_modes.astype(np.float32),
        "mode_ir_intensity": np.clip(ir_intensity, 0, None).astype(np.float32),
        "mode_raman_activity": np.clip(raman_activity, 0, None).astype(np.float32),
        "dipole_derivative_raw": dipole_raw.astype(np.float32),
        "dipole_derivative": dipole_derivative.astype(np.float32),
        "polarizability_derivative_raw": polar_raw.astype(np.float32),
        "polarizability_derivative_6": polar_derivative_6.astype(np.float32),
        "polarizability_derivative": polar_derivative.astype(np.float32),
    }
    if audit_g16_output:
        logged_frequency, logged_ir, logged_raman = _printed_modes(text)
        displacement_frequency, gaussian_displacements = _printed_mode_displacements(
            text, atomic_numbers)
        if len(frequency) != len(logged_frequency):
            raise ValueError(
                f"Hessian produced {len(frequency)} modes but Gaussian printed "
                f"{len(logged_frequency)}"
            )
        frequency_rmse = float(np.sqrt(np.mean((frequency_raw - logged_frequency) ** 2)))
        displacement_frequency_rmse = float(
            np.sqrt(np.mean((frequency_raw - displacement_frequency) ** 2)))
        vector_overlap, mode_group_id, group_subspace_overlap = compare_mode_displacements(
            normalized_modes, gaussian_displacements, frequency_raw)
        ir_cosine = float(np.dot(ir_intensity, logged_ir) /
                          max(np.linalg.norm(ir_intensity) * np.linalg.norm(logged_ir), 1e-15))
        raman_cosine = float(np.dot(raman_activity, logged_raman) /
                             max(np.linalg.norm(raman_activity) * np.linalg.norm(logged_raman), 1e-15))
        if frequency_rmse > frequency_tolerance or displacement_frequency_rmse > frequency_tolerance:
            raise ValueError(f"Hessian/G16 frequency RMSE is {frequency_rmse:.3f} cm^-1")
        if group_subspace_overlap.min() < subspace_tolerance:
            raise ValueError(
                f"Hessian/G16 minimum mode-subspace overlap is "
                f"{group_subspace_overlap.min():.4f}"
            )
        if min(ir_cosine, raman_cosine) < 0.99:
            raise ValueError(
                f"Chain-rule/G16 intensity cosine is IR={ir_cosine:.5f}, "
                f"Raman={raman_cosine:.5f}"
            )
        result["g16_audit"] = {
            "frequency_rmse": frequency_rmse,
            "displacement_frequency_rmse": displacement_frequency_rmse,
            "minimum_mode_vector_overlap": float(vector_overlap.min()),
            "minimum_mode_subspace_overlap": float(group_subspace_overlap.min()),
            "ir_cosine": ir_cosine,
            "raman_cosine": raman_cosine,
        }
    return result
