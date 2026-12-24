"""Gaussian archive tensors and optimization energy/force pairs for Stage A.

Tensor axes follow the existing QMe14S/pred_spectrum convention. No frequency
scale is applied to training tensors. Printed forces are vectors; archive
field 6 is a gradient and must be negated.
"""

import re
from pathlib import Path

import numpy as np

from utils.g16_vibration import (
    _last_archive, _numbers, _parse_geometry, _parse_properties,
    _unpack_lower_triangle,
)

HARTREE_EV = 27.211386245988
BOHR_ANGSTROM = 0.529177210903
AU_DIPOLE_DEBYE = 2.541746473
PARSER_VERSION = "peptide-stage-a-v2"

ORIENTATION = re.compile(
    r"(Input|Standard) orientation:\s*\n\s*-+\n[^\n]*\n[^\n]*\n"
    r"\s*-+\n(.*?)\n\s*-+", re.S)
SCF = re.compile(r"SCF Done:\s+E\(([^)]+)\)\s*=\s*([-+\d.DEde]+)")
FORCES = re.compile(
    r"Forces \(Hartrees/Bohr\)\s*\n[^\n]*\n\s*-+\n(.*?)\n\s*-+", re.S)


def optimization_frames(text):
    """Pair each force table with its preceding geometry and converged SCF.

Only nosymm jobs are accepted for trajectory extraction so printed vectors
and the most recent input coordinates share a known Cartesian frame.
"""
    if not re.search(r"\bnosymm\b", text, re.I):
        return [], "nosymm absent; trajectory orientation not certified"
    events = sorted(
        [(m.start(), "geometry", m) for m in ORIENTATION.finditer(text)]
        + [(m.start(), "energy", m) for m in SCF.finditer(text)]
        + [(m.start(), "forces", m) for m in FORCES.finditer(text)],
        key=lambda event: event[0],
    )
    geometry, energy, frames = None, None, []
    for _, kind, match in events:
        if kind == "geometry":
            fields = [line.split() for line in match.group(2).strip().splitlines()]
            if not fields or any(len(row) != 6 for row in fields):
                raise ValueError("Malformed Gaussian orientation table")
            geometry = (
                np.array([int(row[1]) for row in fields], dtype=np.int64),
                np.array([[float(v) for v in row[3:]] for row in fields]),
                match.group(1),
            )
            energy = None
        elif kind == "energy":
            energy = float(match.group(2).replace("D", "E"))
        elif geometry is not None and energy is not None:
            z, pos, orientation = geometry
            if orientation != "Input":
                raise ValueError("nosymm trajectory unexpectedly uses Standard orientation")
            fields = [line.split() for line in match.group(1).strip().splitlines()]
            if len(fields) != len(z) or any(len(row) != 5 for row in fields):
                raise ValueError("Force/geometry atom counts differ")
            if not np.array_equal(z, [int(row[1]) for row in fields]):
                raise ValueError("Force/geometry atomic-number order differs")
            force = np.array([[float(v.replace("D", "E")) for v in row[2:]] for row in fields])
            frame = dict(z=z.copy(), pos=pos.copy(), energy_total_eV=energy * HARTREE_EV,
                         force=force * HARTREE_EV / BOHR_ANGSTROM)
            if not frames or not np.allclose(frame["pos"], frames[-1]["pos"], atol=1e-7, rtol=0):
                frames.append(frame)
            else:
                # A following frequency job may recompute forces at the same
                # coordinates with tighter SCF convergence. Keep its last table.
                frames[-1] = frame
    return frames, None


def parse_stage_a_log(path, max_frames=16):
    """Extract one terminal tensor record and a bounded optimization trace."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if "Normal termination of Gaussian" not in text[-2000:]:
        raise ValueError("Last Gaussian job did not terminate normally")
    fields = _last_archive(text)
    z, pos = _parse_geometry(fields[3])
    props = _parse_properties(fields[4])
    if len(fields) < 7 or any(key not in props for key in ("HF", "DipoleDeriv", "PolarDeriv", "NImag")):
        raise ValueError("Incomplete frequency archive")
    if int(props["NImag"][0]) != 0:
        raise ValueError(f"Imaginary modes: {int(props['NImag'][0])}")
    charge, multiplicity = fields[3].split("\\", 1)[0].split(",")
    if int(charge) != 0 or int(multiplicity) != 1:
        raise ValueError(f"Unsupported charge/multiplicity: {charge},{multiplicity}")
    n = len(z)
    hessian = _unpack_lower_triangle(_numbers(fields[5]), 3 * n)
    gradient = _numbers(fields[6]).reshape(n, 3)
    polar_raw = props["PolarDeriv"].reshape(n, 3, 6)
    depolar = np.zeros((n, 3, 3, 3))
    # Gaussian symmetric polar components: xx,xy,yy,xz,yz,zz.
    for i, (row, col) in enumerate(((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2))):
        depolar[:, :, row, col] = depolar[:, :, col, row] = polar_raw[:, :, i] * 1.8897
    final = dict(
        z=z, pos=pos, hessian=hessian * HARTREE_EV / BOHR_ANGSTROM**2,
        energy_total_eV=float(props["HF"][0]) * HARTREE_EV,
        force=-gradient * HARTREE_EV / BOHR_ANGSTROM,
        dedipole=props["DipoleDeriv"].reshape(n, 3, 3) * 4.8032,
        depolar=depolar,
    )
    if "Dipole" in props:
        final["dipole"] = props["Dipole"].reshape(1, 3) * AU_DIPOLE_DEBYE
    for key, value in final.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key}")
    frames, trajectory_note = optimization_frames(text)
    if frames:
        # Catch a different energy convention or mismatched final geometry.
        last = frames[-1]
        if not np.array_equal(last["z"], z) or not np.allclose(last["pos"], pos, atol=2e-5, rtol=0):
            raise ValueError("Last force-table geometry differs from frequency archive")
        if abs(last["energy_total_eV"] - final["energy_total_eV"]) > 1e-3:
            raise ValueError("SCF/archive energies differ; energy convention needs inspection")
        if not np.allclose(last["force"], final["force"], atol=1e-5, rtol=0):
            raise ValueError("Printed force differs from negative archive gradient")
        selected = np.unique(np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int))
        frames = [frames[i] for i in selected]
    else:
        frames = [{key: final[key] for key in ("z", "pos", "energy_total_eV", "force")}]
    return dict(final=final, frames=frames, trajectory_note=trajectory_note,
                theory=fields[0].split("\\")[3:6], route=fields[1],
                trajectory_frames=len(frames))
