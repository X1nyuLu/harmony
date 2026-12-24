"""Export SchNetPack ``simulation.hdf5`` to ASE trajectory / GIF animation.

SchNetPack stores lengths in **nm** internally; we convert to **Å** (×10) by default
so geometries match ASE/OVITO/VMD conventions.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols


def load_frames_from_hdf5(
    hdf5: Union[str, Path],
    *,
    skip_initial: int = 0,
    stride: int = 1,
    replica_idx: int = 0,
    length_scale: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Load positions (Å) and atomic numbers from an SPK MD HDF5.

    Parameters
    ----------
    length_scale :
        Multiply raw coordinates by this to get Å. Default ``10`` (nm → Å).
        Use ``1.0`` if your file is already in Å.

    Returns
    -------
    positions : (T, N, 3) in Å
    atomic_numbers : (N,)
    meta : dict with energy / forces / dipole if present
    """
    from .hdf5_property import Property

    data = Property(str(hdf5), skip_initial=skip_initial)
    pos = np.asarray(data.properties["_positions"], dtype=np.float64)
    # (T, n_replicas, N, 3)
    if pos.ndim != 4:
        raise ValueError(f"Unexpected positions shape {pos.shape}")
    pos = pos[:, replica_idx] * float(length_scale)

    Z = np.asarray(data.properties["_atomic_numbers"], dtype=int).reshape(-1)

    if stride > 1:
        pos = pos[::stride]

    meta = {"timestep": getattr(data, "time_step", None), "length_scale": length_scale}
    if "energy" in data.properties and data.properties["energy"] is not None:
        E = np.asarray(data.properties["energy"], dtype=np.float64)
        # (T, replicas, ...) → take replica mean/first
        while E.ndim > 1:
            E = E[:, 0] if E.shape[1] == 1 or E.ndim > 2 else E.mean(axis=1)
        if skip_initial:
            E = E  # Property already skipped on load for groups... energy already aligned
        # Property skip_initial already applied when loading
        meta["energy"] = E[::stride] if stride > 1 else E
    if "dipole_moment" in data.properties and data.properties["dipole_moment"] is not None:
        mu = np.asarray(data.properties["dipole_moment"], dtype=np.float64)
        # (T, R, 3) or (T, 1, 3)
        if mu.ndim == 3:
            mu = mu[:, replica_idx]
        meta["dipole"] = mu[::stride] if stride > 1 else mu

    return pos, Z, meta


def frames_to_atoms(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
) -> List[Atoms]:
    """Convert (T,N,3) + Z → list of ASE Atoms."""
    symbols = [chemical_symbols[int(z)] for z in atomic_numbers]
    frames = []
    for i in range(positions.shape[0]):
        frames.append(Atoms(symbols=symbols, positions=positions[i]))
    return frames


def write_extxyz(
    frames: Sequence[Atoms],
    path: Union[str, Path],
    energies: Optional[np.ndarray] = None,
) -> Path:
    from ase.io import write

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if energies is not None:
        for at, e in zip(frames, energies):
            at.info["energy"] = float(e)
    write(str(path), list(frames))
    return path


def write_gif(
    frames: Sequence[Atoms],
    path: Union[str, Path],
    *,
    fps: int = 12,
    rotation: str = "10x,-10y,0z",
    radii: float = 0.8,
    max_frames: int = 300,
) -> Path:
    """Render a simple ball-stick GIF via ASE (+ Pillow writer)."""
    from ase.io.animation import write_animation

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = list(frames)
    # strip calculators / odd info that can break animation backends
    clean = []
    for at in frames:
        a = Atoms(at.get_chemical_symbols(), positions=at.get_positions())
        clean.append(a)
    frames = clean
    if len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames).astype(int)
        frames = [frames[i] for i in idx]
    if len(frames) < 2:
        raise ValueError("Need at least 2 frames for a GIF")

    write_animation(
        str(path),
        frames,
        rotation=rotation,
        radii=radii,
        interval=int(1000 / max(fps, 1)),
    )
    return path


def export_hdf5_trajectory(
    hdf5: Union[str, Path],
    out_dir: Union[str, Path],
    *,
    skip_initial: int = 0,
    stride: int = 50,
    make_gif: bool = True,
    make_extxyz: bool = True,
    fps: int = 12,
    length_scale: float = 10.0,
    gif_max_frames: int = 250,
) -> dict:
    """High-level export: HDF5 → extxyz (+ optional GIF)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pos, Z, meta = load_frames_from_hdf5(
        hdf5,
        skip_initial=skip_initial,
        stride=stride,
        length_scale=length_scale,
    )
    frames = frames_to_atoms(pos, Z)
    energies = meta.get("energy")

    result = {
        "n_frames_export": len(frames),
        "n_atoms": int(Z.shape[0]),
        "stride": stride,
        "skip_initial": skip_initial,
    }

    if make_extxyz:
        xyz_path = out_dir / "trajectory.extxyz"
        write_extxyz(frames, xyz_path, energies=energies)
        result["extxyz"] = str(xyz_path)

    if make_gif:
        gif_path = out_dir / "trajectory.gif"
        try:
            write_gif(
                frames,
                gif_path,
                fps=fps,
                max_frames=gif_max_frames,
            )
            result["gif"] = str(gif_path)
        except Exception as e:
            result["gif_error"] = str(e)

    # also save a lightweight npz in Å for custom plotting
    np.savez_compressed(
        out_dir / "trajectory_A.npz",
        positions=pos.astype(np.float32),
        atomic_numbers=Z,
        energy=energies if energies is not None else np.array([]),
    )
    result["npz"] = str(out_dir / "trajectory_A.npz")
    return result
