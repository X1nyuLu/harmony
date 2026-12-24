"""Two-panel figure: molecule (RDKit 2D, left) + vibrational spectrum (right)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np


def _atoms_to_xyz_arrays(atoms) -> Tuple[np.ndarray, np.ndarray]:
    """ASE Atoms or (Z, positions) → atomic numbers + positions (Å)."""
    if isinstance(atoms, tuple) and len(atoms) == 2:
        Z, pos = atoms
        return np.asarray(Z, dtype=int), np.asarray(pos, dtype=np.float64)
    # ASE Atoms
    return (
        np.asarray(atoms.get_atomic_numbers(), dtype=int),
        np.asarray(atoms.get_positions(), dtype=np.float64),
    )


def mol_from_geometry(
    atomic_numbers: np.ndarray,
    positions: np.ndarray,
    *,
    charge: int = 0,
):
    """Build an RDKit mol from Z + 3D coords (Å); perceive bonds; compute 2D coords."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds
    from rdkit.Geometry import Point3D

    atomic_numbers = np.asarray(atomic_numbers, dtype=int).reshape(-1)
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = len(atomic_numbers)
    if positions.shape[0] != n:
        raise ValueError("atomic_numbers and positions length mismatch")

    def new_unbonded_molecule():
        molecule = Chem.RWMol()
        for z in atomic_numbers:
            molecule.AddAtom(Chem.Atom(int(z)))
        conformer = Chem.Conformer(n)
        for i, p in enumerate(positions):
            conformer.SetAtomPosition(
                i, Point3D(float(p[0]), float(p[1]), float(p[2]))
            )
        molecule.AddConformer(conformer, assignId=True)
        return molecule

    rw = new_unbonded_molecule()

    # Connectivity from 3D distances
    try:
        rdDetermineBonds.DetermineBonds(rw, charge=int(charge))
    except Exception:
        # DetermineBonds can mutate ``rw`` before raising (including adding a
        # partial bond set). Rebuild from atoms instead of appending fallback
        # bonds to that half-mutated molecule.
        rw = new_unbonded_molecule()
        _add_bonds_by_distance(rw, positions)

    mol = rw.GetMol()
    # sanitize softly
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    AllChem.Compute2DCoords(mol)
    return mol


def _add_bonds_by_distance(rw, positions: np.ndarray, scale: float = 1.25):
    """Simple distance-based single bonds if DetermineBonds fails."""
    from rdkit import Chem
    from ase.data import covalent_radii

    n = positions.shape[0]
    for i in range(n):
        zi = rw.GetAtomWithIdx(i).GetAtomicNum()
        ri = covalent_radii[zi] if zi < len(covalent_radii) else 0.8
        for j in range(i + 1, n):
            zj = rw.GetAtomWithIdx(j).GetAtomicNum()
            rj = covalent_radii[zj] if zj < len(covalent_radii) else 0.8
            dij = float(np.linalg.norm(positions[i] - positions[j]))
            if (
                dij < scale * (ri + rj)
                and dij > 0.4
                and rw.GetBondBetweenAtoms(i, j) is None
            ):
                rw.AddBond(i, j, Chem.BondType.SINGLE)


def draw_mol_to_axes(mol, ax, *, size: Tuple[int, int] = (400, 400)):
    """Rasterize RDKit 2D drawing onto a matplotlib Axes."""
    from rdkit.Chem import Draw

    img = Draw.MolToImage(mol, size=size)
    ax.imshow(img)
    ax.set_axis_off()


def plot_molecule_and_spectrum(
    atoms,
    frequencies_cm: np.ndarray,
    intensities: np.ndarray,
    out_path: Union[str, Path],
    *,
    xlim: Sequence[float] = (500, 4000),
    mode: str = "ir",
    title_left: Optional[str] = None,
    title_right: Optional[str] = None,
    dpi: int = 160,
    charge: int = 0,
) -> Path:
    """Save a side-by-side figure (RDKit molecule | spectrum).

    ``atoms`` may be ASE ``Atoms`` or ``(atomic_numbers, positions_Å)``.
    """
    import matplotlib.pyplot as plt
    from rdkit.Chem import rdMolDescriptors

    frequencies_cm = np.asarray(frequencies_cm, dtype=np.float64)
    intensities = np.asarray(intensities, dtype=np.float64)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    Z, pos = _atoms_to_xyz_arrays(atoms)
    mol = mol_from_geometry(Z, pos, charge=charge)
    try:
        formula = rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        formula = "".join(
            f"{sym}{n}" if n > 1 else sym
            for sym, n in sorted(
                # rough formula
                __import__("collections").Counter(
                    __import__("ase").data.chemical_symbols[int(z)] for z in Z
                ).items()
            )
        )

    fig, (ax_mol, ax_spec) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.2),
        gridspec_kw={"width_ratios": [1.0, 1.45], "wspace": 0.22},
    )

    # --- left: RDKit 2D ---
    draw_mol_to_axes(mol, ax_mol, size=(420, 420))
    ax_mol.set_title(title_left or formula, fontsize=12, pad=6)

    # --- right: spectrum ---
    lo, hi = float(xlim[0]), float(xlim[1])
    mask = (frequencies_cm >= lo) & (frequencies_cm <= hi)
    if not np.any(mask):
        mask = np.ones_like(frequencies_cm, dtype=bool)

    x = frequencies_cm[mask]
    y = intensities[mask]
    ax_spec.plot(x, y, color="#1f4e79", lw=1.4)
    ax_spec.fill_between(x, y, color="#1f4e79", alpha=0.12)
    ax_spec.set_xlim(lo, hi)
    ax_spec.set_xlabel(r"Wavenumber $\omega$ / cm$^{-1}$", fontsize=11)
    ax_spec.set_ylabel("Intensity / a.u.", fontsize=11)
    mode_name = "IR" if mode.lower() == "ir" else "Raman"
    ax_spec.set_title(title_right or f"{mode_name} spectrum", fontsize=12, pad=6)
    ax_spec.tick_params(labelsize=9)
    ax_spec.set_ylim(bottom=0)
    ax_spec.spines["top"].set_visible(False)
    ax_spec.spines["right"].set_visible(False)
    ax_spec.grid(True, axis="y", alpha=0.25, lw=0.6)

    if y.size and np.nanmax(y) > 0:
        i = int(np.nanargmax(y))
        ax_spec.axvline(x[i], color="#c0392b", ls="--", lw=0.9, alpha=0.7)
        ax_spec.annotate(
            f"{x[i]:.0f} cm$^{{-1}}$",
            xy=(x[i], y[i]),
            xytext=(8, -12),
            textcoords="offset points",
            fontsize=9,
            color="#c0392b",
        )

    fig.suptitle(f"{formula}  ·  MD-{mode_name}", fontsize=13, y=1.02)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def atoms_from_spk_hdf5(
    hdf5: str,
    *,
    frame: str = "mid",
    length_scale: float = 10.0,
):
    """One frame from SchNetPack HDF5 as ASE Atoms (Å) for geometry input."""
    from ase import Atoms
    from ase.data import chemical_symbols
    from md.export_traj import load_frames_from_hdf5

    pos, Z, _ = load_frames_from_hdf5(
        hdf5, skip_initial=0, stride=1, length_scale=length_scale
    )
    T = pos.shape[0]
    if frame == "mid":
        idx = T // 2
    elif frame == "last":
        idx = T - 1
    elif frame == "first":
        idx = 0
    else:
        idx = max(0, min(T - 1, int(frame)))
    symbols = [chemical_symbols[int(z)] for z in Z]
    return Atoms(symbols=symbols, positions=pos[idx])
