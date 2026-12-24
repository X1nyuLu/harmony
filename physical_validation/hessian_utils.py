"""Shared Cartesian-Hessian utilities for physical validation.

The important convention is that rigid translations and rotations are removed
by an explicit mass-weighted subspace projection.  Dropping the first five or
six *sorted* eigenvalues is incorrect when a predicted Hessian contains a real
negative-curvature internal mode.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from e3nn.io import CartesianTensor


CM_HZ = 2.99792458e10
EV_JOULE = 1.6021766208e-19
ANGSTROM_M = 1e-10
AMU_KG = 1.660539040e-27
HESSIAN_TO_SI = EV_JOULE / (ANGSTROM_M**2 * AMU_KG)


class Irreps2Cartesian(nn.Module):
    """Convert the repository's rank-2/3 irreps heads to Cartesian tensors."""

    def __init__(self) -> None:
        super().__init__()
        for key, formula in (
            ("l2", "ij"),
            ("l2s", "ij=ji"),
            ("l3", "ijk=ikj"),
            ("l3s", "ijk=jik=ikj"),
        ):
            change = CartesianTensor(formula).reduced_tensor_products().change_of_basis
            self.register_buffer(f"cob_{key}", change)

    def forward(self, values: torch.Tensor, rank: int, symmetric: bool) -> torch.Tensor:
        if rank <= 1:
            return values
        if rank == 2:
            change = self.cob_l2s if symmetric else self.cob_l2
            if symmetric:
                values = torch.cat((values[:, :1], values[:, 4:9]), dim=1)
            return torch.einsum("ni,ijk->njk", values, change)
        if rank == 3:
            change = self.cob_l3s if symmetric else self.cob_l3
            if symmetric:
                values = torch.cat((values[:, :3], values[:, 11:18]), dim=1)
            return torch.einsum("ni,ijkl->njkl", values, change)
        raise ValueError(f"Unsupported Cartesian tensor rank: {rank}")


def as_cartesian(
    values: torch.Tensor,
    converter: Irreps2Cartesian,
    rank: int,
    symmetric: bool,
) -> torch.Tensor:
    """Accept either a gradient model's Cartesian output or direct irreps."""
    expected_tail = (3,) * rank
    if values.ndim >= rank + 1 and tuple(values.shape[-rank:]) == expected_tail:
        return values
    return converter(values, rank=rank, symmetric=symmetric)


def assemble_hessian(
    hi: torch.Tensor,
    hij: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """Assemble H from diagonal blocks and directed off-diagonal edge blocks."""
    n_atoms = hi.shape[0]
    hessian = hi.new_zeros((n_atoms, 3, n_atoms, 3))
    src, dst = edge_index
    hessian[dst, :, src, :] = hij
    diagonal = torch.arange(n_atoms, device=hi.device)
    hessian[diagonal, :, diagonal, :] = hi
    return hessian.reshape(3 * n_atoms, 3 * n_atoms)


def mass_weight_hessian(hessian: torch.Tensor, masses: torch.Tensor) -> torch.Tensor:
    inv_sqrt_mass = masses.rsqrt().repeat_interleave(3)
    return hessian * inv_sqrt_mass[:, None] * inv_sqrt_mass[None, :]


def rigid_body_basis(
    positions: torch.Tensor,
    masses: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return orthonormal rigid and internal bases in mass-weighted coordinates.

    SVD determines the numerical rank, so linear molecules naturally have five
    independent rigid motions and non-linear molecules six.
    """
    dtype = torch.float64
    positions = positions.detach().to(dtype=dtype)
    masses = masses.detach().to(dtype=dtype)
    n_atoms = positions.shape[0]
    if n_atoms == 1:
        eye = torch.eye(3, dtype=dtype, device=positions.device)
        return eye, eye[:, :0], 3

    center = (positions * masses[:, None]).sum(0) / masses.sum()
    centered = positions - center
    sqrt_mass = masses.sqrt()

    columns = []
    axes = torch.eye(3, dtype=dtype, device=positions.device)
    for axis in axes:
        columns.append((sqrt_mass[:, None] * axis).reshape(-1))
    for axis in axes:
        rotation = torch.cross(axis.expand_as(centered), centered, dim=-1)
        columns.append((sqrt_mass[:, None] * rotation).reshape(-1))

    candidate = torch.stack(columns, dim=1)
    u, singular, _ = torch.linalg.svd(candidate, full_matrices=True)
    # Coordinates stored by chemistry codes often contain ~1e-8 Å symmetry
    # noise. A purely machine-epsilon rank test would misclassify such a
    # nominally linear molecule as non-linear and remove one mode too many.
    numerical = max(candidate.shape) * torch.finfo(dtype).eps * singular.max()
    physical = singular.max() * 1e-7
    tolerance = torch.maximum(numerical, physical)
    rank = int((singular > tolerance).sum().item())
    return u[:, :rank], u[:, rank:], rank


def internal_eigensystem(
    hessian: torch.Tensor,
    positions: torch.Tensor,
    masses: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """Project out rigid motions and diagonalize only the internal subspace."""
    eigenvalues, frequencies, _, n_rigid, rigid_residual = internal_normal_modes(
        hessian, positions, masses
    )
    return eigenvalues, frequencies, n_rigid, rigid_residual


def detanet_truncated_frequencies(
    hessian: torch.Tensor,
    positions: torch.Tensor,
    masses: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Return the conventional sorted frequency vector after dropping 5/6 modes.

    This intentionally reproduces the *benchmarking* convention rather than
    identifying rigid motions geometrically: the complete mass-weighted
    Hessian is diagonalized, sorted by eigenvalue, and its first five (linear)
    or six (non-linear) entries are removed. Frequencies remain unscaled.

    Signed square roots are used so an unexpected retained negative mode is
    visible instead of becoming NaN. This function must not be used to infer
    whether a structure is a minimum; use :func:`internal_eigensystem` for
    that question.
    """
    hessian = 0.5 * (hessian.detach() + hessian.detach().T)
    weighted = mass_weight_hessian(hessian, masses).to(torch.float64)
    eigenvalues = torch.linalg.eigvalsh(weighted)
    _, _, n_rigid = rigid_body_basis(positions, masses)
    return signed_frequencies(eigenvalues[n_rigid:]), n_rigid


def internal_normal_modes(
    hessian: torch.Tensor,
    positions: torch.Tensor,
    masses: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """Return signed frequencies and Cartesian internal normal coordinates.

    This keeps DetaNet's mass weighting and Cartesian normal-coordinate
    convention, but identifies rigid translations/rotations geometrically
    instead of deleting the first five or six sorted eigenvalues.
    """
    hessian = 0.5 * (hessian.detach() + hessian.detach().T)
    weighted = mass_weight_hessian(hessian, masses).to(torch.float64)
    rigid, internal, n_rigid = rigid_body_basis(positions, masses)
    denominator = torch.linalg.norm(weighted).clamp_min(torch.finfo(weighted.dtype).eps)
    rigid_residual = float(torch.linalg.norm(weighted @ rigid) / denominator)
    if internal.shape[1] == 0:
        empty = weighted.new_empty((0,))
        modes = weighted.new_empty((0, positions.shape[0], 3))
        return empty, empty, modes, n_rigid, rigid_residual
    projected = internal.T @ weighted @ internal
    eigenvalues, internal_vectors = torch.linalg.eigh(
        0.5 * (projected + projected.T)
    )
    weighted_vectors = internal @ internal_vectors
    inv_sqrt_mass = masses.detach().to(torch.float64).rsqrt().repeat_interleave(3)
    modes = (-weighted_vectors.T * inv_sqrt_mass).reshape(
        len(eigenvalues), positions.shape[0], 3
    )
    frequencies = signed_frequencies(eigenvalues)
    return eigenvalues, frequencies, modes, n_rigid, rigid_residual


def signed_frequencies(eigenvalues: torch.Tensor) -> torch.Tensor:
    """Convert mass-weighted Hessian eigenvalues to signed cm^-1 values."""
    frequencies = torch.sign(eigenvalues) * torch.sqrt(eigenvalues.abs() * HESSIAN_TO_SI)
    return frequencies / (2.0 * math.pi * CM_HZ)


def gaussian_vdos(
    frequencies: torch.Tensor,
    grid: torch.Tensor,
    sigma_cm1: float = 20.0,
) -> torch.Tensor:
    """Unit-intensity Gaussian vibrational density of states on a fixed grid."""
    positive = frequencies[frequencies > 0].to(grid.dtype)
    if positive.numel() == 0:
        return torch.zeros_like(grid)
    delta = (grid[:, None] - positive[None, :]) / float(sigma_cm1)
    density = torch.exp(-0.5 * delta.square()).sum(dim=1)
    return density / density.norm().clamp_min(torch.finfo(density.dtype).eps)
