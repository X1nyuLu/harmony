"""Deterministic molecular graph construction shared by Stage-A inference.

QMe14S stores a directed edge for every ordered atom pair separated by less
than 5 Angstrom. Building a complete graph at inference changes both the
message-passing graph and the off-diagonal Hessian blocks assembled from Hij.
"""

from __future__ import annotations

import torch


def radius_directed_edges(
    positions: torch.Tensor,
    cutoff: float = 5.0,
    batch: torch.Tensor | None = None,
    vectorized_atom_limit: int = 2048,
) -> torch.Tensor:
    """Return QMe14S-style directed radius edges sorted by destination."""
    if positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError(
            f"positions must have shape [N, 3], got {tuple(positions.shape)}")
    if cutoff <= 0:
        raise ValueError(f"cutoff must be positive, got {cutoff}")

    n_atoms = positions.shape[0]
    if batch is None:
        batch = torch.zeros(n_atoms, dtype=torch.long, device=positions.device)
    else:
        batch = batch.to(device=positions.device, dtype=torch.long)
        if batch.ndim != 1 or batch.numel() != n_atoms:
            raise ValueError("batch must contain one graph index per atom")

    # Optimization rebuilds this graph on every force evaluation. For normal
    # molecular batches one global cdist is substantially cheaper than many
    # tiny GPU kernel launches; the graph mask removes cross-molecule pairs.
    if n_atoms <= vectorized_atom_limit:
        distances = torch.cdist(positions, positions)
        same_graph = batch[:, None] == batch[None, :]
        mask = (distances < float(cutoff)) & same_graph & ~torch.eye(
            n_atoms, dtype=torch.bool, device=positions.device)
        destination, source = torch.nonzero(mask, as_tuple=True)
        return torch.stack((source, destination))

    pieces = []
    for graph_id in torch.unique(batch, sorted=True):
        atom_ids = torch.nonzero(batch == graph_id, as_tuple=False).flatten()
        if atom_ids.numel() < 2:
            continue
        local_pos = positions.index_select(0, atom_ids)
        distances = torch.cdist(local_pos, local_pos)
        # Coordinates are [destination, source]. nonzero() traverses rows
        # first, so destinations are monotonically sorted for segment_coo.
        mask = (distances < float(cutoff)) & ~torch.eye(
            atom_ids.numel(), dtype=torch.bool, device=positions.device)
        destination, source = torch.nonzero(mask, as_tuple=True)
        pieces.append(torch.stack((atom_ids[source], atom_ids[destination])))

    if not pieces:
        return torch.empty((2, 0), dtype=torch.long, device=positions.device)
    return torch.cat(pieces, dim=1)
