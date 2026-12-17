# Adapted from the MateriaViva CGTNet-XG encoder under CC BY-NC 4.0. See NOTICE.md.
"""Canonical periodic edge geometry shared by every CGTNet variant."""

from __future__ import annotations

from dataclasses import dataclass

import torch


class GeometryError(ValueError):
    """Raised when a batched periodic graph violates the geometry contract."""


@dataclass(frozen=True)
class GeometryOutput:
    edge_index: torch.Tensor
    edge_vec: torch.Tensor
    distance: torch.Tensor
    unit_vec: torch.Tensor
    cell_offsets: torch.Tensor
    edge_batch: torch.Tensor


def edge_geometry(
    frac_coords: torch.Tensor,
    cell: torch.Tensor,
    edge_index: torch.Tensor,
    cell_offsets: torch.Tensor,
    batch: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> GeometryOutput:
    """Reconstruct PBC-correct edge vectors from integer image offsets.

    ``edge_index[0]`` is the periodic neighbor/source and ``edge_index[1]``
    is the center/target.  Lattice vectors are rows, so fractional row vectors
    are multiplied on the left by the corresponding ``(3, 3)`` cell matrix.
    """

    if frac_coords.ndim != 2 or frac_coords.shape[1] != 3:
        raise GeometryError("frac_coords must have shape (N, 3)")
    if cell.ndim != 3 or cell.shape[1:] != (3, 3):
        raise GeometryError("cell must have shape (B, 3, 3)")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise GeometryError("edge_index must have shape (2, E)")
    if cell_offsets.shape != (edge_index.shape[1], 3):
        raise GeometryError("cell_offsets must have shape (E, 3)")
    if batch.ndim != 1 or batch.shape[0] != frac_coords.shape[0]:
        raise GeometryError("batch must have shape (N,)")
    if edge_index.numel() == 0:
        empty_vec = frac_coords.new_zeros((0, 3))
        empty_scalar = frac_coords.new_zeros((0,))
        return GeometryOutput(
            edge_index=edge_index,
            edge_vec=empty_vec,
            distance=empty_scalar,
            unit_vec=empty_vec,
            cell_offsets=cell_offsets,
            edge_batch=batch.new_zeros((0,)),
        )

    source, target = edge_index.long()
    source_batch = batch[source]
    target_batch = batch[target]
    if not torch.equal(source_batch, target_batch):
        raise GeometryError("edge_index contains cross-graph edges")
    if target_batch.min().item() < 0 or target_batch.max().item() >= cell.shape[0]:
        raise GeometryError("batch index is outside the cell tensor")

    offsets = cell_offsets.to(device=frac_coords.device, dtype=frac_coords.dtype)
    edge_frac = frac_coords[source] + offsets - frac_coords[target]
    edge_cell = cell[target_batch].to(dtype=frac_coords.dtype)
    edge_vec = torch.bmm(edge_frac.unsqueeze(1), edge_cell).squeeze(1)
    distance = torch.linalg.vector_norm(edge_vec, dim=-1)
    unit_vec = edge_vec / distance.clamp_min(eps).unsqueeze(-1)
    return GeometryOutput(
        edge_index=edge_index,
        edge_vec=edge_vec,
        distance=distance,
        unit_vec=unit_vec,
        cell_offsets=cell_offsets,
        edge_batch=target_batch,
    )
