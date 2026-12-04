"""Trilinear hexahedron orientation constraints."""

import itertools

import torch
from torch import Tensor

from .voxels import NODE_OFFSETS


def shape_gradients(samples: Tensor) -> Tensor:
    """Returns trilinear shape gradients at reference coordinates."""
    offsets = NODE_OFFSETS.unsqueeze(0)
    factors = torch.where(offsets > 0, samples.unsqueeze(1), 1 - samples.unsqueeze(1))
    return (2 * offsets - 1) * factors[..., [1, 2, 0]] * factors[..., [2, 0, 1]]


_SAMPLES = torch.cartesian_prod(*[NODE_OFFSETS.new_tensor([0.0, 0.5, 1.0], dtype=torch.float32)] * 3)
SHAPE_GRADIENTS = shape_gradients(_SAMPLES)
_AXIS_CONVERSION = _SAMPLES.new_tensor([[1, 0, 0], [-0.5, 2, -0.5], [0, 0, 1]])
_CONVERSION = torch.einsum('ai,bj,ck->abcijk', _AXIS_CONVERSION, _AXIS_CONVERSION, _AXIS_CONVERSION).reshape(27, 27)
_LEFT = _SAMPLES.new_tensor([[1, 0, 0], [0.5, 0.5, 0], [0.25, 0.5, 0.25]])
_RIGHT = _SAMPLES.new_tensor([[0.25, 0.5, 0.25], [0, 0.5, 0.5], [0, 0, 1]])
_CORNERS = torch.tensor(list(itertools.product([0, 1], repeat=3)), device=NODE_OFFSETS.device)
_CORNER_INDICES = (_CORNERS * _CORNERS.new_tensor([18, 6, 2])).sum(dim=-1)
_SUBDIVISION = torch.stack([
    torch.einsum('ai,bj,ck->abcijk', first, second, third).reshape(27, 27)
    for first, second, third in itertools.product([_LEFT, _RIGHT], repeat=3)
]).reshape(216, 27)


def _inversion_samples(values: Tensor, margin: float, max_depth: int = 8) -> tuple[Tensor, Tensor]:
    """Finds violating Jacobian samples through adaptive Bernstein bounds."""
    coefficients = values @ _CONVERSION.to(values).T
    voxel_ids = torch.arange(len(values), device=values.device)
    origins = torch.zeros((len(values), 3), dtype=torch.long, device=values.device)
    found = torch.zeros(len(values), dtype=torch.bool, device=values.device)
    witness_ids, witness_points = [], []
    width = 1.0

    for depth in range(max_depth + 1):
        invalid = coefficients[:, _CORNER_INDICES] < margin
        cell_ids, corner_ids = invalid.nonzero(as_tuple=True)
        if len(cell_ids):
            coordinates = origins[cell_ids] + _CORNERS[corner_ids]
            witnesses = torch.cat([voxel_ids[cell_ids, None], coordinates], dim=-1).unique(dim=0)
            witness_ids.append(witnesses[:, 0])
            witness_points.append(witnesses[:, 1:].to(values.dtype) * width)
            found[witnesses[:, 0]] = True

        # Threshold gap permits certification near activation margin.
        uncertain = (coefficients.amin(dim=-1) < margin * 0.5) & ~found[voxel_ids]
        coefficients, voxel_ids, origins = coefficients[uncertain], voxel_ids[uncertain], origins[uncertain]
        if not len(voxel_ids):
            break
        if depth == max_depth:
            raise RuntimeError('Hexahedron orientation bounds did not resolve within subdivision limit')

        coefficients = (coefficients @ _SUBDIVISION.to(values).T).reshape(-1, 27)
        voxel_ids = voxel_ids.repeat_interleave(8)
        origins = (origins[:, None] * 2 + _CORNERS[None]).reshape(-1, 3)
        width *= 0.5

    ids = torch.cat(witness_ids) if witness_ids else voxel_ids
    points = torch.cat(witness_points) if witness_points else values.new_empty((0, 3))
    return ids, points


def inversion_constraints(corners: Tensor, margin: float) -> tuple[Tensor, Tensor, Tensor]:
    """Returns violating Jacobians and their corner gradients."""
    centered = corners - corners.mean(dim=1, keepdim=True)
    jacobians = torch.einsum('vni,snj->vsji', centered, SHAPE_GRADIENTS.to(corners))
    first, second, third = jacobians.unbind(dim=-2)
    values = (first * torch.linalg.cross(second, third)).sum(dim=-1)
    voxel_ids, points = _inversion_samples(values, margin)
    gradients = shape_gradients(points)
    jacobians = gradients.transpose(-1, -2) @ centered[voxel_ids]
    first, second, third = jacobians.unbind(dim=-2)
    cofactors = torch.stack([
        torch.linalg.cross(second, third),
        torch.linalg.cross(third, first),
        torch.linalg.cross(first, second),
    ], dim=1)
    determinants = (first * cofactors[:, 0]).sum(dim=-1)
    return voxel_ids, determinants, gradients @ cofactors
