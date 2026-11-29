"""Budgeted voxel fusion of points and Gaussian surface observations."""

import numpy as np
import torch
from torch import Tensor


def _voxel_groups(points: Tensor, budget: int) -> tuple[Tensor, Tensor]:
    """Return a Morton permutation and segment lengths covering every input point."""
    lower = points.amin(0).double()
    extent = (points.amax(0).double() - lower).amax()
    if not torch.isfinite(extent):
        raise ValueError('Voxel coordinate range must be finite.')
    if extent == 0:
        return torch.arange(len(points), device=points.device), torch.tensor([len(points)], device=points.device)

    # Interleave 21 coordinate bits into a nonnegative 63-bit spatial key.
    keys = torch.zeros(len(points), dtype=torch.int64, device=points.device)
    for axis in range(3):
        bits = ((points[:, axis].double() - lower[axis]) / extent * (1 << 21)).clamp(0, (1 << 21) - 1).to(torch.int64)
        for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
            bits = (bits | (bits << shift)) & mask
        keys |= bits << axis
    keys, order = keys.sort(stable=True)
    differences = keys[1:] ^ keys[:-1]

    # Find the finest complete level fitting the budget, then spend the remainder on child cells.
    low, high = 0, 22
    while high - low > 1:
        level = (low + high) // 2
        count = int(torch.count_nonzero(differences >> (3 * (21 - level)))) + 1
        if count <= budget:
            low = level
        else:
            high = level
    shift = 3 * (21 - low)
    starts = torch.cat((keys.new_zeros(1), torch.where(differences >> shift)[0] + 1))
    if low < 21 and len(starts) < budget:
        children = torch.cat((keys.new_zeros(1), torch.where(differences >> (shift - 3))[0] + 1))
        parents = torch.searchsorted(starts, children, right=True) - 1
        counts = torch.bincount(parents, minlength=len(starts))
        split = (counts - 1).cumsum(0) <= budget - len(starts)
        starts = children[(children == starts[parents]) | split[parents]]
    lengths = torch.diff(torch.cat((starts, keys.new_tensor([len(points)]))))
    return order, lengths


@torch.no_grad()
def voxel_reduce(points: Tensor, attributes: Tensor, num_samples: int, *, tangents: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor | None]:
    """Average voxel observations; optionally match full 3D Gaussian covariance.

    Tangents are metric world-space axes (N, 2, 3), not normalized image tangents.
    Attributes (N, C), including RGB/opacity, are equally weighted observations.
    Returns centers, mean attributes and optional covariance matrices (M, 3, 3).
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError('Voxel target must be a positive integer.')
    if points.ndim != 2 or points.shape[1] != 3 or not points.is_floating_point() or not torch.isfinite(points).all():
        raise ValueError('Voxel points must be finite floating-point coordinates of shape (N, 3).')
    if attributes.ndim != 2 or len(attributes) != len(points) or attributes.device != points.device or not torch.isfinite(attributes).all():
        raise ValueError('Voxel attributes must be finite, point-aligned and on the same device.')
    if tangents is not None and (tangents.shape != (len(points), 2, 3) or tangents.device != points.device or not torch.isfinite(tangents).all()):
        raise ValueError('Gaussian tangents must be finite metric axes of shape (N, 2, 3) on the point device.')
    dtype = torch.promote_types(points.dtype, torch.float32)
    points, attributes = points.to(dtype), attributes.to(dtype)
    if tangents is not None:
        tangents = tangents.to(dtype)
    if len(points) <= num_samples:
        covariance = None if tangents is None else tangents.transpose(-1, -2) @ tangents
        return points, attributes, covariance
    order, lengths = _voxel_groups(points, num_samples)
    points, attributes = points[order], attributes[order]
    starts = lengths.cumsum(0) - lengths
    # Accumulate local offsets rather than subtracting large world-space second moments.
    origins = points[starts]
    offsets = points - torch.repeat_interleave(origins, lengths, dim=0, output_size=len(points))
    mean = torch.segment_reduce(offsets, 'mean', lengths=lengths)
    centers = origins + mean
    attributes = torch.segment_reduce(attributes, 'mean', lengths=lengths)
    if tangents is None:
        return centers, attributes, None

    tangents = tangents[order]
    offsets -= torch.repeat_interleave(mean, lengths, dim=0, output_size=len(points))
    # Reduce six symmetric components without materializing an N-by-3-by-3 covariance array.
    covariance = points.new_empty((len(lengths), 3, 3))
    for row in range(3):
        for col in range(row, 3):
            moment = offsets[:, row] * offsets[:, col] + (tangents[:, :, row] * tangents[:, :, col]).sum(-1)
            covariance[:, row, col] = covariance[:, col, row] = torch.segment_reduce(moment, 'mean', lengths=lengths)
    return centers, attributes, covariance


def voxel_reduce_numpy(points: np.ndarray, colors: np.ndarray, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Fuse CPU point clouds without duplicating the grouping algorithm."""
    centers, colors, _ = voxel_reduce(torch.from_numpy(points), torch.from_numpy(colors), num_samples)
    return centers.numpy(), colors.numpy()
