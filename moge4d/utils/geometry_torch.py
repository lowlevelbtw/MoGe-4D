from typing import *
import math
from collections import namedtuple
import functools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import torch.types
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d

from .geometry_numpy import _solve_camera_shift_focal, _solve_camera_shift_with_known_focal, _solve_camera_shifts_shared_focal


def weighted_mean(x: torch.Tensor, w: torch.Tensor = None, dim: Union[int, torch.Size] = None, keepdim: bool = False, eps: float = 1e-7) -> torch.Tensor:
    if w is None:
        return x.mean(dim=dim, keepdim=keepdim)
    else:
        w = w.to(x.dtype)
        return (x * w).sum(dim=dim, keepdim=keepdim) / w.sum(dim=dim, keepdim=keepdim).clamp_min(eps)


def harmonic_mean(x: torch.Tensor, w: torch.Tensor = None, dim: Union[int, torch.Size] = None, keepdim: bool = False, eps: float = 1e-7) -> torch.Tensor:
    if w is None:
        return x.add(eps).reciprocal().mean(dim=dim, keepdim=keepdim).reciprocal()
    else:
        w = w.to(x.dtype)
        return weighted_mean(x.add(eps).reciprocal(), w, dim=dim, keepdim=keepdim, eps=eps).add(eps).reciprocal()


def geometric_mean(x: torch.Tensor, w: torch.Tensor = None, dim: Union[int, torch.Size] = None, keepdim: bool = False, eps: float = 1e-7) -> torch.Tensor:
    if w is None:
        return x.add(eps).log().mean(dim=dim).exp()
    else:
        w = w.to(x.dtype)
        return weighted_mean(x.add(eps).log(), w, dim=dim, keepdim=keepdim, eps=eps).exp()


def normalized_view_plane_uv(height: int | torch.LongTensor, width: int | torch.LongTensor, aspect_ratio: Union[float, torch.Tensor] = None, dtype: torch.dtype = None, device: torch.device = None) -> torch.Tensor:
    "UV with left-top corner as (-width / diagonal, -height / diagonal) and right-bottom corner as (width / diagonal, height / diagonal)"
    if aspect_ratio is None:
        aspect_ratio = width / height
    
    span_x = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5
    span_y = 1 / (1 + aspect_ratio ** 2) ** 0.5

    u = torch.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=dtype, device=device)
    v = torch.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=dtype, device=device)
    u, v = torch.meshgrid(u, v, indexing='xy')
    uv = torch.stack([u, v], dim=-1)
    return uv


def index_to_normalized_view_plane_uv(
    indices: Tensor,
    size: tuple[int, int],
    aspect_ratio: float | Tensor | None = None,
) -> Tensor:
    """Convert flattened pixel indices to normalized view-plane UV coordinates."""
    height, width = size
    if aspect_ratio is None:
        aspect_ratio = width / height

    aspect_ratio = torch.as_tensor(
        aspect_ratio, dtype=torch.float32, device=indices.device
    )
    while aspect_ratio.ndim < indices.ndim:
        aspect_ratio = aspect_ratio.unsqueeze(-1)
    inverse_diagonal_factor = (1 + aspect_ratio ** 2) ** -0.5
    span_x = aspect_ratio * inverse_diagonal_factor
    span_y = inverse_diagonal_factor
    pixel_x = indices.remainder(width).to(torch.float32)
    pixel_y = torch.div(indices, width, rounding_mode='floor').to(torch.float32)
    u = pixel_x * (2 * span_x / width) + span_x * (1 - width) / width
    v = pixel_y * (2 * span_y / height) + span_y * (1 - height) / height
    return torch.stack((u, v), dim=-1)


def grid_2d(size: Union[Tuple[torch.LongTensor, torch.LongTensor], Tuple[int, int]], affine: torch.Tensor = None, align_corners: bool = False, dtype: torch.dtype = None, device: torch.device = None) -> torch.Tensor:
    """
    2D grid with left-top corner as (-1, -1) and right-bottom corner as (1, 1). Deforms the grid by affine transformation if affine is provided.
    
    NOTE: Compatible with ONNX.
    - `size`: Tuple[int, int] of (height, width) of the grid.
    - `affine`: Optional torch.Tensor of shape (..., 2, 3) or (..., 3, 3) representing the affine transformation matrix. If None, the grid is not transformed.
    """
    if affine is not None:
        dtype = affine.dtype
        device = affine.device
    if dtype is None:
        dtype = torch.float32
    
    height, width = size

    x, y = torch.meshgrid(
        torch.arange(width, dtype=dtype, device=device),
        torch.arange(height, dtype=dtype, device=device),
        indexing='xy'
    )
    
    if align_corners:
        x, y = x / (width - 1) * 2 - 1, y / (height - 1) * 2 - 1
    else:
        x, y = (x + 0.5) / width * 2 - 1, (y + 0.5) / height * 2 - 1
    
    grid = torch.stack((x, y), dim=-1)
    grid = grid @ affine[..., None, :2, :2].swapaxes(-2, -1) + affine[..., None, None, :2, 2]
    return grid


def gaussian_blur_2d(input: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    kernel = torch.exp(-(torch.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1, dtype=input.dtype, device=input.device) ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    kernel = (kernel[:, None] * kernel[None, :]).reshape(1, 1, kernel_size, kernel_size)
    input = F.pad(input, (kernel_size // 2, kernel_size // 2, kernel_size // 2, kernel_size // 2), mode='replicate')
    input = F.conv2d(input, kernel, groups=input.shape[1])
    return input


def point_map_edge(point_map: Tensor, rtol: Optional[float] = None, ltol: Optional[float] = None, kernel_size: int = 3, mask: Optional[Tensor] = None) -> Tensor:
    """Detect channel-last point-map edges using relative 3D extent and Laplacian thresholds."""
    if point_map.shape[-1] != 3:
        raise ValueError(f'point_map must have shape (..., H, W, 3), got {point_map.shape}')
    if rtol is None and ltol is None:
        return torch.zeros(point_map.shape[:-1], dtype=torch.bool, device=point_map.device)
    if mask is not None:
        point_map = torch.where(mask[..., None], point_map, torch.nan)

    height, width = point_map.shape[-3:-1]
    points = point_map.reshape(-1, height, width, 3).permute(0, 3, 1, 2)
    valid = ~torch.isnan(points)
    point_distance = torch.linalg.vector_norm(points, dim=1)
    denominator = torch.where(point_distance > 0, point_distance, 1)
    edge = torch.zeros_like(point_distance, dtype=torch.bool)
    padding = kernel_size // 2

    # Ignore NaNs in local extrema; max pooling supplies neutral values outside the image.
    if rtol is not None:
        bbox_max = F.max_pool2d(points.masked_fill(~valid, -torch.inf), kernel_size, stride=1, padding=padding)
        bbox_min = -F.max_pool2d((-points).masked_fill(~valid, -torch.inf), kernel_size, stride=1, padding=padding)
        relative_diagonal = torch.where(point_distance > 0, torch.linalg.vector_norm(bbox_max - bbox_min, dim=1) / denominator, 0)
        edge |= relative_diagonal > rtol

    # Match NumPy's NaN-excluding mean with replicated values and validity at image borders.
    if ltol is not None:
        padded_points = F.pad(points.masked_fill(~valid, 0), (padding, padding, padding, padding), mode='replicate')
        padded_valid = F.pad(valid.to(points.dtype), (padding, padding, padding, padding), mode='replicate')
        point_mean = F.avg_pool2d(padded_points, kernel_size, stride=1) / F.avg_pool2d(padded_valid, kernel_size, stride=1)
        relative_laplacian = torch.where(point_distance > 0, torch.linalg.vector_norm(points - point_mean, dim=1) / denominator, 0)
        edge |= relative_laplacian > ltol
    return edge.reshape(point_map.shape[:-1])


@torch.no_grad()
def point_map_tangent_edge(point_map: Tensor, tangent_map: Tensor, source_depth: Tensor, *, atol: float, rtol: float) -> Tensor:
    """Cull pixels whose one-sided derivatives disagree with canonical tangents.

    Inputs are (..., H, W, 3), (..., H, W, 2, 3), and (..., H, W).
    Tangents and points share a coordinate frame; depth is from the source self query.
    Compare W*dP/z_source or H*dP/z_source against the endpoint's own tangent.
    Invalid pixels are culled but do not contaminate their valid neighbors.
    """
    if point_map.ndim < 3 or point_map.shape[-1] != 3:
        raise ValueError('point_map must have shape (..., H, W, 3).')
    if tangent_map.shape != (*point_map.shape[:-1], 2, 3) or source_depth.shape != point_map.shape[:-1]:
        raise ValueError('Tangent and source-depth grids must match point_map.')
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError('Tangent edge tolerances must be finite and nonnegative.')
    valid = torch.isfinite(point_map).all(dim=-1) & torch.isfinite(tangent_map).all(dim=(-2, -1)) & torch.isfinite(source_depth) & (source_depth > 0)
    edge = ~valid
    # Reuse each adjacent difference for both endpoints; never average opposing differences.
    for axis, dim in ((0, point_map.ndim - 2), (1, point_map.ndim - 3)):
        size = point_map.shape[dim]
        if size < 2:
            continue
        difference = (point_map.narrow(dim, 1, size - 1) - point_map.narrow(dim, 0, size - 1)) * size
        pair_valid = valid.narrow(dim, 0, size - 1) & valid.narrow(dim, 1, size - 1)
        tangent = tangent_map[..., axis, :]
        for offset in (0, 1):
            depth = source_depth.narrow(dim, offset, size - 1)
            predicted = tangent.narrow(dim, offset, size - 1)
            normalized_difference = difference / torch.where(pair_valid, depth, 1.)[..., None]
            residual = torch.linalg.vector_norm(normalized_difference - predicted, dim=-1)
            tolerance = atol + rtol * torch.linalg.vector_norm(predicted, dim=-1)
            edge.narrow(dim, offset, size - 1).logical_or_(pair_valid & (residual > tolerance))
    return edge


def focal_to_fov(focal: torch.Tensor):
    return 2 * torch.atan(0.5 / focal)


def fov_to_focal(fov: torch.Tensor):
    return 0.5 / torch.tan(fov / 2)


def point_map_to_depth_legacy(points: torch.Tensor):
    height, width = points.shape[-3:-1]
    diagonal = (height ** 2 + width ** 2) ** 0.5
    uv = normalized_view_plane_uv(height, width, dtype=points.dtype, device=points.device)  # (H, W, 2)

    # Solve least squares problem
    b = (uv * points[..., 2:]).flatten(-3, -1)                        # (..., H * W * 2)
    A = torch.stack([points[..., :2], -uv.expand_as(points[..., :2])], dim=-1).flatten(-4, -2)   # (..., H * W * 2, 2)

    M = A.transpose(-2, -1) @ A 
    solution = (torch.inverse(M + 1e-6 * torch.eye(2).to(A)) @ (A.transpose(-2, -1) @ b[..., None])).squeeze(-1)
    focal, shift = solution.unbind(-1)

    depth = points[..., 2] + shift[..., None, None]
    fov_x = torch.atan(width / diagonal / focal) * 2
    fov_y = torch.atan(height / diagonal / focal) * 2
    return depth, fov_x, fov_y, shift


def view_plane_uv_to_focal(uv: torch.Tensor):
    normed_uv = normalized_view_plane_uv(height=uv.shape[-3], width=uv.shape[-2], device=uv.device, dtype=uv.dtype)
    focal = (uv * normed_uv).sum() / uv.square().sum().add(1e-12)
    return focal


_RECOVER_FOCAL_SHIFT_TORCH_BATCH_THRESHOLD = 8
_RECOVER_SHIFT_WITH_KNOWN_FOCAL_TORCH_BATCH_THRESHOLD = 9


def _solve_camera_shift_focal_torch(
    uv: Tensor,
    points: Tensor,
    weight: Tensor,
    ftol: float = 1e-4,
) -> tuple[Tensor, Tensor]:
    """Solve a batch of camera shift/focal problems on CPU with Torch LM."""
    xy, z = points[..., :2], points[..., 2]
    valid = (
        torch.isfinite(uv).all(dim=-1)
        & torch.isfinite(points).all(dim=-1)
        & torch.isfinite(weight)
        & (weight > 0)
    )
    min_z = z.masked_fill(~valid, torch.inf).amin(dim=-1)
    uv = torch.where(valid[..., None], uv, 0)
    xy = torch.where(valid[..., None], xy, 0)
    z = torch.where(valid, z, min_z[:, None])
    weight = torch.where(valid, weight, 0)
    weight = weight * (
        valid.sum(dim=-1, dtype=weight.dtype) / weight.sum(dim=-1)
    )[:, None]
    sqrt_weight = weight.sqrt()
    sample_count = points.shape[-2]
    problem_state_split_sizes = (
        2 * sample_count,
        2 * sample_count,
        sample_count,
        sample_count,
        sample_count,
        1,
    )
    problem_state = torch.cat((
        uv.flatten(1),
        xy.flatten(1),
        z,
        weight,
        sqrt_weight,
        min_z[:, None],
    ), dim=-1)

    def state(sigma: Tensor, indices: Tensor):
        (
            active_uv,
            active_xy,
            active_z,
            active_weight,
            active_sqrt_weight,
            active_min_z,
        ) = problem_state.index_select(0, indices).split(
            problem_state_split_sizes, dim=-1
        )
        active_uv = active_uv.reshape(-1, sample_count, 2)
        active_xy = active_xy.reshape(-1, sample_count, 2)
        active_min_z = active_min_z.squeeze(-1)
        exp_sigma = sigma.exp()
        depth = active_z - active_min_z[:, None] + exp_sigma
        xy_projected = active_xy / depth[..., None]
        weighted_xy_projected = active_weight[..., None] * xy_projected
        numerator = (weighted_xy_projected * active_uv).sum(dim=(-2, -1))
        denominator = (weighted_xy_projected * xy_projected).sum(dim=(-2, -1))
        focal = numerator / denominator
        return (
            active_uv,
            active_weight,
            active_sqrt_weight,
            exp_sigma,
            depth,
            xy_projected,
            weighted_xy_projected,
            numerator,
            denominator,
            focal,
        )

    def residual(sigma: Tensor, indices: Tensor) -> Tensor:
        active_uv, _, active_sqrt_weight, _, _, xy_projected, _, _, _, focal = state(
            sigma, indices
        )
        return (
            active_sqrt_weight[..., None]
            * (focal[:, None, None] * xy_projected - active_uv)
        ).flatten(1)

    def jacobian(sigma: Tensor, indices: Tensor) -> Tensor:
        (
            active_uv,
            active_weight,
            active_sqrt_weight,
            exp_sigma,
            depth,
            xy_projected,
            weighted_xy_projected,
            numerator,
            denominator,
            focal,
        ) = state(sigma, indices)
        xy_projected_derivative = -xy_projected * (exp_sigma / depth)[..., None]
        weighted_xy_projected_derivative = (
            active_weight[..., None] * xy_projected_derivative
        )
        numerator_derivative = (
            weighted_xy_projected_derivative * active_uv
        ).sum(dim=(-2, -1))
        denominator_derivative = (
            2 * weighted_xy_projected * xy_projected_derivative
        ).sum(dim=(-2, -1))
        focal_derivative = (
            numerator_derivative * denominator - numerator * denominator_derivative
        ) / denominator.square()
        return (
            active_sqrt_weight[..., None]
            * (
                focal_derivative[:, None, None] * xy_projected
                + focal[:, None, None] * xy_projected_derivative
            )
        ).reshape(len(indices), -1, 1)

    optim_sigma, _, _, _ = _levenberg_marquardt_least_squares(
        residual,
        torch.zeros((len(points), 1), dtype=points.dtype, device=points.device),
        jacobian_fn=jacobian,
        ftol=ftol,
    )
    uv, xy, z, weight, _, min_z = problem_state.split(
        problem_state_split_sizes, dim=-1
    )
    uv = uv.reshape(-1, sample_count, 2)
    xy = xy.reshape(-1, sample_count, 2)
    min_z = min_z.squeeze(-1)
    optim_shift = -min_z + optim_sigma[:, 0].exp()
    xy_projected = xy / (z + optim_shift[:, None])[..., None]
    weighted_xy_projected = weight[..., None] * xy_projected
    optim_focal = (
        (weighted_xy_projected * uv).sum(dim=(-2, -1))
        / (weighted_xy_projected * xy_projected).sum(dim=(-2, -1))
    )
    return optim_shift, optim_focal


def _solve_camera_shift_with_known_focal_torch(
    uv: Tensor,
    points: Tensor,
    weight: Tensor,
    focal: Tensor,
    ftol: float = 1e-4,
) -> Tensor:
    """Solve a batch of known-focal camera shift problems on CPU with Torch LM."""
    xy, z = points[..., :2], points[..., 2]
    valid = (
        torch.isfinite(uv).all(dim=-1)
        & torch.isfinite(points).all(dim=-1)
        & torch.isfinite(weight)
        & (weight > 0)
    )
    min_z = z.masked_fill(~valid, torch.inf).amin(dim=-1)
    uv = torch.where(valid[..., None], uv, 0)
    xy = torch.where(valid[..., None], xy, 0)
    z = torch.where(valid, z, min_z[:, None])
    weight = torch.where(valid, weight, 0)
    weight = weight * (
        valid.sum(dim=-1, dtype=weight.dtype) / weight.sum(dim=-1)
    )[:, None]
    sqrt_weight = weight.sqrt()

    sample_count = points.shape[-2]
    problem_state_split_sizes = (
        2 * sample_count,
        2 * sample_count,
        sample_count,
        sample_count,
        1,
        1,
    )
    problem_state = torch.cat((
        uv.flatten(1),
        xy.flatten(1),
        z,
        sqrt_weight,
        min_z[:, None],
        focal[:, None],
    ), dim=-1)

    def state(sigma: Tensor, indices: Tensor):
        (
            active_uv,
            active_xy,
            active_z,
            active_sqrt_weight,
            active_min_z,
            active_focal,
        ) = problem_state.index_select(0, indices).split(
            problem_state_split_sizes, dim=-1
        )
        active_uv = active_uv.reshape(-1, sample_count, 2)
        active_xy = active_xy.reshape(-1, sample_count, 2)
        active_min_z = active_min_z.squeeze(-1)
        active_focal = active_focal.squeeze(-1)
        exp_sigma = sigma.exp()
        depth = active_z - active_min_z[:, None] + exp_sigma
        xy_projected = active_xy / depth[..., None]
        return (
            active_uv,
            active_sqrt_weight,
            active_focal,
            exp_sigma,
            depth,
            xy_projected,
        )

    def residual(sigma: Tensor, indices: Tensor) -> Tensor:
        active_uv, active_sqrt_weight, active_focal, _, _, xy_projected = state(
            sigma, indices
        )
        return (
            active_sqrt_weight[..., None]
            * (active_focal[:, None, None] * xy_projected - active_uv)
        ).flatten(1)

    def jacobian(sigma: Tensor, indices: Tensor) -> Tensor:
        _, active_sqrt_weight, active_focal, exp_sigma, depth, xy_projected = state(
            sigma, indices
        )
        xy_projected_derivative = -xy_projected * (exp_sigma / depth)[..., None]
        return (
            active_sqrt_weight[..., None]
            * active_focal[:, None, None]
            * xy_projected_derivative
        ).reshape(len(indices), -1, 1)

    optim_sigma, _, _, _ = _levenberg_marquardt_least_squares(
        residual,
        torch.zeros((len(points), 1), dtype=points.dtype, device=points.device),
        jacobian_fn=jacobian,
        ftol=ftol,
    )
    min_z = problem_state.split(problem_state_split_sizes, dim=-1)[-2].squeeze(-1)
    return -min_z + optim_sigma[:, 0].exp()


def _prepare_focal_solver_input(
    affine_point_map: Tensor,
    mask: Tensor | None,
    downsample_size: tuple[int, int],
    aspect_ratio: float | Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample a tensor batch into fixed-size point/UV/weight solver inputs."""
    shape = affine_point_map.shape
    batch_size = math.prod(shape[:-3]) if shape[:-3] else 1
    height, width = shape[-3:-1]
    sample_count = downsample_size[0] * downsample_size[1]
    device = affine_point_map.device
    if aspect_ratio is None:
        aspect_ratio = width / height
    aspect_ratio = torch.as_tensor(
        aspect_ratio, dtype=torch.float32, device=device
    ).broadcast_to(shape[:-3]).reshape(batch_size)
    if not torch.isfinite(aspect_ratio).all() or not (aspect_ratio > 0).all():
        raise ValueError("aspect_ratio must contain finite positive values")

    if mask is None:
        y = ((torch.arange(downsample_size[0], device=device) + 0.5)
             * height / downsample_size[0]).long().clamp_max(height - 1)
        x = ((torch.arange(downsample_size[1], device=device) + 0.5)
             * width / downsample_size[1]).long().clamp_max(width - 1)
        y, x = torch.meshgrid(y, x, indexing='ij')
        sample_indices = (y * width + x).reshape(1, sample_count).expand(batch_size, -1)
        sampled_weight = torch.ones(
            (batch_size, sample_count), device=device, dtype=torch.float32
        )
    else:
        weights = torch.nan_to_num(
            mask.reshape(batch_size, height, width).float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min_(0)
        sampled_weight, sample_indices = F.adaptive_max_pool2d(
            weights[:, None], downsample_size, return_indices=True
        )
        sampled_weight = sampled_weight[:, 0].reshape(batch_size, sample_count)
        sample_indices = sample_indices[:, 0].reshape(batch_size, sample_count)

    sampled_points = torch.take_along_dim(
        affine_point_map.reshape(batch_size, height * width, 3),
        dim=1,
        indices=sample_indices[..., None],
    )
    sampled_uv = index_to_normalized_view_plane_uv(
        sample_indices,
        (height, width),
        aspect_ratio[:, None],
    )
    return torch.cat((
        sampled_points.float(), sampled_uv, sampled_weight[..., None]
    ), dim=-1), aspect_ratio


def recover_focal_shift(
    affine_point_map: torch.Tensor | list[torch.Tensor],
    mask: torch.Tensor | list[torch.Tensor] | None = None,
    downsample_size: Tuple[int, int] = (16, 16),
    aspect_ratio: float | Tensor | list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """
    Recover normalised focal lengths (``fx``, ``fy``) and the unknown Z shift
    of an affine point map.

    Note that it assumes:
    - the optical center is at the center of the map
    - the map is undistorted
    - the map is isometric in the x and y directions

    ### Parameters:
        - `affine_point_map`: tensor of shape (..., H, W, 3), or a list of tensors
            with independently varying H and W.
    - `downsample_size: Tuple[int, int]` in (height, width), the size of the downsampled map. Downsampling produces approximate solution and is efficient for large maps.
        - `aspect_ratio`: optional original image width / height. Use this when the
            point map is predicted on a grid whose integer shape only approximates it.

    ### Returns:
    - `fx`, `fy`: torch.Tensor of shape (...), normalised focal lengths (image-plane units in ``[0, 1]``).
    - `shift`: torch.Tensor of shape (...), Z-axis shift to translate the point map to camera space.
    """
    is_list_input = isinstance(affine_point_map, list)
    if isinstance(affine_point_map, list):
        # Prepare each mixed-resolution image into the same low-resolution shape.
        point_maps = affine_point_map
        if mask is not None and (not isinstance(mask, list) or len(mask) != len(point_maps)):
            raise ValueError("mask must be a list matching affine_point_map")
        if not point_maps:
            return [], [], []

        device, dtype = point_maps[0].device, point_maps[0].dtype
        if aspect_ratio is None:
            input_aspect_ratios = [None] * len(point_maps)
        else:
            input_aspect_ratios = torch.as_tensor(aspect_ratio).broadcast_to(
                (len(point_maps),)
            ).tolist()
        prepared_inputs = []
        aspect_ratios = []
        for index, point_map in enumerate(point_maps):
            if point_map.ndim != 3 or point_map.shape[-1] != 3:
                raise ValueError("each point map must have shape (H, W, 3)")
            if point_map.device != device or point_map.dtype != dtype:
                raise ValueError("all point maps must have the same device and dtype")
            if mask is not None and mask[index].shape != point_map.shape[:2]:
                raise ValueError(
                    f"mask must have shape {tuple(point_map.shape[:2])}, got {tuple(mask[index].shape)}"
                )
            prepared_input, aspect_ratio = _prepare_focal_solver_input(
                point_map,
                None if mask is None else mask[index],
                downsample_size,
                input_aspect_ratios[index],
            )
            prepared_inputs.append(prepared_input)
            aspect_ratios.append(aspect_ratio)
        solver_input = torch.cat(prepared_inputs, dim=0)
        batch_shape = None
    else:
        # Prepare an arbitrary tensor batch in one vectorized pass.
        if isinstance(mask, list):
            raise ValueError("mask must be a tensor when affine_point_map is a tensor")
        shape = affine_point_map.shape
        if affine_point_map.ndim < 3 or shape[-1] != 3:
            raise ValueError("affine_point_map must have shape (..., H, W, 3)")
        if mask is not None and mask.shape != shape[:-1]:
            raise ValueError(f"mask must have shape {tuple(shape[:-1])}, got {tuple(mask.shape)}")

        batch_shape = shape[:-3]
        batch_size = math.prod(batch_shape) if batch_shape else 1
        if batch_size == 0:
            empty = torch.empty(batch_shape, device=affine_point_map.device, dtype=affine_point_map.dtype)
            return empty, empty.clone(), empty.clone()
        device, dtype = affine_point_map.device, affine_point_map.dtype
        prepared_input, single_aspect_ratio = _prepare_focal_solver_input(
            affine_point_map,
            mask,
            downsample_size,
            aspect_ratio,
        )
        solver_input = prepared_input
        aspect_ratios = [single_aspect_ratio]

    # Transfer all packed low-resolution inputs and aspect ratios to CPU once.
    aspect_ratio = torch.cat(aspect_ratios)
    sample_count = solver_input.shape[1]
    packed_input = torch.cat((solver_input.flatten(1), aspect_ratio[:, None]), dim=-1).detach().cpu()
    solver_input, aspect_ratio = packed_input.split((sample_count * 6, 1), dim=-1)
    solver_input = solver_input.reshape(-1, sample_count, 6)
    aspect_ratio = aspect_ratio.squeeze(-1)
    points, uv, weight = solver_input.split((3, 2, 1), dim=-1)
    weight = weight.squeeze(-1)

    # Use serial SciPy for small batches and batched Torch LM otherwise.
    if len(solver_input) < _RECOVER_FOCAL_SHIFT_TORCH_BATCH_THRESHOLD:
        points_np, uv_np, weight_np = np.split(
            solver_input.numpy(), (3, 5), axis=-1
        )
        solutions = [
            _solve_camera_shift_focal(uv_np[index], points_np[index], weight_np[index])
            for index in range(len(solver_input))
        ]
        optim_shift_values, optim_focal_values = zip(*solutions)
        optim_shift = torch.tensor(optim_shift_values, dtype=solver_input.dtype)
        optim_focal = torch.tensor(optim_focal_values, dtype=solver_input.dtype)
    else:
        optim_shift, optim_focal = _solve_camera_shift_focal_torch(
            uv, points, weight
        )

    # Restore per-image focal components, output dtype/device, and input structure.
    diagonal_factor = (1 + aspect_ratio.square()).sqrt()
    fx = optim_focal / 2 * diagonal_factor / aspect_ratio
    fy = optim_focal / 2 * diagonal_factor
    result = torch.stack((fx, fy, optim_shift), dim=-1).to(device=device, dtype=dtype)
    fx, fy, optim_shift = result.unbind(dim=-1)
    if is_list_input:
        return list(fx.unbind()), list(fy.unbind()), list(optim_shift.unbind())
    assert batch_shape is not None
    return fx.reshape(batch_shape), fy.reshape(batch_shape), optim_shift.reshape(batch_shape)


def recover_shift_with_known_focal(
    affine_point_map: torch.Tensor | list[torch.Tensor],
    focal_x: float | torch.Tensor,
    mask: torch.Tensor | list[torch.Tensor] | None = None,
    downsample_size: Tuple[int, int] = (48, 48),
    aspect_ratio: float | Tensor | list[float] | None = None,
) -> torch.Tensor | list[torch.Tensor]:
    """Recover per-map Z shifts with known normalized horizontal focals.

    ``aspect_ratio`` optionally supplies the authoritative original image width
    / height when the point-map grid has an approximate low-resolution shape.
    """
    is_list_input = isinstance(affine_point_map, list)
    if isinstance(affine_point_map, list):
        # Prepare each mixed-resolution image into the same low-resolution shape.
        point_maps = affine_point_map
        if mask is not None and (not isinstance(mask, list) or len(mask) != len(point_maps)):
            raise ValueError("mask must be a list matching affine_point_map")
        if not point_maps:
            return []

        device, dtype = point_maps[0].device, point_maps[0].dtype
        if aspect_ratio is None:
            input_aspect_ratios = [None] * len(point_maps)
        else:
            input_aspect_ratios = torch.as_tensor(aspect_ratio).broadcast_to(
                (len(point_maps),)
            ).tolist()
        prepared_inputs = []
        aspect_ratios = []
        for index, point_map in enumerate(point_maps):
            if point_map.ndim != 3 or point_map.shape[-1] != 3:
                raise ValueError("each point map must have shape (H, W, 3)")
            if point_map.device != device or point_map.dtype != dtype:
                raise ValueError("all point maps must have the same device and dtype")
            if mask is not None and mask[index].shape != point_map.shape[:2]:
                raise ValueError(
                    f"mask must have shape {tuple(point_map.shape[:2])}, got {tuple(mask[index].shape)}"
                )
            prepared_input, aspect_ratio = _prepare_focal_solver_input(
                point_map,
                None if mask is None else mask[index],
                downsample_size,
                input_aspect_ratios[index],
            )
            prepared_inputs.append(prepared_input)
            aspect_ratios.append(aspect_ratio)
        solver_input = torch.cat(prepared_inputs, dim=0)
        batch_size = len(point_maps)
        focal_batch_shape = (batch_size,)
        batch_shape = None
    else:
        # Prepare an arbitrary tensor batch in one vectorized pass.
        if isinstance(mask, list):
            raise ValueError("mask must be a tensor when affine_point_map is a tensor")
        shape = affine_point_map.shape
        if affine_point_map.ndim < 3 or shape[-1] != 3:
            raise ValueError("affine_point_map must have shape (..., H, W, 3)")
        if mask is not None and mask.shape != shape[:-1]:
            raise ValueError(f"mask must have shape {tuple(shape[:-1])}, got {tuple(mask.shape)}")

        batch_shape = shape[:-3]
        batch_size = math.prod(batch_shape) if batch_shape else 1
        if batch_size == 0:
            return torch.empty(
                batch_shape,
                device=affine_point_map.device,
                dtype=affine_point_map.dtype,
            )
        device, dtype = affine_point_map.device, affine_point_map.dtype
        solver_input, single_aspect_ratio = _prepare_focal_solver_input(
            affine_point_map,
            mask,
            downsample_size,
            aspect_ratio,
        )
        aspect_ratios = [single_aspect_ratio]
        focal_batch_shape = batch_shape

    focal_x = torch.as_tensor(
        focal_x, device=device, dtype=torch.float32
    ).broadcast_to(focal_batch_shape).reshape(-1)
    if not torch.isfinite(focal_x).all() or not (focal_x > 0).all():
        raise ValueError("focal_x must contain finite positive values")

    # Pack focal values with solver inputs and transfer everything to CPU once.
    sample_count = solver_input.shape[1]
    aspect_ratio = torch.cat(aspect_ratios)
    packed_input = torch.cat((
        solver_input.flatten(1), focal_x[:, None], aspect_ratio[:, None]
    ), dim=-1).detach().cpu()
    solver_input, focal_x, aspect_ratio = packed_input.split((sample_count * 6, 1, 1), dim=-1)
    solver_input = solver_input.reshape(batch_size, sample_count, 6)
    focal_x = focal_x.squeeze(-1)
    aspect_ratio = aspect_ratio.squeeze(-1)
    diagonal_factor = (1 + aspect_ratio.square()).sqrt()
    focal_diagonal = focal_x * (2 * aspect_ratio / diagonal_factor)
    points, uv, weight = solver_input.split((3, 2, 1), dim=-1)
    weight = weight.squeeze(-1)

    # Use serial SciPy for small batches and batched Torch LM otherwise.
    if batch_size < _RECOVER_SHIFT_WITH_KNOWN_FOCAL_TORCH_BATCH_THRESHOLD:
        points_np, uv_np, weight_np = np.split(
            solver_input.numpy(), (3, 5), axis=-1
        )
        focal_np = focal_diagonal.numpy()
        shifts = []
        for index in range(batch_size):
            valid = (
                np.isfinite(uv_np[index]).all(axis=-1)
                & np.isfinite(points_np[index]).all(axis=-1)
                & np.isfinite(weight_np[index, :, 0])
                & (weight_np[index, :, 0] > 0)
            )
            shifts.append(_solve_camera_shift_with_known_focal(
                uv_np[index, valid],
                points_np[index, valid],
                float(focal_np[index]),
            ))
        optim_shift = torch.tensor(shifts, dtype=solver_input.dtype)
    else:
        optim_shift = _solve_camera_shift_with_known_focal_torch(
            uv, points, weight, focal_diagonal
        )

    # Restore output dtype/device and input structure.
    optim_shift = optim_shift.to(device=device, dtype=dtype)
    if is_list_input:
        return list(optim_shift.unbind())
    assert batch_shape is not None
    return optim_shift.reshape(batch_shape)


def recover_shared_focal_shifts(
    affine_point_map: torch.Tensor,
    mask: torch.Tensor | None = None,
    downsample_size: Tuple[int, int] = (16, 16),
    initial_focal: torch.Tensor | float | None = None,
    initial_shifts: torch.Tensor | None = None,
    aspect_ratio: float | Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-view variant of :func:`recover_focal_shift` that constrains all M
    views in a clip to share a single focal length while each view keeps its
    own per-frame Z shift.

    Intended for fixed-focal video clips where per-frame focal estimation
    introduces inter-frame inconsistency. Falls back to a CPU sparse LM solve
    via :func:`_solve_camera_shifts_shared_focal`.

    Parameters
    ----------
    affine_point_map : torch.Tensor of shape (M, H, W, 3)
        Stack of M affine point maps that share a single focal.
    mask : torch.Tensor of shape (M, H, W) or None
        Optional per-view validity mask.
    downsample_size : (H', W')
        Nearest-neighbour downsampled resolution used to keep the solve cheap.
    initial_focal : scalar tensor, float, or None
        Optional shared focal initial value in half-diagonal coordinates.
    initial_shifts : tensor of shape (M,) or None
        Optional per-view shift initial values.
    aspect_ratio : scalar tensor, float, or None
        Original image width / height when the point-map grid is approximate.

    Returns
    -------
    fx, fy : torch.Tensor, scalars
        Shared normalised focal lengths (image-plane units in ``[0, 1]``).
    shifts : torch.Tensor of shape (M,)
        Per-view Z shift.
    """
    if affine_point_map.ndim != 4 or affine_point_map.shape[-1] != 3:
        raise ValueError("affine_point_map must have shape (M, H, W, 3)")
    M, height, width, _ = affine_point_map.shape
    if mask is not None and mask.shape != (M, height, width):
        raise ValueError(f"mask must have shape {(M, height, width)}, got {tuple(mask.shape)}")
    device, dtype = affine_point_map.device, affine_point_map.dtype

    # Prepare fixed-size point/UV/weight samples for every view in one pass.
    solver_input, aspect_ratio = _prepare_focal_solver_input(
        affine_point_map,
        mask,
        downsample_size,
        aspect_ratio,
    )
    if not torch.equal(aspect_ratio, aspect_ratio[:1].expand_as(aspect_ratio)):
        raise ValueError("all views must have the same aspect_ratio")
    aspect_ratio = aspect_ratio[0]

    # Pack optional initialization with solver data for a single CPU transfer.
    initial_focal_tensor = torch.as_tensor(
        torch.nan if initial_focal is None else initial_focal,
        device=device,
        dtype=torch.float32,
    )
    if initial_focal_tensor.numel() != 1:
        raise ValueError("initial_focal must be a scalar")
    initial_focal_tensor = initial_focal_tensor.reshape(1)
    if initial_shifts is None:
        initial_shifts_tensor = torch.full(
            (M,), torch.nan, device=device, dtype=torch.float32
        )
    else:
        initial_shifts_tensor = torch.as_tensor(
            initial_shifts, device=device, dtype=torch.float32
        ).reshape(-1)
        if initial_shifts_tensor.shape != (M,):
            raise ValueError(f"initial_shifts must have shape ({M},)")
    packed_input = torch.cat((
        solver_input.flatten(),
        initial_shifts_tensor,
        initial_focal_tensor,
    )).detach().cpu()
    solver_values, initial_shifts_tensor, initial_focal_tensor = packed_input.split((
        solver_input.numel(), M, 1
    ))
    solver_input = solver_values.reshape_as(solver_input)
    points, uv, weight = solver_input.split((3, 2, 1), dim=-1)

    # Keep the sparse SciPy LSMR core; only its fixed-grid inputs are vectorized.
    shifts_np, focal_val = _solve_camera_shifts_shared_focal(
        uv.numpy(),
        points.numpy(),
        weight.squeeze(-1).numpy(),
        initial_focal=float(initial_focal_tensor.item()),
        initial_shifts=initial_shifts_tensor.numpy(),
    )

    diag_factor = (1 + aspect_ratio ** 2) ** 0.5
    fx_val = focal_val / 2 * diag_factor / aspect_ratio
    fy_val = focal_val / 2 * diag_factor
    fx = torch.as_tensor(fx_val, device=device, dtype=dtype)
    fy = torch.as_tensor(fy_val, device=device, dtype=dtype)
    shifts = torch.from_numpy(shifts_np).to(device=device, dtype=dtype)
    return fx, fy, shifts


def recover_focal(ray_map: Tensor, mask: Tensor | List[Tensor] | None = None) -> Tuple[Tensor, Tensor]:
    """Recover normalised focal lengths (``fx``, ``fy``) from a ray map.

    Returns
    -------
    fx, fy : torch.Tensor of shape (...)
        Normalised focal lengths (image-plane units in ``[0, 1]``).
    """
    *batch_shape, height, width, _ = ray_map.shape
    aspect_ratio = width / height
    uv_map = normalized_view_plane_uv(height, width, dtype=ray_map.dtype, device=ray_map.device)  # (H, W, 2)

    xy_proj = ray_map[..., :2] / ray_map[..., 2:]
    if mask is not None:
        optim_focal = (mask[..., None] * xy_proj * uv_map).sum(dim=(-3, -2, -1)) / (mask[..., None] * torch.square(xy_proj)).sum(dim=(-3, -2, -1)).clamp_min(1e-7)
        optim_focal = torch.where(mask.sum(dim=(-2, -1)) > 1, optim_focal, 1.0)
    else:
        optim_focal = (xy_proj * uv_map).sum(dim=(-3, -2, -1)) / torch.square(xy_proj).sum(dim=(-3, -2, -1)).clamp_min(1e-7)

    diag_factor = (1 + aspect_ratio ** 2) ** 0.5
    fx = optim_focal / 2 * diag_factor / aspect_ratio
    fy = optim_focal / 2 * diag_factor
    return fx, fy


def refine_depth_with_normal(depth: torch.Tensor, normal: torch.Tensor, intrinsics: torch.Tensor, iterations: int = 10, damp: float = 1e-3, eps: float = 1e-12, kernel_size: int = 5) -> torch.Tensor:
    device, dtype = depth.device, depth.dtype
    height, width = depth.shape[-2:]
    radius = kernel_size // 2

    duv = torch.stack(torch.meshgrid(torch.linspace(-radius / width, radius / width, kernel_size, device=device, dtype=dtype), torch.linspace(-radius / height, radius / height, kernel_size, device=device, dtype=dtype), indexing='xy'), dim=-1).to(dtype=dtype, device=device)

    log_depth = depth.clamp_min_(eps).log()
    log_depth_diff = utils3d.pt.sliding_window_2d(log_depth, window_size=kernel_size, stride=1, dim=(-2, -1)) - log_depth[..., radius:-radius, radius:-radius, None, None] 
    
    weight = torch.exp(-(log_depth_diff / duv.norm(dim=-1).clamp_min_(eps) / 10).square())
    tot_weight = weight.sum(dim=(-2, -1)).clamp_min_(eps)

    uv = utils3d.pt.uv_map(height=height, width=width, device=device, dtype=dtype)
    K_inv = torch.inverse(intrinsics)

    grad = -(normal[..., None, :2] @ K_inv[..., None, None, :2, :2]).squeeze(-2) \
            / (normal[..., None, 2:] + normal[..., None, :2] @ (K_inv[..., None, None, :2, :2] @ uv[..., :, None] + K_inv[..., None, None, :2, 2:])).squeeze(-2)
    laplacian = (weight * ((utils3d.pt.sliding_window_2d(grad, window_size=kernel_size, stride=1, dim=(-3, -2)) + grad[..., radius:-radius, radius:-radius, :, None, None]) * (duv.permute(2, 0, 1) / 2)).sum(dim=-3)).sum(dim=(-2, -1))
    
    laplacian = laplacian.clamp(-0.1, 0.1)
    log_depth_refine = log_depth.clone()

    for _ in range(iterations):
        log_depth_refine[..., radius:-radius, radius:-radius] = 0.1 * log_depth_refine[..., radius:-radius, radius:-radius] + 0.9 * (damp * log_depth[..., radius:-radius, radius:-radius] - laplacian + (weight * utils3d.pt.sliding_window_2d(log_depth_refine, window_size=kernel_size, stride=1, dim=(-2, -1))).sum(dim=(-2, -1))) / (tot_weight + damp) 

    depth_refine = log_depth_refine.exp()

    return depth_refine


def exponetial_vector_remap(v: torch.Tensor):
    return v * torch.exp(torch.linalg.vector_norm(v, dim=-1, keepdim=True))


def tangent_to_2dgs(v1: Tensor, v2: Tensor, eps: float = 1e-12) -> tuple[Tensor, Tensor]:
    a = (v1 * v1).sum(dim=-1)
    b = (v1 * v2).sum(dim=-1)
    c = (v2 * v2).sum(dim=-1)

    common_sqrt = torch.sqrt(torch.square(a - c) + 4 * torch.square(b))
    lambda1 = (a + c + common_sqrt) / 2
    lambda2 = (a + c - common_sqrt) / 2
    
    scales = torch.sqrt(torch.stack([lambda1, lambda2, torch.zeros_like(lambda1)], dim=-1).clamp_min(eps))

    theta = 0.5 * torch.atan2(2 * b, a - c)
    
    axis1 = v1 * torch.cos(theta)[..., None] + v2 * torch.sin(theta)[..., None]
    normal = torch.cross(v1, v2, dim=-1)
    axis2 = torch.cross(normal, axis1, dim=-1)
    
    R = F.normalize(torch.stack([axis1, axis2, normal], dim=-1), dim=-2)
    
    quats = utils3d.pt.matrix_to_quaternion(R)
    
    return quats, scales


def sigmoid_remap(x: Tensor, center: float = 0.5, steepness: float = 1.0) -> Tensor:
    return torch.sigmoid((torch.logit(x) - torch.logit(torch.as_tensor(center, device=x.device, dtype=x.dtype))) * steepness)


def _optimization_implicit_differentiation(y_opt: Tensor, x: Tensor, fn: Callable[[Tensor, Tensor], Tensor], grad_y: Tensor):
    "Compute the gradients of the implicit function:  dL / dy_opt = (dL / dy_opt) * (dy_opt / dx), where y_opt = argmin_y fn(x, y)"
    

@torch.inference_mode(False)
@torch.no_grad()
def _levenberg_marquardt_least_squares(
    residual_fn: Callable[[Tensor, Tensor], Tensor],
    x0: Tensor,
    jacobian_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    max_iters: int = 30,
    ftol: float = 1e-6,
    gtol: float = 1e-6,
    xtol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Solve independent batched non-linear least-squares problems with LM.

    ``x0`` has shape ``(..., D)``. Both callbacks receive only active parameters
    with shape ``(A, D)`` and their flattened batch indices ``(A,)``. Residuals
    have shape ``(A, R)`` and an optional analytic Jacobian has shape
    ``(A, R, D)``.
    """
    if x0.ndim == 0:
        raise ValueError("x0 must have shape (..., D)")

    batch_shape, parameter_dim = x0.shape[:-1], x0.shape[-1]
    batch_size = math.prod(batch_shape) if batch_shape else 1
    if batch_size == 0:
        raise ValueError("x0 batch dimensions must be non-empty")
    if parameter_dim == 0:
        raise ValueError("x0 parameter dimension must be non-empty")
    initial_x = x0.clone().reshape(batch_size, parameter_dim)
    initial_indices = torch.arange(
        batch_size, dtype=torch.int32, device=initial_x.device
    )
    initial_residual = residual_fn(initial_x, initial_indices)
    if initial_residual.ndim < 2 or initial_residual.shape[0] != batch_size:
        raise ValueError("residual_fn must return shape (A, ...)")
    residual_shape = initial_residual.shape[1:]
    residual_dim = math.prod(residual_shape)
    initial_r = initial_residual.reshape(batch_size, residual_dim)
    initial_f = 0.5 * initial_r.square().sum(dim=-1)
    state_split_sizes = (parameter_dim, residual_dim, 1, 1)
    normal_split_sizes = (parameter_dim ** 2, parameter_dim, 1)
    active_state = torch.cat((
        initial_x,
        initial_r,
        initial_f[:, None],
        torch.full_like(initial_f[:, None], 1e-3),
    ), dim=-1)
    active_meta = torch.stack((
        initial_indices,
        torch.zeros_like(initial_indices),
    ), dim=-1)
    eye = (
        torch.eye(parameter_dim, dtype=initial_x.dtype, device=initial_x.device)
        if parameter_dim > 1 else None
    )

    # Full-size output buffers share the same packed float-state layout.
    result_state = torch.empty_like(active_state)
    result_iterations = torch.empty_like(initial_indices)

    for _ in range(max_iters):
        if active_meta.shape[0] == 0:
            break
        active_meta[:, 1] += 1
        active_indices, _ = active_meta.unbind(-1)
        active_x, active_r, _, _ = active_state.split(state_split_sizes, dim=-1)

        # Evaluate one independent Jacobian per active batch item.
        if jacobian_fn is None:
            def active_residual(parameters: Tensor) -> Tensor:
                return residual_fn(parameters, active_indices).reshape(len(active_indices), -1)
            full_jacobian = torch.autograd.functional.jacobian(
                active_residual,
                active_x,
                strategy='forward-mode',
                vectorize=True,
            )
            diagonal_indices = torch.arange(
                len(active_indices), dtype=torch.int32, device=active_x.device
            )
            J = full_jacobian[diagonal_indices, :, diagonal_indices, :]
        else:
            J = jacobian_fn(active_x, active_indices).reshape(
                len(active_indices), -1, parameter_dim
            )

        J_t = J.mT
        H = J_t @ J
        g = (J_t @ active_r[..., None]).squeeze(-1)

        # Skip gradient-converged problems during step solving; evict once below.
        gradient_converged = g.abs().amax(dim=-1) < gtol
        active_x, active_r, active_f, _ = active_state.split(state_split_sizes, dim=-1)
        active_f = active_f.squeeze(-1)

        # Increase damping independently until each active problem accepts a step.
        pending = torch.nonzero(~gradient_converged).flatten().to(torch.int32)
        previous_f = active_f.clone()
        previous_x_norm = active_x.norm(dim=-1)
        max_diag_H = H.diagonal(dim1=-2, dim2=-1).abs().amax(dim=-1)
        accepted = torch.zeros(
            len(active_indices), dtype=torch.bool, device=active_x.device
        )
        trial_state = torch.cat((
            torch.zeros_like(active_x),
            previous_f[:, None],
        ), dim=-1)
        normal_state = torch.cat((
            H.flatten(1),
            g,
            max_diag_H[:, None],
        ), dim=-1)
        for _ in range(5):
            if pending.numel() == 0:
                break
            pending_state = active_state.index_select(0, pending)
            pending_meta = active_meta.index_select(0, pending)
            pending_normal = normal_state.index_select(0, pending)
            pending_indices, _ = pending_meta.unbind(-1)
            pending_x, _, pending_f, pending_damping = pending_state.split(state_split_sizes, dim=-1)
            pending_H, pending_g, pending_max_diag_H = pending_normal.split(normal_split_sizes, dim=-1)
            pending_f, pending_damping, pending_max_diag_H = pending_f.squeeze(-1), pending_damping.squeeze(-1), pending_max_diag_H.squeeze(-1)
            damping_diagonal = (
                pending_damping * pending_max_diag_H
            ).clamp_min(1e-12)
            if parameter_dim == 1:
                dx = -pending_g / (pending_H + damping_diagonal[:, None])
            else:
                assert eye is not None
                pending_H = pending_H.reshape(-1, parameter_dim, parameter_dim)
                H_lm = pending_H + damping_diagonal[:, None, None] * eye
                dx = torch.linalg.solve(H_lm, -pending_g)
            x_new = pending_x + dx
            r_new = residual_fn(x_new, pending_indices).reshape(len(pending), -1)
            f_new = 0.5 * r_new.square().sum(dim=-1)
            trial_state[pending] = torch.cat((dx, f_new[:, None]), dim=-1)
            predicted_reduction = 0.5 * (
                dx * (pending_damping[:, None] * dx - pending_g)
            ).sum(dim=-1)
            rho = (pending_f - f_new) / predicted_reduction.clamp_min(1e-12)
            step_accepted = rho > 0

            updated_damping = torch.where(
                rho > 0.75,
                pending_damping * 0.2,
                torch.where(step_accepted, pending_damping * 2.0, pending_damping * 10.0),
            )
            candidate_state = torch.cat((
                x_new,
                r_new,
                f_new[:, None],
                updated_damping[:, None],
            ), dim=-1)
            pending_damping.copy_(updated_damping)
            pending_state = torch.where(
                step_accepted[:, None], candidate_state, pending_state
            )
            active_state[pending] = pending_state
            accepted[pending] = step_accepted
            pending = pending.index_select(
                0, torch.nonzero(~step_accepted).flatten()
            )

        # Check the accepted state, or the last rejected trial near a stationary point.
        _, _, active_f, _ = active_state.split(state_split_sizes, dim=-1)
        trial_dx, trial_f = trial_state.split((parameter_dim, 1), dim=-1)
        active_f, trial_f = active_f.squeeze(-1), trial_f.squeeze(-1)
        evaluated_f = torch.where(accepted, active_f, trial_f)
        function_converged = (
            (previous_f - evaluated_f).abs() <= ftol * previous_f
        )
        step_converged = trial_dx.norm(dim=-1) <= xtol * (
            xtol + previous_x_norm
        )
        converged = gradient_converged | function_converged | step_converged

        # Write converged values once, then index each packed structure once.
        converged_slots = torch.nonzero(converged).flatten()
        converged_meta = active_meta.index_select(0, converged_slots)
        converged_indices, converged_iterations = converged_meta.unbind(-1)
        result_state[converged_indices] = active_state.index_select(
            0, converged_slots
        )
        result_iterations[converged_indices] = converged_iterations
        keep_slots = torch.nonzero(~converged).flatten()
        active_state = active_state.index_select(0, keep_slots)
        active_meta = active_meta.index_select(0, keep_slots)

    # Flush problems that reached max_iters without satisfying a tolerance.
    active_indices, active_iterations = active_meta.unbind(-1)
    result_state[active_indices] = active_state
    result_iterations[active_indices] = active_iterations

    result_x, result_r, result_f, _ = result_state.split(state_split_sizes, dim=-1)
    result_f = result_f.squeeze(-1)

    return (
        result_x.reshape(*batch_shape, parameter_dim),
        result_r.reshape(*batch_shape, *residual_shape),
        result_f.reshape(batch_shape),
        result_iterations.reshape(batch_shape),
    )


class _LevenbergMarquardtLeastSquares(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, y: Tensor, fn: Callable[[Tensor, Tensor], Tensor], solve: Callable[[Tensor, Tensor], Tensor]) -> Tensor:
        with torch.no_grad():
            x_opt = solve(y, fn)
        ctx.save_for_backward(x_opt.detach(), y.detach())
        ctx.fn = fn
        return x_opt

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: Tensor):
        x_opt, y = ctx.saved_tensors
        fn = ctx.fn
        return _optimization_implicit_differentiation(x_opt, y, fn, grad_output), None, None


if __name__ == '__main__':
    from .toolbox import timeit
    with torch.no_grad():
        A = torch.randn(10, 5).requires_grad_(True)
        b = torch.randn(10).requires_grad_(True)
        x_lm = _levenberg_marquardt_least_squares(
            lambda x, _: x @ A.mT - b,
            torch.zeros(1, 5),
        )
        x_gt = torch.linalg.lstsq(A, b).solution
        # x_torchmin = least_squares(lambda x: 0.5 * torch.square(A @ x - b).sum(), torch.zeros(5), method='trf')
        print(x_lm)
        print(x_gt)
    # print(x_torchmin)
    # x_torchmin.x.sum().backward()