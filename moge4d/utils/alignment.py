from typing import *
import math
from collections import namedtuple
from contextlib import nullcontext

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


def scatter_min(size: int, dim: int, index: torch.LongTensor, src: Tensor) -> torch.return_types.min:
    "Scatter the minimum value along the given dimension of `input` into `src` at the indices specified in `index`."
    shape = src.shape[:dim] + (size,) + src.shape[dim + 1:]
    minimum = torch.full(shape, float('inf'), dtype=src.dtype, device=src.device).scatter_reduce(dim=dim, index=index, src=src, reduce='amin', include_self=False)
    minimum_where = torch.where(src == torch.gather(minimum, dim=dim, index=index))
    indices = torch.full(shape, -1, dtype=torch.long, device=src.device)
    indices[(*minimum_where[:dim], index[minimum_where], *minimum_where[dim + 1:])] = minimum_where[dim]
    return torch.return_types.min((minimum, indices))
    

def split_batch_fwd(fn: Callable, chunk_size: int, *args, **kwargs):
    batch_size = next(x for x in (*args, *kwargs.values()) if isinstance(x, Tensor)).shape[0]
    n_chunks = batch_size // chunk_size + (batch_size % chunk_size > 0)
    splited_args = tuple(arg.split(chunk_size, dim=0) if isinstance(arg, Tensor) else [arg] * n_chunks for arg in args)
    splited_kwargs = {k: [v.split(chunk_size, dim=0) if isinstance(v, Tensor) else [v] * n_chunks] for k, v in kwargs.items()}
    results = []
    for i in range(n_chunks):
        chunk_args = tuple(arg[i] for arg in splited_args)
        chunk_kwargs = {k: v[i] for k, v in splited_kwargs.items()}
        results.append(fn(*chunk_args, **chunk_kwargs))

    if isinstance(results[0], tuple):
        return tuple(torch.cat(r, dim=0) for r in zip(*results))
    else:
        return torch.cat(results, dim=0)


def _pad_inf(x_: Tensor):
    return torch.cat([torch.full_like(x_[..., :1], -torch.inf), x_, torch.full_like(x_[..., :1], torch.inf)], dim=-1)


def _pad_cumsum(cumsum: Tensor):
    return torch.cat([torch.zeros_like(cumsum[..., :1]), cumsum, cumsum[..., -1:]], dim=-1)


def _compute_residual(a: Tensor, xyw: Tensor, trunc: float):
    return a.mul(xyw[..., 0]).sub_(xyw[..., 1]).abs_().mul_(xyw[..., 2]).clamp_max_(trunc).sum(dim=-1)


def _nan_fill_div(numerator: Tensor, denominator: Tensor, fill_value: float = None, nan: float = None, posinf: float = None, neginf: float = None) -> Tensor:
    denominator_zero = denominator == 0
    if fill_value is not None:
        numerator = numerator.masked_fill(denominator_zero, fill_value)
        denominator = denominator.masked_fill(denominator_zero, 1)
    else:
        if nan is not None:
            mask = (numerator == 0) & denominator_zero
            numerator = numerator.masked_fill(mask, nan)
            denominator = denominator.masked_fill(mask, 1)
        if posinf is not None:
            mask = (numerator > 0) & denominator_zero
            numerator = numerator.masked_fill(mask, posinf)
            denominator = denominator.masked_fill(mask, 1)
        if neginf is not None:
            mask = (numerator < 0) & denominator_zero
            numerator = numerator.masked_fill(mask, neginf)
            denominator = denominator.masked_fill(mask, 1)
    return numerator / denominator


def robust_weighted_median(x: Tensor, w: Tensor, trunc: Optional[float] = None, eps: float = 1e-7) -> Tuple[Tensor, Tensor]:
    """
    Get the median of `x` weighted by `w`, which is the solution to `min sum_i w_i * |t - x_i|`.
    If `trunc` is given, the objective term is truncated to `min(trunc, w_i * |t - x_i|)`.

    Parameters
    -----
    - `x: Tensor` of shape (..., N)
    - `w: Tensor` of shape (..., N)
    - `trunc: float`: if given, use truncated weighted median
    - `eps: float`: a small value to avoid division by zero

    Returns
    --------
    - `values: Tensor` of shape (...)
    - `indices: Tensor` of shape (...), index of the median in `x`
    """
    x, w = torch.broadcast_tensors(x, w)
    # Reshape to (batch_size, n) for simplicity
    batch_shape = x.shape[:-1]
    batch_size = math.prod(batch_shape)
    x, w = x.reshape(batch_size, -1), w.reshape(batch_size, -1)

    if trunc is None:
        with torch.no_grad():

            sorted_indices = x.argsort(dim=-1)
            Q = torch.take_along_dim(w, sorted_indices, dim=-1).cumsum(dim=-1)
            right_derivatives = 2 * Q - Q[..., -1:]
            zero_point_pos = torch.searchsorted(
                right_derivatives, 
                torch.zeros_like(right_derivatives[..., :1]), 
                side='left'
            ).clamp(0, x.shape[-1] - 1)

            median_indices = torch.take_along_dim(sorted_indices, zero_point_pos, dim=-1).squeeze(-1)
    else:
        with torch.no_grad():
            A = x
            B = (w * x - trunc) / w.clamp_min(eps)
            C = (w * x + trunc) / w.clamp_min(eps)
        
            ABC = torch.stack([A, B, C], dim=0)
            ABC, sorted_indices = ABC.sort(dim=-1)  # Sort A, B, C for searching
            Q_ABC = torch.cat([
                torch.zeros(batch_size, 1, device=x.device, dtype=x.dtype), 
                torch.cumsum(torch.gather(w.expand(3, -1, -1), dim=-1, index=sorted_indices), dim=-1)
            ], dim=-1)
            
            x_expand = x.expand(3, -1, -1).contiguous()
            j_ABC = torch.searchsorted(ABC, x_expand, side='left')
            Q_A_j, Q_B_j, Q_C_j = torch.take_along_dim(Q_ABC, j_ABC, dim=-1).unbind(0)  
            left_derivative = 2 * Q_A_j - Q_B_j - Q_C_j

            j_ABC = torch.searchsorted(ABC, x_expand, side='right')
            Q_A_j, Q_B_j, Q_C_j = torch.take_along_dim(Q_ABC, j_ABC, dim=-1).unbind(0)
            right_derivative = 2 * Q_A_j - Q_B_j - Q_C_j

            # Find extrema
            where_extrema_batch, where_extrema_index = torch.where((left_derivative < 0) & (right_derivative >= 0)) 
            extrema_vars = x[where_extrema_batch, where_extrema_index]
            
            # Calculate objective value at extrema
            MAX_ELEMENTS = 2 ** 24
            SPLIT_SIZE = max(MAX_ELEMENTS // x.shape[-1], 1)
            extrema_losses = torch.cat([
                (extrema_vars_split[:, None] - x[extrema_batch_split]).abs_().mul_(w[extrema_batch_split]).clamp_max_(trunc).sum(dim=-1)
                for extrema_vars_split, extrema_batch_split in zip(extrema_vars.split(SPLIT_SIZE), where_extrema_batch.split(SPLIT_SIZE))
            ])

            # Find minima among corresponding extrema
            minima = utils3d.pt.scatter_argmin(
                torch.zeros(batch_size, dtype=x.dtype, device=x.device), 
                dim=0, 
                index=where_extrema_batch, 
                src=extrema_losses, 
                include_self=False
            )                    # (batch_size,)
            
            # If no extrema found (all derivatives are zero), take the first element as median.
            median_indices = torch.where(
                minima >= 0,
                where_extrema_index[minima.clamp_min(0)],
                0,  
            )
            
    median_values = torch.take_along_dim(x, median_indices[..., None], dim=-1).squeeze(-1)
    median_values, median_indices = median_values.reshape(batch_shape), median_indices.reshape(batch_shape)

    return median_values, median_indices


def segment_robust_weighted_median(x: Tensor, w: Tensor, offsets: Tensor, trunc: Optional[Union[float, Tensor]] = None) -> Tuple[Tensor, Tensor]:
    """
    Get the median of `x` weighted by `w`, which is the solution to `min_t sum_i w_i * |t - x_i|`, within each segment.

    ### Parameters:
    - `x: Tensor` of shape `(..., N)`. Leading dimensions are batch dimensions. Last dimension is flattened segments.
    - `w: Tensor` of shape `(..., N)`
    - `offsets: Tensor` of shape `(M + 1)`, segment offsets applied to the last dimension of `x` and `w`.

    ### Returns:
    - `median_values: Tensor` of shape `(..., M)`, median values for each segment.
    - `median_indices: Tensor` of shape `(..., M)`, indices of the median in `x` for each segment.
    """
    lengths = torch.diff(offsets)

    x, w = torch.broadcast_tensors(x, w)
    batch_shape = x.shape[:-1]
    batch_size = math.prod(batch_shape)
    x, w = x.reshape(batch_size, -1), w.reshape(batch_size, -1)
    num_segs = len(lengths)

    if x.shape[-1] == 0:
        # No points at all: every segment is empty. Return NaN medians (and index 0)
        # without indexing, since index_select into an empty dim triggers a device-side assert.
        median_values = x.new_full((*batch_shape, num_segs), torch.nan)
        median_indices = torch.zeros((*batch_shape, num_segs), dtype=torch.long, device=x.device)
        return median_values, median_indices

    if trunc is None:
        with torch.no_grad():
            x, w = torch.broadcast_tensors(x, w)

            sorted_indices = utils3d.pt.segment_argsort(x, offsets, dim=-1)
            
            # Right derivative of the objective just after each sorted point, within its segment.
            # rd = 2 * cumsum_w - total_w, non-decreasing within a segment.
            Q = utils3d.pt.segment_cumsum(torch.take_along_dim(w, sorted_indices, dim=-1).double(), offsets, dim=-1).float()    # NOTE: Use double to avoid numerical issues
            right_derivatives = 2 * Q - Q.index_select(-1, (offsets[1:] - 1).clamp_min(0)).repeat_interleave(lengths, dim=-1)      # (..., N)

            # Median = first position with rd >= 0 in each segment = segment_start + #(rd < 0).
            # #(rd < 0) < seg_length, unless length is 0. since rd at the last point is the total weight >= 0.
            neg_count = utils3d.pt.segment_sum((right_derivatives < 0).to(torch.int32), offsets, dim=-1)   # (..., M)
            median_pos = (offsets[:-1] + neg_count).clamp_max(x.shape[-1] - 1)  # clamp to avoid indexing empty last segment.
            median_indices = torch.take_along_dim(sorted_indices, median_pos, dim=-1)
    else:
        raise NotImplementedError("Segmented truncated weighted median is not implemented yet.")
    
    median_values = torch.take_along_dim(x, median_indices, dim=-1)
    median_values.masked_fill_(lengths == 0, torch.nan)  # Fill empty segments with NaN
    median_values, median_indices = median_values.reshape(*batch_shape, -1), median_indices.reshape(*batch_shape, -1)
    
    return median_values, median_indices


def align_scale(x: Tensor, y: Tensor, w: Tensor, trunc: Optional[Union[float, Tensor]] = None, eps: float = 1e-7) -> Tuple[Tensor, Tensor, torch.LongTensor]:
    """
    Solve `min sum_i w_i * |s * x_i - y_i|` if trunc is None, or `min sum_i min(trunc, w_i * |s * x_i - y_i|)` if trunc is given.
    
    `w` must be >= 0.

    ### Parameters:
    - `x`: tensor of shape (..., n)
    - `y`: tensor of shape (..., n)
    - `w`: tensor of shape (..., n)
    - `trunc`: optional, float or tensor of shape (..., n) or None

    ### Returns:
    - `scale`: tensor of shape (...), differentiable
    - `index`: tensor of shape (...), where scale = y[idx] / x[idx]
    """
    sign = torch.sign(x)
    x, y = x * sign, y * sign       # Make x non-negative
    
    scale, index = robust_weighted_median(y / x.clamp_min(eps), w * x, trunc)
    
    return scale, index


def align_shift(x: Tensor, y: Tensor, w: Tensor, trunc: Optional[Union[float, Tensor]] = None):
    """
    Solve `min sum_i w_i * |x_i + t - y_i|` if trunc is None, or `min sum_i min(trunc, w_i * |x_i + t - y_i|)` if trunc is given.

    Parameters
    ----
    - `x: Tensor` of shape (..., N)
    - `y: Tensor` of shape (..., N)
    - `w: Tensor` of shape (..., N)

    """
    if trunc is None:
        shift, index = robust_weighted_median(y - x, w, trunc)
    return shift, index


def segment_align_shift(x: Tensor, y: Tensor, w: Tensor, offsets: Tensor, trunc: Optional[Union[float, Tensor]] = None):
    """
    Solve `min sum_i w_i * |x_i + t - y_i|` if trunc is None, or `min sum_i min(trunc, w_i * |x_i + t - y_i|)` if trunc is given.

    Parameters
    -----
    - `x: Tensor` of shape (..., N)
    - `y: Tensor` of shape (..., N)
    - `w: Tensor` of shape (..., N)
    - `offsets: Tensor` of shape (..., M+1)

    """
    if trunc is None:
        shift, index = segment_robust_weighted_median(y - x, w, offsets, trunc)
    return shift, index


def align_depth_scale(depth_src: Tensor, depth_tgt: Tensor, weight: Optional[Tensor], trunc: Optional[Union[float, Tensor]] = None):
    """
    Align `depth_src` to `depth_tgt` with given constant weights. 

    ### Parameters:
    - `depth_src: Tensor` of shape (..., N)
    - `depth_tgt: Tensor` of shape (..., N)

    """
    scale, _ = align_scale(depth_src, depth_tgt, weight, trunc)

    return scale


def align_depth_affine(depth_src: Tensor, depth_tgt: Tensor, weight: Optional[Tensor], trunc: Optional[Union[float, Tensor]] = None):
    """
    Align `depth_src` to `depth_tgt` with given constant weights.

    ### Parameters:
    - `depth_src: Tensor` of shape (..., N)
    - `depth_tgt: Tensor` of shape (..., N)
    - `weight: Tensor` of shape (..., N)
    - `trunc: float` or tensor of shape (..., N) or None

    ### Returns:
    - `scale: Tensor` of shape (...).
    - `shift: Tensor` of shape (...).
    """
    dtype, device = depth_src.dtype, depth_src.device
 
    # Flatten batch dimensions for simplicity
    batch_shape, n = depth_src.shape[:-1], depth_src.shape[-1]
    batch_size = math.prod(batch_shape)
    depth_src, depth_tgt, weight = depth_src.reshape(batch_size, n), depth_tgt.reshape(batch_size, n), weight.reshape(batch_size, n)

    # Here, we take anchors only for non-zero weights.
    # Although the results will be still correct even anchor points have zero weight,
    # it is wasting computation and may cause instability in some cases, e.g. too many extrema.
    anchors_where_batch, anchors_where_n = torch.where(weight > 0)

    # Stop gradient when solving optimal anchors
    with torch.no_grad():
        depth_src_anchor = depth_src[anchors_where_batch, anchors_where_n]                              # (anchors)
        depth_tgt_anchor = depth_tgt[anchors_where_batch, anchors_where_n]                              # (anchors)

        depth_src_anchored = depth_src[anchors_where_batch, :] - depth_src_anchor[..., None]            # (anchors, n)
        depth_tgt_anchored = depth_tgt[anchors_where_batch, :] - depth_tgt_anchor[..., None]            # (anchors, n)
        weight_anchored = weight[anchors_where_batch, :]                                                # (anchors, n)

        # Align for each anchor and compute losses
        scales, indices = align_scale(depth_src_anchored, depth_tgt_anchored, weight_anchored, trunc=trunc)      # (anchors)
        losses = (depth_src_anchored * scales[..., None] - depth_tgt_anchored).abs_().mul_(weight_anchored).clamp_max_(trunc if trunc is not None else torch.inf).sum(dim=-1)   # (anchors)

        # Choose the optimal. `input` is an ignored placeholder (include_self=False), but
        # scatter_reduce requires it to share `src`'s dtype.
        optimum = utils3d.pt.scatter_argmin(
            torch.zeros(batch_size, device=device, dtype=dtype), 
            dim=0, 
            index=anchors_where_batch, 
            src=losses,
            include_self=False
        )                         # (batch_size,), the index in anchors

        optimum_index_1 = anchors_where_n[optimum]      # (batch_size,), outer loop index
        optimum_index_2 = indices[optimum]              # (batch_size,), inner loop index

    # Reproduce by indexing for shorter compute graph
    tgt_1, src_1 = torch.gather(depth_tgt, dim=1, index=optimum_index_1[..., None]).squeeze(-1), torch.gather(depth_src, dim=1, index=optimum_index_1[..., None]).squeeze(-1)
    tgt_2, src_2 = torch.gather(depth_tgt, dim=1, index=optimum_index_2[..., None]).squeeze(-1), torch.gather(depth_src, dim=1, index=optimum_index_2[..., None]).squeeze(-1)
    scale = (tgt_2 - tgt_1) / torch.where(src_2 != src_1, src_2 - src_1, 1e-7)
    shift = tgt_1 - scale * src_1

    scale, shift = scale.reshape(batch_shape), shift.reshape(batch_shape)

    return scale, shift

def align_depth_affine_irls(depth_src: Tensor, depth_tgt: Tensor, weight: Optional[Tensor], max_iter: int = 100, eps: float = 1e-12):
    """
    Align `depth_src` to `depth_tgt` with given constant weights using IRLS.
    """
    dtype, device = depth_src.dtype, depth_src.device
    
    w = weight
    x = torch.stack([depth_src, torch.ones_like(depth_src)], dim=-1)
    y = depth_tgt

    for i in range(max_iter):
        beta = (x.transpose(-1, -2) @ (w * y)) @ (x.transpose(-1, -2) @ (w[..., None] * x)).inverse().transpose(-2, -1)
        w = 1 / (y - (x @ beta[..., None])[..., 0]).abs().clamp_min(eps)

    return beta[..., 0], beta[..., 1]


def align_points_scale(points_src: Tensor, points_tgt: Tensor, weight: Optional[Tensor], trunc: Optional[Union[float, Tensor]] = None):
    """
    ### Parameters:
    - `points_src: Tensor` of shape (..., N, 3)
    - `points_tgt: Tensor` of shape (..., N, 3)
    - `weight: Tensor` of shape (..., N)

    ### Returns:
    - `a: Tensor` of shape (...). Only positive solutions are garunteed. You should filter out negative scales before using it.
    - `b: Tensor` of shape (...)
    """
    dtype, device = points_src.dtype, points_src.device
    
    scale, _ = align_scale(points_src.flatten(-2), points_tgt.flatten(-2), weight[..., None].expand_as(points_src).flatten(-2), trunc)

    return scale


def align_points_scale_z_shift(points_src: Tensor, points_tgt: Tensor, weight: Optional[Tensor], trunc: Optional[Union[float, Tensor]] = None):
    """
    Align `points_src` to `points_tgt` with respect to a shared xyz scale and z shift. 
    It is similar to `align_affine` but scale and shift are applied to different dimensions.

    ### Parameters:
    - `points_src: Tensor` of shape (..., N, 3)
    - `points_tgt: Tensor` of shape (..., N, 3)
    - `weights: Tensor` of shape (..., N)

    ### Returns:
    - `scale: Tensor` of shape (...).
    - `shift: Tensor` of shape (..., 3). x and y shifts are zeros.
    """
    dtype, device = points_src.dtype, points_src.device

    # Flatten batch dimensions for simplicity
    batch_shape, n = points_src.shape[:-2], points_src.shape[-2]
    batch_size = math.prod(batch_shape)
    points_src, points_tgt, weight = points_src.reshape(batch_size, n, 3), points_tgt.reshape(batch_size, n, 3), weight.reshape(batch_size, n)

    # Take anchors
    anchor_where_batch, anchor_where_n = torch.where(weight > 0)
    with torch.no_grad():
        zeros = torch.zeros(anchor_where_batch.shape[0], device=device, dtype=dtype)
        points_src_anchor = torch.stack([zeros, zeros, points_src[anchor_where_batch, anchor_where_n, 2]], dim=-1)      # (anchors, 3)
        points_tgt_anchor = torch.stack([zeros, zeros, points_tgt[anchor_where_batch, anchor_where_n, 2]], dim=-1)      # (anchors, 3)

        points_src_anchored = points_src[anchor_where_batch, :, :] - points_src_anchor[..., None, :]    # (anchors, n, 3)
        points_tgt_anchored = points_tgt[anchor_where_batch, :, :] - points_tgt_anchor[..., None, :]    # (anchors, n, 3)
        weight_anchored = weight[anchor_where_batch, :, None].expand(-1, -1, 3)                         # (anchors, n, 3)

        # Solve optimal scale for each anchor
        MAX_ELEMENTS = 2 ** 20
        scales, indices = split_batch_fwd(
            align_scale, 
            MAX_ELEMENTS // n, 
            points_src_anchored.flatten(-2), 
            points_tgt_anchored.flatten(-2), 
            weight_anchored.flatten(-2), 
            trunc
        )   # (anchors,)
        losses = (points_src_anchored * scales[..., None, None] - points_tgt_anchored).abs_().mul_(weight_anchored).clamp_max_(trunc if trunc is not None else torch.inf).sum(dim=(-2, -1))   # (anchors,)

        optimum = utils3d.pt.scatter_argmin(
            torch.zeros(batch_size, dtype=dtype, device=device), 
            dim=0, 
            index=anchor_where_batch, 
            src=losses,
            include_self=False
        )    # (batch_size,)

    
        index_2 = indices[optimum]                              # (batch_size,) [0, 3n)
        index_1 = anchor_where_n[optimum] * 3 + index_2 % 3     # (batch_size,) [0, 3n)

    # Reproduce by indexing for shorter compute graph
    zeros = torch.zeros((batch_size, n), device=device, dtype=dtype)
    points_tgt_00z, points_src_00z = torch.stack([zeros, zeros, points_tgt[..., 2]], dim=-1), torch.stack([zeros, zeros, points_src[..., 2]], dim=-1)
    tgt_1, src_1 = torch.gather(points_tgt_00z.flatten(-2), dim=1, index=index_1[..., None]).squeeze(-1), torch.gather(points_src_00z.flatten(-2), dim=1, index=index_1[..., None]).squeeze(-1)
    tgt_2, src_2 = torch.gather(points_tgt.flatten(-2), dim=1, index=index_2[..., None]).squeeze(-1), torch.gather(points_src.flatten(-2), dim=1, index=index_2[..., None]).squeeze(-1)

    scale = (tgt_2 - tgt_1) / torch.where(src_2 != src_1, src_2 - src_1, 1.0)
    shift = torch.gather(points_tgt_00z, dim=1, index=(index_1 // 3)[..., None, None].expand(-1, -1, 3)).squeeze(-2) - scale[..., None] * torch.gather(points_src_00z, dim=1, index=(index_1 // 3)[..., None, None].expand(-1, -1, 3)).squeeze(-2)
    scale, shift = scale.reshape(batch_shape), shift.reshape(*batch_shape, 3)

    return scale, shift


def align_points_scale_xyz_shift(points_src: Tensor, points_tgt: Tensor, weight: Optional[Tensor], trunc: Optional[Union[float, Tensor]] = None, max_iters: int = 30, eps: float = 1e-6):
    """
    Align `points_src` to `points_tgt` with respect to a shared xyz scale and z shift. 
    It is similar to `align_affine` but scale and shift are applied to different dimensions.

    ### Parameters:
    - `points_src: Tensor` of shape (..., N, 3)
    - `points_tgt: Tensor` of shape (..., N, 3)
    - `weights: Tensor` of shape (..., N)

    ### Returns:
    - `scale: Tensor` of shape (...).
    - `shift: Tensor` of shape (..., 3)
    """
    dtype, device = points_src.dtype, points_src.device

    # Flatten batch dimensions for simplicity
    batch_shape, n = points_src.shape[:-2], points_src.shape[-2]
    batch_size = math.prod(batch_shape)
    points_src, points_tgt, weight = points_src.reshape(batch_size, n, 3), points_tgt.reshape(batch_size, n, 3), weight.reshape(batch_size, n)

    # Take anchors
    anchor_where_batch, anchor_where_n = torch.where(weight > 0)

    with torch.no_grad():
        points_src_anchor = points_src[anchor_where_batch, anchor_where_n]          # (anchors, 3)
        points_tgt_anchor = points_tgt[anchor_where_batch, anchor_where_n]          # (anchors, 3)

        points_src_anchored = points_src[anchor_where_batch, :, :] - points_src_anchor[..., None, :]    # (anchors, n, 3)
        points_tgt_anchored = points_tgt[anchor_where_batch, :, :] - points_tgt_anchor[..., None, :]    # (anchors, n, 3)
        weight_anchored = weight[anchor_where_batch, :, None].expand(-1, -1, 3)                         # (anchors, n, 3)

        # Solve optimal scale and shift for each anchor
        MAX_ELEMENTS = 2 ** 20
        scale, loss, index = split_batch_fwd(align_scale, MAX_ELEMENTS // 2, points_src_anchored.flatten(-2), points_tgt_anchored.flatten(-2), weight_anchored.flatten(-2), trunc)   # (anchors,)

        # Get optimal scale and shift for each batch element
        loss, index_anchor = scatter_min(size=batch_size, dim=0, index=anchor_where_batch, src=loss)    # (batch_size,)

    index_2 = index[index_anchor]                               # (batch_size,) [0, 3n)
    index_1 = anchor_where_n[index_anchor] * 3 + index_2 % 3    # (batch_size,) [0, 3n)

    src_1, tgt_1 = torch.gather(points_src.flatten(-2), dim=1, index=index_1[..., None]).squeeze(-1), torch.gather(points_tgt.flatten(-2), dim=1, index=index_1[..., None]).squeeze(-1)
    src_2, tgt_2 = torch.gather(points_src.flatten(-2), dim=1, index=index_2[..., None]).squeeze(-1), torch.gather(points_tgt.flatten(-2), dim=1, index=index_2[..., None]).squeeze(-1)

    scale = (tgt_2 - tgt_1) / torch.where(src_2 != src_1, src_2 - src_1, 1.0)
    shift = torch.gather(points_tgt, dim=1, index=(index_1 // 3)[..., None, None].expand(-1, -1, 3)).squeeze(-2) - scale[..., None] * torch.gather(points_src, dim=1, index=(index_1 // 3)[..., None, None].expand(-1, -1, 3)).squeeze(-2)

    scale, shift = scale.reshape(batch_shape), shift.reshape(*batch_shape, 3)

    return scale, shift


def align_points_z_shift(points_src: Tensor, points_tgt: Tensor, weight: Optional[Tensor], trunc: Optional[Union[float, Tensor]] = None, max_iters: int = 30, eps: float = 1e-6):
    """
    Align `points_src` to `points_tgt` with respect to a Z-axis shift. 

    ### Parameters:
    - `points_src: Tensor` of shape (..., N, 3)
    - `points_tgt: Tensor` of shape (..., N, 3)
    - `weights: Tensor` of shape (..., N)

    ### Returns:
    - `shift: Tensor` of shape (..., 3)
    """
    dtype, device = points_src.dtype, points_src.device

    shift, _, _ = align_scale(torch.ones_like(points_src[..., 2]), points_tgt[..., 2] - points_src[..., 2], weight, trunc)
    shift = torch.stack([torch.zeros_like(shift), torch.zeros_like(shift), shift], dim=-1)

    return shift


def align_points_xyz_shift(points_src: Tensor, points_tgt: Tensor, weight: Optional[Tensor], trunc: Optional[Union[float, Tensor]] = None, max_iters: int = 30, eps: float = 1e-6):
    """
    Align `points_src` to `points_tgt` with respect to a Z-axis shift. 

    ### Parameters:
    - `points_src: Tensor` of shape (..., N, 3)
    - `points_tgt: Tensor` of shape (..., N, 3)
    - `weights: Tensor` of shape (..., N)

    ### Returns:
    - `scale: Tensor` of shape (...).
    - `shift: Tensor` of shape (..., 3)
    """
    dtype, device = points_src.dtype, points_src.device

    shift, _, _ = align_scale(torch.ones_like(points_src).swapaxes(-2, -1), (points_tgt - points_src).swapaxes(-2, -1), weight[..., None, :], trunc)

    return shift


def align_affine_lstsq(x: Tensor, y: Tensor, w: Tensor = None) -> Tuple[Tensor, Tensor]:
    """
    Solve `min sum_i w_i * (a * x_i + b - y_i ) ^ 2`, where `a` and `b` are scalars, with respect to `a` and `b` using least squares.

    ### Parameters:
    - `x: Tensor` of shape (..., N)
    - `y: Tensor` of shape (..., N)
    - `w: Tensor` of shape (..., N)

    ### Returns:
    - `a: Tensor` of shape (...,)
    - `b: Tensor` of shape (...,)
    """
    w_sqrt = torch.ones_like(x) if w is None else w.sqrt()
    A = torch.stack([w_sqrt * x, torch.ones_like(x)], dim=-1)
    B = (w_sqrt * y)[..., None]
    a, b = torch.linalg.lstsq(A, B)[0].squeeze(-1).unbind(-1)
    return a, b


def batch_joint_align_scale_shift(x: Tensor, y: Tensor, w: Tensor, trunc: Optional[float] = None) -> Tuple[Tensor, Tensor]:
    """
    Jointly align multiple groups arrays with a shared scale and respective shifts.

    ### Parameters:
    - `x: Tensor` of shape (..., G, N)
    - `y: Tensor` of shape (..., G, N) 
    - `w: Tensor` of shape (..., G, N)

    ### Returns:
    - `scales: Tensor` shape (...,) representing the shared scale.
    - `shifts: Tensor` shape (..., G) the respective shifts
    """
    dtype, device = x.dtype, x.device
    
    x, y, w = torch.broadcast_tensors(x, y, w)
    
    *batch_shape, num_groups, n = x.shape
    batch_size = math.prod(batch_shape)

    x, y, w = x.reshape(-1, *x.shape[-2:]), y.reshape(-1, *y.shape[-2:]), w.reshape(-1, *w.shape[-2:])

    with torch.no_grad():

        pairs = torch.combinations(torch.arange(n, dtype=torch.long, device=device), r=2)
        scale_candidates = _nan_fill_div(y[..., pairs[:, 0]] - y[..., pairs[:, 1]], x[..., pairs[:, 0]] - x[..., pairs[:, 1]], fill_value=1).flatten(-2)

        # Sort scales candidates
        scale_candidates, sorted_indices = torch.sort(scale_candidates, dim=1)  # (batch_size, num_candidates)

        start_pivot = torch.zeros((batch_size,), dtype=torch.long, device=device)
        end_pivot = torch.full((batch_size,), scale_candidates.shape[-1] - 1, dtype=torch.long, device=device)

        while True:
            max_search_length = (end_pivot - start_pivot).max().item() + 1
            num_pivots = max(4, min(2 ** 24 // x.numel(), 256, max_search_length))
            pivots = start_pivot[:, None] + ((end_pivot - start_pivot).double()[:, None] * torch.linspace(0, 1, num_pivots, dtype=torch.float64, device=device)[None, :]).round().long()    # (batch_size, num_pivots)
            pivot_scales = torch.take_along_dim(scale_candidates, pivots, dim=1)
            shift_candidates = y[:, None, :, :] - pivot_scales[:, :, None, None] * x[:, None, :, :]         # (batch_size, num_pivots, num_groups, n)
            shifts, shift_indices = robust_weighted_median(shift_candidates, w[:, None, :, :], trunc=trunc)
            losses = (shifts[:, :, :, None] - shift_candidates).abs().mul(w[:, None, :, :]).clamp_max(trunc if trunc is not None else torch.inf).sum(dim=(-1, -2))   # (batch_size, num_pivots)

            min_pivot_loss, min_pivot_index = losses.min(dim=1)

            if num_pivots >= max_search_length:
                break
            start_pivot = torch.take_along_dim(pivots, (min_pivot_index[:, None] - 1).clamp_min(0), dim=1)[:, 0]
            end_pivot = torch.take_along_dim(pivots, (min_pivot_index[:, None] + 1).clamp_max(pivots.shape[1] - 1), dim=1)[:, 0]

    # Reproduce the best scale and shifts with the best indices
    best_scale_index = torch.gather(sorted_indices, 1, torch.gather(pivots, 1, min_pivot_index[:, None]))[:, 0]
    best_scale_group, best_scale_pair = best_scale_index // len(pairs), pairs[best_scale_index % len(pairs)]
    
    batch_arange = torch.arange(batch_size, device=device)
    best_scale = _nan_fill_div(
        y[batch_arange, best_scale_group, best_scale_pair[:, 0]] - y[batch_arange, best_scale_group, best_scale_pair[:, 1]], 
        x[batch_arange, best_scale_group, best_scale_pair[:, 0]] - x[batch_arange, best_scale_group, best_scale_pair[:, 1]], 
        fill_value=1
    )
    
    best_shift_index = shift_indices[batch_arange, min_pivot_index, :]
    best_shifts = torch.gather(y, 2, best_shift_index[:, :, None])[:, :, 0] - best_scale[..., None] * torch.gather(x, 2, best_shift_index[:, :, None])[:, :, 0]

    best_scale, best_shifts = best_scale.reshape(batch_shape), best_shifts.reshape((*batch_shape, num_groups))

    return best_scale, best_shifts


def segment_joint_align_scale_shift(x: Tensor, y: Tensor, w: Tensor, offsets: Tensor, with_shift: Tensor = None, trunc: Optional[float] = None) -> Tuple[Tensor, Tensor]:
    """
    Jointly align multiple groups arrays with a shared scale and respective shifts.

    Parameters
    -----------
    - `x`: Tensor` of shape (N,)
    - `y: Tensor` of shape (N,)
    - `w: Tensor` of shape (N,), optional, default is None.
    - `offsets: Tensor` of shape (G+1,), where G is the number of groups.
    - `with_shift: Tensor` of shape (G,), indicating whether each group has a shift

    Returns
    -------
    - `scale: Tensor` scalar tensor representing the shared scale.
    - `shifts: Tensor` tensor of shape (num_groups,) representing the respective shifts if `with_shift` is True for that group, otherwise zero.
    """
    num_groups = len(offsets) - 1
    x, y, w = torch.broadcast_tensors(x, y, w)
    if with_shift is None:
        with_shift = torch.ones((num_groups,), dtype=torch.bool, device=x.device)  
    segment_idx_with_shift = torch.where(with_shift)[0]  

    dtype, device = x.dtype, x.device

    group_sizes = torch.diff(offsets)

    with torch.no_grad():
        # Separate w/ shift & w/o shift
        all_indices = torch.arange(len(x), device=device)
        indices_with_shift, offsets_with_shift = utils3d.pt.segment_take(all_indices, offsets, with_shift, dim=-1)
        indices_without_shift, offsets_without_shift = utils3d.pt.segment_take(all_indices, offsets, ~with_shift, dim=-1)

        x_with_shift, y_with_shift, w_with_shift = x[indices_with_shift], y[indices_with_shift], w[indices_with_shift]
        group_sizes_with_shift = torch.diff(offsets_with_shift)
        x_without_shift, y_without_shift, w_without_shift = x[indices_without_shift], y[indices_without_shift], w[indices_without_shift]

        # Collect scale candidates
        origin_pairs, _ = utils3d.pt.segment_combinations(indices_with_shift, offsets_with_shift, r=2, with_replacement=False)
        num_pairs = origin_pairs.shape[0]
        cadidates_scales = torch.cat([
            _nan_fill_div(y[origin_pairs[:, 0]] - y[origin_pairs[:, 1]], x[origin_pairs[:, 0]] - x[origin_pairs[:, 1]], fill_value=1),  # - with shift (num_pairs,)
            _nan_fill_div(y[indices_without_shift], x[indices_without_shift], fill_value=1)                                             # - without shift
        ], dim=0)           # (num_candidates,)

        # Sort scale candidates
        candidates_sorted_scales, candidates_sorted_indices = torch.sort(cadidates_scales)

        # N-way search for the best scale
        start_pivot, end_pivot = 0, len(candidates_sorted_scales) - 1
        while True:
            search_length = end_pivot - start_pivot + 1
            num_pivots = max(4, min(2 ** 24 // x.numel(), 256, search_length))
            
            # Take (max_ways + 1) pivot indices (including start and end). NOTE: torch.linspace(device='cuda') can be incorrect > 2 ** 24 due to float32 precision issue.
            pivots = torch.tensor([round(start_pivot + ((end_pivot - start_pivot) * i / (num_pivots - 1))) for i in range(num_pivots)], device=device)
            pivot_scales = candidates_sorted_scales[pivots]

            # - with shift
            shift_candidates = y_with_shift[None, :] - pivot_scales[:, None] * x_with_shift[None, :]    # (num_pivots, N_with_shift)
            shifts, shift_indices = segment_robust_weighted_median(
                shift_candidates, 
                w_with_shift[None, :], 
                offsets_with_shift, 
                trunc=trunc
            )           # (num_pivots, num_groups_with_shift), (num_pivots, num_groups_with_shift)
            losses_with_shift = (shifts.repeat_interleave(group_sizes_with_shift, dim=-1) - shift_candidates).abs().mul(w_with_shift[None, :]).clamp_max(trunc if trunc is not None else torch.inf).sum(dim=-1)    # (num_pivots,)

            # - without shift
            losses_without_shift = (pivot_scales[:, None] * x_without_shift[None, :] - y_without_shift[None, :]).abs().mul(w_without_shift[None, :]).clamp_max(trunc if trunc is not None else torch.inf).sum(dim=-1)    # (num_pivots,)

            losses = losses_with_shift + losses_without_shift   # (num_pivots,)

            # Find the minimum loss and its corresponding pivot index
            min_pivot_loss, min_pivot_idx = losses.min(dim=0)

            min_pivot_idx = min_pivot_idx.item()    # Convert to Python int for termination condition

            # If search space is small enough, stop
            if num_pivots >= search_length:
                break

            next_start_pivot_idx, next_end_pivot_idx = max(min_pivot_idx - 1, 0), min(min_pivot_idx + 1, num_pivots - 1)
            start_pivot, end_pivot = pivots[next_start_pivot_idx].item(), pivots[next_end_pivot_idx].item()

    # Re-index best scale from original arrays for shorter compute graph
    best_scale_candidate_idx = candidates_sorted_indices[pivots[min_pivot_idx]]
    if best_scale_candidate_idx < num_pairs:
        # - the best scale is from a group w/ shift
        best_scale_origin_idx_1, best_scale_origin_idx_2 = origin_pairs[best_scale_candidate_idx].unbind()
        best_scale = _nan_fill_div(y[best_scale_origin_idx_1] - y[best_scale_origin_idx_2], x[best_scale_origin_idx_1] - x[best_scale_origin_idx_2], fill_value=1)
    else:
        # - the best scale is from a group w/o shift
        best_scale_origin_idx = indices_without_shift[best_scale_candidate_idx - num_pairs]
        best_scale = _nan_fill_div(y[best_scale_origin_idx], x[best_scale_origin_idx], fill_value=1)
    
    # Re-index best shifts from original arrays for shorter compute graph
    best_shifts_origin_idx = indices_with_shift[shift_indices[min_pivot_idx]]                 # (num_groups_with_shift,)
    best_shifts = y[best_shifts_origin_idx] - best_scale * x[best_shifts_origin_idx]
    best_shifts_full = torch.zeros((num_groups,), dtype=dtype, device=device).scatter_(0, segment_idx_with_shift, best_shifts)      # (num_groups,)

    return best_scale, best_shifts_full


if __name__ == "__main__":
    import pickle
    with open("debug/alignment.pkl", "rb") as f:
        x, y, w, (offsets,) = pickle.load(f)

    z = y - x
    # Batch
    shifts, indices = segment_robust_weighted_median(z.swapaxes(0, 1), w, offsets)
    print((z.swapaxes(0, 1) - shifts.repeat_interleave(torch.diff(offsets), dim=-1)).abs().mul(w).sum())

    # Loop
    shifts_0, indices_0 = segment_robust_weighted_median(z[:, 0], w, offsets)
    shifts_1, indices_1 = segment_robust_weighted_median(z[:, 1], w, offsets)
    shifts_2, indices_2 = segment_robust_weighted_median(z[:, 2], w, offsets)
    
    # Flatten
    shifts2, indices2 = segment_robust_weighted_median(
        z.swapaxes(0, 1).reshape(-1), 
        w.repeat(3), 
        torch.cat([torch.zeros(1, dtype=torch.long, device=x.device), torch.diff(offsets).repeat(3).cumsum(dim=0)])
    )
    print((z - shifts2.repeat_interleave(torch.diff(offsets), dim=-1)).abs().mul(w).sum())
    