from typing import *
from functools import partial
import math
import warnings

import cv2
import numpy as np
import numpy as np
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d


def weighted_mean_numpy(x: np.ndarray, w: np.ndarray = None, axis: Union[int, Tuple[int,...]] = None, keepdims: bool = False, eps: float = 1e-7) -> np.ndarray:
    if w is None:
        return np.mean(x, axis=axis)
    else:
        w = w.astype(x.dtype)
        return (x * w).mean(axis=axis) / np.clip(w.mean(axis=axis), eps, None)


def harmonic_mean_numpy(x: np.ndarray, w: np.ndarray = None, axis: Union[int, Tuple[int,...]] = None, keepdims: bool = False, eps: float = 1e-7) -> np.ndarray:
    if w is None:
        return 1 / (1 / np.clip(x, eps, None)).mean(axis=axis)
    else:
        w = w.astype(x.dtype)
        return 1 / (weighted_mean_numpy(1 / (x + eps), w, axis=axis, keepdims=keepdims, eps=eps) + eps)


def normalized_view_plane_uv_numpy(width: int, height: int, aspect_ratio: float = None, dtype: np.dtype = np.float32) -> np.ndarray:
    "UV with left-top corner as (-width / diagonal, -height / diagonal) and right-bottom corner as (width / diagonal, height / diagonal)"
    if aspect_ratio is None:
        aspect_ratio = width / height
    
    span_x = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5
    span_y = 1 / (1 + aspect_ratio ** 2) ** 0.5

    u = np.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=dtype)
    v = np.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=dtype)
    u, v = np.meshgrid(u, v, indexing='xy')
    uv = np.stack([u, v], axis=-1)
    return uv


def _solve_camera_shift_focal(
    uv: np.ndarray,
    xyz: np.ndarray,
    w: np.ndarray | None = None,
    ftol: float = 1e-4,
):
    "Solve `min |focal * xy / (z + shift) - uv|` with respect to shift and focal"
    from scipy.optimize import least_squares
    uv, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)
    w = np.ones_like(z) if w is None else np.asarray(w).reshape(-1)
    valid = np.isfinite(uv).all(axis=-1) & np.isfinite(xy).all(axis=-1) \
        & np.isfinite(z) & np.isfinite(w) & (w > 0)
    uv, xy, z, w = uv[valid], xy[valid], z[valid], w[valid]
    if z.size < 5:
        warnings.warn(
            f"_solve_camera_shift_focal received too few input points (N={z.size} < 5); "
            "returning degenerate solution (shift=0, focal=1).",
            RuntimeWarning, stacklevel=2,
        )
        return np.float32(0.0), 1.0
    w = w / w.mean()
    w_col = w[:, None]
    sqrt_w_col = np.sqrt(w_col)
    min_z = np.min(z)
    
    # reparameterize the shift as `shift = -min_z + exp(s)`
    # d_i(s) = z_i - min(z) + exp(s),  p_i(s) = xy_i / d_i(s)
    # f(s) = A / B,  A = sum_i w_i <p_i, uv_i>,  B = sum_i w_i <p_i, p_i>
    # r_i(s) = sqrt(w_i) * (f(s) p_i(s) - uv_i)
    def residual_fn(s: np.ndarray):
        xy_proj = xy / (z - min_z + np.exp(s))[:, None]
        w_xy_proj = w_col * xy_proj
        f = (w_xy_proj * uv).sum() / (w_xy_proj * xy_proj).sum()
        res = (sqrt_w_col * (f * xy_proj - uv)).reshape(-1)
        return res

    # p_i' = -p_i exp(s) / d_i
    # A' = sum_i w_i <p_i', uv_i>,  B' = 2 sum_i w_i <p_i, p_i'>
    # f' = (A' B - A B') / B^2,  r_i' = sqrt(w_i) * (f' p_i + f p_i')
    def jacobian_fn(s: np.ndarray):
        exp_s = np.exp(s)
        depth = z - min_z + exp_s
        xy_proj = xy / depth[:, None]
        xy_proj_derivative = -xy_proj * (exp_s / depth)[:, None]
        w_xy_proj = w_col * xy_proj
        w_xy_proj_derivative = w_col * xy_proj_derivative
        numerator = (w_xy_proj * uv).sum()
        denominator = (w_xy_proj * xy_proj).sum()
        numerator_derivative = (w_xy_proj_derivative * uv).sum()
        denominator_derivative = (2 * w_xy_proj * xy_proj_derivative).sum()
        focal = numerator / denominator
        focal_derivative = (
            numerator_derivative * denominator - numerator * denominator_derivative
        ) / np.square(denominator)
        residual_derivative = sqrt_w_col * (
            focal_derivative * xy_proj + focal * xy_proj_derivative
        )
        return residual_derivative.reshape(-1, 1)

    solution = least_squares(
        residual_fn,
        x0=0,
        jac=jacobian_fn,
        ftol=ftol,
        method='lm',
    )
    optim_shift = -min_z + np.exp(solution.x.squeeze().astype(np.float32))

    xy_proj = xy / (z + optim_shift)[: , None]
    w_xy_proj = w_col * xy_proj
    optim_focal = (w_xy_proj * uv).sum() / (w_xy_proj * xy_proj).sum()

    return optim_shift, optim_focal


def _solve_camera_shifts_shared_focal(
    uv: np.ndarray,
    xyz: np.ndarray,
    weight: np.ndarray | None = None,
    ftol: float = 1e-4,
    max_nfev: int = 100,
    initial_focal: float | None = None,
    initial_shifts: np.ndarray | None = None,
):
    """Solve `min_{f, {s_i}} sum_i || f * xy_i / (z_i + s_i) - uv_i ||^2`
    where M views share a single focal `f` but each has its own shift `s_i`.

    Parameters
    ----------
    uv : (M, N, 2) float array
        Fixed-size normalised image coordinates for M views.
    xyz : (M, N, 3) float array
        Fixed-size affine point-map samples for M views.
    weight : (M, N) float array or None
        Per-sample confidence. Non-positive and non-finite values are ignored.
    ftol, max_nfev : least_squares options.
    initial_focal : float or None
        Optional shared focal initial value in half-diagonal coordinates.
    initial_shifts : (M,) array or None
        Optional per-view shift initial values.

    Returns
    -------
    shifts : (M,) float32 array
    focal : float
    """
    from scipy.optimize import least_squares
    from scipy.sparse import csr_matrix

    uv = np.asarray(uv, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)
    if uv.ndim != 3 or uv.shape[-1] != 2:
        raise ValueError(f"uv must have shape (M, N, 2), got {uv.shape}")
    if xyz.shape != (*uv.shape[:2], 3):
        raise ValueError(f"xyz must have shape (M, N, 3), got {xyz.shape}")
    M, N = uv.shape[:2]
    weight = np.ones((M, N), dtype=np.float64) if weight is None else np.asarray(
        weight, dtype=np.float64
    )
    if weight.shape != (M, N):
        raise ValueError(f"weight must have shape ({M}, {N}), got {weight.shape}")

    xy, z = xyz[..., :2], xyz[..., 2]
    valid = np.isfinite(uv).all(axis=-1) & np.isfinite(xyz).all(axis=-1) \
        & np.isfinite(weight) & (weight > 0)
    valid_count = valid.sum(axis=-1)
    empty_mask = valid_count == 0
    empty_views = np.where(empty_mask)[0].tolist()

    # Full degeneracy: not enough points anywhere -> nothing to solve. Warn and bail.
    if valid_count.sum() < 5 or M == 0:
        warnings.warn(
            "_solve_camera_shifts_shared_focal received degenerate input "
            f"(valid_points={valid_count.sum()}, M={M}, empty_view_indices={empty_views}); "
            "returning degenerate solution (shifts=0, focal=1).",
            RuntimeWarning, stacklevel=2,
        )
        return np.zeros(M, dtype=np.float32), 1.0

    # Partial degeneracy: some views are empty. We can still solve focal + the
    # non-empty shifts; empty views get shift=0 at the end (their column in the
    # Jacobian is structurally zero, so the solver leaves them at the init value
    # -- we still override explicitly to make the contract obvious).
    if empty_views:
        warnings.warn(
            "_solve_camera_shifts_shared_focal: some views have no points "
            f"(empty_view_indices={empty_views}); solving the remaining views "
            "and returning shift=0 for the empty ones.",
            RuntimeWarning, stacklevel=2,
        )

    # Keep a fixed grid: invalid samples carry zero weight and finite placeholders.
    min_z = np.where(empty_mask, 0.0, np.min(np.where(valid, z, np.inf), axis=-1))
    uv = np.where(valid[..., None], uv, 0.0)
    xy = np.where(valid[..., None], xy, 0.0)
    z = np.where(valid, z, min_z[:, None])
    weight = np.where(valid, weight, 0.0)
    weight *= np.divide(
        valid_count,
        weight.sum(axis=-1),
        out=np.zeros(M, dtype=np.float64),
        where=~empty_mask,
    )[:, None]
    sqrt_weight = np.sqrt(weight)

    # Precompute the sparse Jacobian skeleton.
    # Residual ordering: row 2k -> u residual of point k, row 2k+1 -> v residual.
    # Each row has 2 nonzeros: column view_idx[k] (its sigma) and column M (focal).
    total_points = M * N
    view_idx = np.repeat(np.arange(M, dtype=np.int64), N)
    rows = np.repeat(np.arange(2 * total_points, dtype=np.int64), 2)
    cols = np.empty(4 * total_points, dtype=np.int64)
    cols[0::2] = np.repeat(view_idx, 2)  # sigma_i for both u and v rows of point k
    cols[1::2] = M                        # focal column
    jac_shape = (2 * total_points, M + 1)

    def unpack(params):
        sigma = params[:M]
        f = params[M]
        s = -min_z + np.exp(sigma)            # (M,)
        d = z + s[:, None]                    # (M, N)
        return sigma, f, s, d

    def residual_fn(params):
        _, f, _, d = unpack(params)
        proj = xy / d[..., None]              # (M, N, 2)
        # Stack as [u rows; v rows] interleaved per point to match Jacobian layout.
        res = (sqrt_weight[..., None] * (f * proj - uv)).reshape(-1)
        return res

    def jac_fn(params):
        sigma, f, _, d = unpack(params)
        exp_sigma_view = np.exp(sigma)[:, None]           # (M, 1)
        inv_d = 1.0 / d                                   # (M, N)
        # d r_u / d sigma_i = -f * x * exp(sigma_i) / d^2
        # d r_v / d sigma_i = -f * y * exp(sigma_i) / d^2
        dres_dsigma = -sqrt_weight[..., None] * f * xy \
            * (exp_sigma_view * inv_d * inv_d)[..., None]
        # d r_u / d f = x / d ; d r_v / d f = y / d
        dres_df = sqrt_weight[..., None] * xy * inv_d[..., None]
        dres_dsigma = dres_dsigma.reshape(total_points, 2)
        dres_df = dres_df.reshape(total_points, 2)

        data = np.empty(4 * total_points, dtype=np.float64)
        # Row order (per point k): row 2k = u, row 2k+1 = v.
        # Within each row: first nonzero is sigma derivative, second is focal derivative.
        data[0::4] = dres_dsigma[:, 0]  # u-row, sigma col
        data[1::4] = dres_df[:, 0]      # u-row, focal col
        data[2::4] = dres_dsigma[:, 1]  # v-row, sigma col
        data[3::4] = dres_df[:, 1]      # v-row, focal col
        return csr_matrix((data, (rows, cols)), shape=jac_shape)

    # Initial focal: closed form given sigma = 0 (i.e. s_i = -min_z_i + 1).
    s0 = -min_z + 1.0
    d0 = z + s0[:, None]
    p0 = xy / d0[..., None]
    denom = float((weight[..., None] * np.square(p0)).sum())
    f0 = float((weight[..., None] * p0 * uv).sum() / denom) if denom > 0 else 1.0

    x0 = np.zeros(M + 1, dtype=np.float64)
    if initial_shifts is not None:
        initial_shifts = np.asarray(initial_shifts, dtype=np.float64).reshape(-1)
        if initial_shifts.shape != (M,):
            raise ValueError(f"initial_shifts must have shape ({M},), got {initial_shifts.shape}")
        positive_depth_offset = initial_shifts + min_z
        valid_initial_shifts = np.isfinite(positive_depth_offset) & (positive_depth_offset > 0)
        x0[:M] = np.where(valid_initial_shifts, np.log(positive_depth_offset), 0.0)
    if initial_focal is not None and np.isfinite(initial_focal) and initial_focal > 0:
        x0[M] = initial_focal
    else:
        x0[M] = f0

    solution = least_squares(
        residual_fn,
        x0=x0,
        jac=jac_fn,
        method='trf',
        ftol=ftol,
        xtol=ftol,
        max_nfev=max_nfev,
        tr_solver='lsmr',
    )

    sigma_opt = solution.x[:M]
    focal_opt = float(solution.x[M])
    shifts_opt = (-min_z + np.exp(sigma_opt)).astype(np.float32)
    if empty_views:
        shifts_opt[empty_mask] = 0.0
    return shifts_opt, focal_opt


def _solve_camera_shift_with_known_focal(uv: np.ndarray, xyz: np.ndarray, focal: float):
    "Solve `min |focal * xy / (z + shift) - uv|` with respect to shift with known focal"
    from scipy.optimize import least_squares
    uv, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)

    min_z = np.min(z)

    def residual_fn(uv: np.ndarray, xy: np.ndarray, z: np.ndarray, s: np.ndarray):
        xy_proj = xy / (z - min_z + np.exp(s))[: , None]
        res = (focal * xy_proj - uv).reshape(-1)
        return res

    solution = least_squares(partial(residual_fn, uv, xy, z), x0=0, ftol=1e-4, method='lm')
    optim_shift = -min_z + np.exp(solution.x.squeeze().astype(np.float32))

    return optim_shift


def norm3(x: np.ndarray) -> np.ndarray:
    "Faster `np.linalg.norm(x, axis=-1)` for 3D vectors"
    x_sqr = np.square(x)
    return np.sqrt(x_sqr[..., 0] + x_sqr[..., 1] + x_sqr[..., 2])

def dot3(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    "Faster `np.einsum('...i,...i->...', x, y)` for 3D vectors"
    x_mul_y = x * y
    return x_mul_y[..., 0] + x_mul_y[..., 1] + x_mul_y[..., 2]


def point_map_edge(point_map: np.ndarray, rtol: Optional[float] = None, ltol: Optional[float] = None, kernel_size: int = 3, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute edges from a channel-last point map of shape ``(..., H, W, 3)``.

    ``rtol`` thresholds the neighborhood 3D bounding-box diagonal relative to
    the center point's distance from the origin. ``ltol`` thresholds the point-map
    Laplacian vector norm relative to the same distance.
    """
    if point_map.shape[-1] != 3:
        raise ValueError(f'point_map must have shape (..., H, W, 3), got {point_map.shape}')
    if mask is not None:
        point_map = np.where(mask[..., None], point_map, np.nan)

    edge = np.zeros(point_map.shape[:-1], dtype=bool)
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        if rtol is not None or ltol is not None:
            point_distance = norm3(point_map)
            if rtol is not None:
                bbox_min = utils3d.np.pooling(point_map, kernel_size, stride=1, padding=kernel_size // 2, axis=(-3, -2), mode='min')
                bbox_max = utils3d.np.pooling(point_map, kernel_size, stride=1, padding=kernel_size // 2, axis=(-3, -2), mode='max')
                bbox_diagonal = norm3(bbox_max - bbox_min)
                relative_diagonal = np.divide(bbox_diagonal, point_distance, out=np.zeros_like(bbox_diagonal), where=point_distance > 0)
                edge |= relative_diagonal > rtol
            if ltol is not None:
                point_mean = utils3d.np.pooling(point_map, kernel_size, stride=1, padding=kernel_size // 2, axis=(-3, -2), mode='mean')
                laplacian_norm = norm3(point_map - point_mean)
                relative_laplacian = np.divide(laplacian_norm, point_distance, out=np.zeros_like(laplacian_norm), where=point_distance > 0)
                edge |= relative_laplacian > ltol
    return edge

def depth_occlusion_edge_numpy(depth: np.ndarray, mask: np.ndarray, kernel_size: int = 3, tol: float = 0.1):
    disp = np.where(mask, 1 / depth, 0)
    disp_window = utils3d.np.sliding_window(disp, kernel_size, stride=1, pad_size=kernel_size // 2, axis=(-2, -1))  # [..., H, W, kernel_size ** 2]
    mask_window = utils3d.np.sliding_window(mask, kernel_size, stride=1, pad_size=kernel_size // 2, axis=(-2, -1))  # [..., H, W, kernel_size ** 2]

    disp_mean = weighted_mean_numpy(disp_window, mask_window, axis=(-2, -1))
    fg_edge_mask = mask & (disp > (1 + tol) * disp_mean)
    bg_edge_mask = mask & (disp_mean > (1 + tol) * disp)
    return fg_edge_mask, bg_edge_mask


def matmul_blas_free(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """BLAS-free matrix multiply: A (..., M, K) @ B (..., K, N) -> (..., M, N).

    ``np.matmul`` / ``@`` / ``einsum`` all route through OpenBLAS, which holds a
    global mutex.  Under many concurrent threads this serialises all calls.  This
    implementation uses only element-wise ``*`` and ``.sum()``, which are numpy
    ufuncs that never touch BLAS -- a guarantee provided by the numpy API.

    Memory note: an intermediate tensor of shape (..., M, K, N) is allocated, so
    this is most appropriate for small M and N (e.g. 3×3 rotations per pixel).
    """
    # A: (..., M, K) -> (..., M, K, 1)   add N-broadcast axis at end
    # B: (..., K, N) -> (..., 1, K, N)   add M-broadcast axis before K
    # product: (..., M, K, N), sum over K (axis -2) -> (..., M, N)
    return (A[..., :, :, None] * B[..., None, :, :]).sum(-2)


def transform_points_blas_free(points: np.ndarray, R: np.ndarray, t: np.ndarray = None) -> np.ndarray:
    """Apply a rotation (and optional translation) to a batch of points without going through BLAS.

    Equivalent to ``(R @ p) + t`` for each point p, implemented via
    :func:`matmul_blas_free` to avoid OpenBLAS serialization in multi-threaded
    contexts.  See that function for the detailed rationale.

    Parameters
    ----------
    points : (..., 3) array
    R : (..., 3, 3) or (3, 3) array
    t : (..., 3) or (3,) array, optional
    """
    out = (R * points[..., None, :]).sum(-1)
    if t is not None:
        out = out + t
    return out


def depth_map_to_point_map_blas_free(depth_map: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Unproject a depth map to 3D points without going through BLAS.

    Equivalent to ``utils3d.np.depth_map_to_point_map(depth_map, intrinsics)``
    (no extrinsics), but uses only element-wise operations instead of the
    ``matmul`` inside ``unproject_cv``.  See :func:`matmul_blas_free` for the
    rationale.

    The formula follows directly from inverting the upper-triangular intrinsics
    matrix K analytically::

        x = (u - cx) / fx * depth
        y = (v - cy) / fy * depth
        z = depth

    where u, v are pixel-centre normalised coordinates in [0, 1].

    Parameters
    ----------
    depth_map : (..., H, W) array
    intrinsics : (..., 3, 3) or (3, 3) array
        Normalised camera intrinsics (focal lengths and principal point in [0,1]).
    """
    height, width = depth_map.shape[-2], depth_map.shape[-1]
    fx = intrinsics[..., 0, 0]  # scalar or (...)
    fy = intrinsics[..., 1, 1]
    cx = intrinsics[..., 0, 2]
    cy = intrinsics[..., 1, 2]
    # Pixel-centre UV grid in normalised [0, 1] coords -- matches utils3d.np.uv_map
    u = np.linspace(0.5 / width,  1.0 - 0.5 / width,  width,  dtype=np.float32)  # (W,)
    v = np.linspace(0.5 / height, 1.0 - 0.5 / height, height, dtype=np.float32)  # (H,)
    u, v = np.meshgrid(u, v, indexing='xy')  # (H, W)
    x = (u - cx) / fx * depth_map
    y = (v - cy) / fy * depth_map
    return np.stack([x, y, depth_map], axis=-1)


def point_map_to_tangent_map(point_map: np.ndarray, mask: np.ndarray, edge_threshold: float = 88) -> tuple[np.ndarray, np.ndarray]:
    """Compute tangent map (transposed jacobian) from point map: (∂(x, y, z) / ∂(u, v))^T, where u is horizontal coordinate and v is vertical coordinate. 
    
    Parameters
    ------
    - `point_map`: (..., H, W, 3) point map
    - `mask`: (..., H, W) valid mask of the point map

    Returns
    ------
    - `tangent_map`: (..., H, W, 2, 3) tangent map (transposed jacobian), where tangent_map[..., 0, :] is ∂(x, y, z) / ∂u (horizontal tangent) and tangent_map[..., 1, :] is ∂(x, y, z) / ∂v (vertical tangent)
    - `tangent_map_mask`: (..., H, W, 2) valid mask of the tangent map.
    """
    height, width = point_map.shape[-3], point_map.shape[-2]
    edge_threshold_rad = np.deg2rad(edge_threshold)

    du = np.diff(point_map, axis=-2) * width
    dv = np.diff(point_map, axis=-3) * height

    valid_du = mask[..., :, 1:] & mask[..., :, :-1] \
        & (np.abs(np.pi / 2 - utils3d.np.angle_between(du, point_map[..., :, 1:, :])) < edge_threshold_rad) \
        & (np.abs(np.pi / 2 - utils3d.np.angle_between(du, point_map[..., :, :-1, :])) < edge_threshold_rad)
    valid_dv = mask[..., 1:, :] & mask[..., :-1, :] \
        & (np.abs(np.pi / 2 - utils3d.np.angle_between(dv, point_map[..., 1:, :, :])) < edge_threshold_rad) \
        & (np.abs(np.pi / 2 - utils3d.np.angle_between(dv, point_map[..., :-1, :, :])) < edge_threshold_rad)
    valid_du = valid_du.astype(np.float32)
    valid_dv = valid_dv.astype(np.float32)

    valid_du_pad = np.concatenate([
        valid_du[..., :, :1],
        valid_du[..., :, 1:] + valid_du[..., :, :-1],
        valid_du[..., :, -1:]
    ], axis=-1)
    du_pad = np.concatenate([
        valid_du[..., :, :1, None] * du[..., :, :1, :],
        valid_du[..., :, 1:, None] * du[..., :, 1:, :] + valid_du[..., :, :-1, None] * du[..., :, :-1, :],
        valid_du[..., :, -1:, None] * du[..., :, -1:, :]
    ], axis=-2) / np.clip(valid_du_pad[..., None], 1e-7, None)

    valid_dv_pad = np.concatenate([
        valid_dv[..., :1, :],
        valid_dv[..., 1:, :] + valid_dv[..., :-1, :],
        valid_dv[..., -1:, :]
    ], axis=-2)
    dv_pad = np.concatenate([
        valid_dv[..., :1, :, None] * dv[..., :1, :, :],
        valid_dv[..., 1:, :, None] * dv[..., 1:, :, :] + valid_dv[..., :-1, :, None] * dv[..., :-1, :, :],
        valid_dv[..., -1:, :, None] * dv[..., -1:, :, :]
    ], axis=-3) / np.clip(valid_dv_pad[..., None], 1e-7, None)

    tangent_map = np.stack([du_pad, dv_pad], axis=-2)
    tangent_map_mask = np.stack([valid_du_pad, valid_dv_pad], axis=-1) > 0
    return tangent_map, tangent_map_mask


def depth_map_to_canonical_tangent_map(depth_map: np.ndarray, intrinsics: np.ndarray, mask: np.ndarray, edge_threshold: float = 85) -> tuple[np.ndarray, np.ndarray]:
    """Compute canonical tangent map from depth map: `(∂(x, y, z) / ∂(u, v))^T * (1 / depth)`

    Parameters
    ------
    - `depth_map`: (..., H, W) depth map
    - `intrinsics`: (3, 3) camera intrinsics
    - `mask`: (..., H, W) valid mask of the depth map

    Returns
    ------
    - `tangent_map`: (..., H, W, 2, 3) tangent map (transposed jacobian) normalized by depth.
    - `tangent_map_mask`: (..., H, W, 2) valid mask of the tangent map.
    """
    point_map = depth_map_to_point_map_blas_free(depth_map, intrinsics=intrinsics)
    tangent_map, tangent_map_mask = point_map_to_tangent_map(point_map, mask=mask, edge_threshold=edge_threshold)
    tangent_map = tangent_map / depth_map[..., None, None]
    return tangent_map, tangent_map_mask


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def logit_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x_clamped = np.clip(x, eps, 1 - eps)
    return np.log(x_clamped / (1 - x_clamped))


def sigmoid_remap_np(x: np.ndarray, center: float = 0.5, steepness: float = 1.0) -> np.ndarray:
    return sigmoid_np((logit_np(x) - logit_np(center)) * steepness)


def project_blas_free(
    points: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points to image-plane UV coordinates via strict matrix multiplication.

    Computes ``[u v w]^T = K @ (R @ X + t)`` then ``uv = [u w] / w``. The only
    structural assumption on ``extrinsics`` is that its last row is
    ``[0, 0, 0, 1]`` (rigid / affine 4x4); the intrinsics is used as a full
    ``3x3`` matrix (no decomposition into fx, fy, cx, cy).

    Implemented through :func:`transform_points_blas_free` to avoid BLAS.

    Parameters
    ----------
    points : (..., 3) array
        3D points expressed in the frame that ``extrinsics`` maps from
        (typically world). If ``extrinsics`` is ``None``, the points must
        already be in camera frame.
    intrinsics : (3, 3) array
        Camera intrinsics. The UV convention follows the intrinsics convention
        (normalised intrinsics -> uv in [0, 1]).
    extrinsics : (4, 4) array, optional
        Transform from the points' frame to camera frame. Only the top ``3x4``
        block is used.

    Returns
    -------
    uv : (..., 2) array
        Projected coordinates.
    z : (..., ) array
        Camera-space depth of each point (the projective ``w``), useful for
        visibility / in-front-of-camera checks.
    """
    # Fold extrinsics into intrinsics: P = K @ [R | t]  (3x4), so each point
    # only goes through one 3x4 matmul instead of two.
    if extrinsics is not None:
        P = intrinsics @ extrinsics[:3, :4]
        R = P[:, :3]
        t = P[:, 3]
        xyz = transform_points_blas_free(points, R, t)  # (..., 3)
    else:
        xyz = transform_points_blas_free(points, intrinsics)  # (..., 3)
    z = xyz[..., 2]
    uv = xyz[..., :2] / z[..., None]
    return uv, z


def _project_and_sample_depth(
    depth_source: np.ndarray,
    intrinsics_source: np.ndarray,
    depth_target: np.ndarray,
    intrinsics_target: np.ndarray,
    transform_source_to_target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject every pixel of ``depth_source``, transform into the target camera,
    project onto the target image plane and nearest-neighbor sample ``depth_target``.

    Encoding convention for the returned depth maps (caller treats both
    arrays uniformly):

    - ``NaN`` -> unknown / invalid; should be excluded from both numerator
      and denominator of any covisibility-style ratio.
    - ``+inf`` -> known but not covisible (out of frustum, behind camera,
      input was ``+inf``); should be counted in the denominator but never
      in the numerator.
    - finite positive -> regular depth, compare via the caller's tolerance.

    Parameters
    ----------
    depth_source, depth_target : (H, W) arrays
        Camera-space depth (z) for the two views (shapes may differ).
    intrinsics_source, intrinsics_target : (3, 3) arrays
    transform_source_to_target : (4, 4) array
        Rigid transform from source camera frame to target camera frame.

    Returns
    -------
    z_proj : (H_source, W_source) float array
        Depth of each source pixel after transforming into the target camera frame,
        following the NaN / +inf encoding above.
    z_sampled : (H_source, W_source) float array
        Depth read from ``depth_target`` at the projected pixel location
        (nearest-neighbor), following the same encoding. ``z_sampled`` is NaN
        wherever ``z_proj`` is NaN.
    """
    H_source, W_source = depth_source.shape
    H_target, W_target = depth_target.shape

    # NaN in the source depth -> the whole pixel is unknown (NaN propagates).
    # +inf / finite positive -> known source pixel; everything else (<=0, -inf)
    # is also treated as unknown / NaN.
    known_source = depth_source > 0   # excludes NaN, <=0, -inf; includes +inf and finite positive

    z_proj = np.full((H_source, W_source), np.nan, dtype=np.float32)
    z_sampled = np.full((H_source, W_source), np.nan, dtype=np.float32)

    if not np.any(known_source):
        return z_proj, z_sampled

    # Unproject source pixels to source-camera 3D, keep only known ones.
    pts_source_cam = depth_map_to_point_map_blas_free(depth_source, intrinsics_source)  # (H, W, 3)
    pts_source_cam = pts_source_cam[known_source]  # (N, 3)

    # Project into target view via strict matmul (source-cam frame as "world", so
    # the source->target rigid transform plays the role of target extrinsics).
    uv, z_target = project_blas_free(pts_source_cam, intrinsics_target, transform_source_to_target)
    # NOTE: if a source pixel was +inf, pts_source_cam[..., :] = +-inf and z_target is
    # +-inf accordingly. We canonicalise "behind camera / not in front" to +inf
    # ("known but not visible") below.
    in_front = z_target > 0

    # Pixel locations (only meaningful where in_front). Use uv_to_pixel for the
    # canonical [0,1]<->pixel mapping; clip inputs to avoid overflow in inf cases.
    pixel = utils3d.np.uv_to_pixel(np.where(np.isfinite(uv), uv, 0.0), size=(H_target, W_target), pixel_convention='integer-center')
    pixel = np.round(pixel).astype(np.int32)
    ix, iy = pixel[..., 0], pixel[..., 1]
    in_bounds = in_front & (ix >= 0) & (ix < W_target) & (iy >= 0) & (iy < H_target) & np.isfinite(uv).all(axis=-1)

    # Default: known pixel that is out-of-frustum / behind camera / had inf source
    # depth -> "known but not visible" -> +inf.
    z_target_out = np.where(in_front, z_target, np.float32(np.inf)).astype(np.float32)

    sampled = np.full(z_target.shape, np.inf, dtype=np.float32)  # default: known-not-visible
    if np.any(in_bounds):
        s = depth_target[iy[in_bounds], ix[in_bounds]].astype(np.float32)
        # Encode target-depth validity in the same scheme:
        #   target NaN / <=0 / -inf -> unknown -> NaN (drop from both num and denom)
        #   target +inf            -> known but at infinity -> +inf (denom only)
        #   finite positive     -> as-is
        s = np.where(s > 0, s, np.nan)  # NaN, <=0, -inf -> NaN
        sampled[in_bounds] = s

    z_proj[known_source] = z_target_out
    z_sampled[known_source] = sampled

    return z_proj, z_sampled


def covisibility_from_depth_numpy(
    depth_map_1: np.ndarray,
    intrinsics_1: np.ndarray,
    extrinsics_1: np.ndarray,
    depth_map_2: np.ndarray,
    intrinsics_2: np.ndarray,
    extrinsics_2: np.ndarray,
    rel_tol: float = 0.03,
) -> float:
    """Approximate covisibility between two views using only depth + camera params.

    For each view, every pixel with a finite positive depth is unprojected into
    3D, transformed into the other camera, projected to its image plane, and
    its depth is compared (nearest-neighbor sampled) against the other view's
    depth. A pixel is considered covisible when ``|z_proj - z_sampled| /
    z_sampled < rel_tol``. The per-direction ratio is ``#covisible / #valid``;
    the final score is the geometric mean of both directions.

    Parameters
    ----------
    depth_map_1, depth_map_2 : (H, W) arrays
        Camera-space depth (z). Invalidity encoding:
          - ``NaN`` (or any non-positive value): unknown -> excluded from both
            numerator and denominator.
          - ``+inf``: known to be at infinity / not covisible -> counted in
            denominator only.
          - finite positive: regular depth.
    intrinsics_1, intrinsics_2 : (3, 3) arrays
        Camera intrinsics (any convention, as long as it matches the UV space
        used downstream -- normalised [0, 1] for this codebase).
    extrinsics_1, extrinsics_2 : (4, 4) arrays
        World-to-camera transforms.
    rel_tol : float, default 0.03
        Relative depth tolerance for considering a point covisible.

    Returns
    -------
    covisibility : float
        Geometric mean of the two directional covisibility ratios, in [0, 1].
        Returns ``nan`` if either view has zero valid pixels.
    """
    # source -> target camera transforms
    T_1_to_2 = extrinsics_2 @ np.linalg.inv(extrinsics_1)
    T_2_to_1 = extrinsics_1 @ np.linalg.inv(extrinsics_2)

    def _directional_ratio(d_source, K_source, d_target, K_target, T):
        z_proj, z_sampled = _project_and_sample_depth(d_source, K_source, d_target, K_target, T)
        # Per the encoding contract:
        #   NaN in either map -> unknown, drop from both num and denom.
        #   +inf in either map -> known but not visible, counts in denom only.
        #   finite positive   -> compare via rel_tol.
        known = ~(np.isnan(z_proj) | np.isnan(z_sampled))
        n_known = int(known.sum())
        if n_known == 0:
            return None
        both_finite = np.isfinite(z_proj) & np.isfinite(z_sampled)
        with np.errstate(invalid='ignore'):
            rel_err = np.abs(z_proj - z_sampled) / np.maximum(z_sampled, 1e-12)
        visible = both_finite & (rel_err < rel_tol)
        return visible.sum() / n_known

    r12 = _directional_ratio(depth_map_1, intrinsics_1, depth_map_2, intrinsics_2, T_1_to_2)
    r21 = _directional_ratio(depth_map_2, intrinsics_2, depth_map_1, intrinsics_1, T_2_to_1)

    if r12 is None or r21 is None:
        return float('nan')
    return float(math.sqrt(r12 * r21))
