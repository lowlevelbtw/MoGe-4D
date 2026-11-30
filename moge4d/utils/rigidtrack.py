import numpy as np
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d
from typing import *


def get_transformation_map(
    id_map: np.ndarray, 
    *,
    src_ids: np.ndarray | None = None,
    src_transformations: np.ndarray,
    src_extrinsics: np.ndarray | None = None,
    tgt_ids: np.ndarray | None = None,
    tgt_transformations: np.ndarray,
    tgt_extrinsics: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a per-pixel affine map that transports points from the source camera frame
    to the target camera frame, accounting for per-ID rigid / affine motion (RigIDTrack).

    Space conventions
    -----------------
    Three Euclidean spaces are involved, all in a single shared scale (this
    function is metric-agnostic — the caller is responsible for scale consistency
    across all inputs):

    - `canonical`: per-ID object-local rest-pose frame. Each tracked ID `i` has
      its own canonical frame; points in this frame are the ID's reference
      geometry, independent of time/view.
    - `world`: the scene world frame in which extrinsics are defined.
    - `camera`: the per-view camera frame (`X_cam = extrinsics @ X_world`).

    The RigIDTrack convention is:

    - `src_transformations[i]`, `tgt_transformations[i]`: 4x4 affine matrices
      mapping **canonical_i -> world** for ID `i`, at the source / target time
      respectively. These are NOT required to be rigid (SE(3)); they may carry
      arbitrary 3x3 linear parts to model non-rigid deformation of the rest pose
      into world space at that time. (Generated e.g. by
      `scripts/dataset/process_point_tracking.py::solve_transformations_series`,
      which solves "canonical to target" poses per frame.)
    - `src_extrinsics`, `tgt_extrinsics`: 4x4 SE(3) mapping **world -> camera**
      for the source / target view.

    For each pixel `p` with ID `i = id_map[p]`, the returned matrix at `p` is the
    composition

        T(p) = E_tgt @ M_tgt[i] @ M_src[i]^{-1} @ E_src^{-1}        (camera_src -> camera_tgt)

    so that if `X_src` is the 3D location of pixel `p` expressed in the source
    camera frame, then `T(p) @ X_src` is the corresponding 3D location expressed
    in the target camera frame (i.e. the location of the same physical point on
    the (possibly moving / deforming) body at the target time, viewed from the
    target camera).

    Special cases:
    - If `src_extrinsics is None` / `tgt_extrinsics is None`, the corresponding
      side is treated as identity, i.e. `src_transformations` / `tgt_transformations`
      are taken to live directly in (their respective) camera frame rather than
      world.
    - Source == Target (same frame, no motion): pass identical `*_transformations`
      and `*_extrinsics` on both sides; `T(p)` collapses to the identity (up to
      invalid IDs / ill-conditioned poses, which are masked with NaN).

    ID matching
    -----------
    If `src_ids` / `tgt_ids` are provided, transformations are matched by ID via
    set intersection (so `src_transformations[k]` need not align with
    `tgt_transformations[k]`). Pixels whose ID is missing in either side, or
    whose source/target 3x3 linear part is ill-conditioned (cond > 1e3), are
    filled with NaN.

    If both `src_ids` and `tgt_ids` are None, `id_map` is used directly as an
    index into `src_transformations` / `tgt_transformations`, which must then
    have the same length.

    Parameters
    ----------
    id_map: (H, W) int. Per-pixel tracking ID. Use -1 (or any value not in
        `src_ids`/`tgt_ids`) to mark "no ID" — those pixels get NaN.
    src_ids, tgt_ids: (N_src,) / (N_tgt,) int, optional. ID list aligned with
        `src_transformations` / `tgt_transformations`. See "ID matching" above.
    src_transformations, tgt_transformations: (N, 4, 4) or (N, 3, 4) affine
        matrices mapping canonical_i -> world (per ID) at source / target time.
        Not required to be rigid.
    src_extrinsics, tgt_extrinsics: (4, 4) SE(3) mapping world -> camera for
        source / target view. If None, the corresponding `*_transformations`
        are interpreted as already living in that side's camera frame.

    Returns
    -------
    transformation_map: (H, W, 4, 4) float. Per-pixel affine map
        camera_src -> camera_tgt. Pixels with missing / ill-conditioned IDs are
        filled with NaN.
    """
    dtype = src_transformations.dtype
    # Ensure transformations are 4x4
    if src_transformations.shape[1:] == (3, 4):
        src_transformations = np.concatenate([
            src_transformations, 
            np.broadcast_to(np.array([0, 0, 0, 1], dtype=dtype), (src_transformations.shape[0], 1, 4))
        ], axis=1)
    if src_extrinsics is not None:
        src_transformations = src_extrinsics @ src_transformations
    if tgt_transformations.shape[1:] == (3, 4):
        tgt_transformations = np.concatenate([
            tgt_transformations, 
            np.broadcast_to(np.array([0, 0, 0, 1], dtype=dtype), (tgt_transformations.shape[0], 1, 4))
        ], axis=1)
    if tgt_extrinsics is not None:
        tgt_transformations = tgt_extrinsics @ tgt_transformations
    
    # Get transformation indices map
    if src_ids is not None or tgt_ids is not None:
        if src_ids is None:
            src_ids = np.arange(tgt_transformations.shape[0], dtype=np.int32)
        if tgt_ids is None:
            tgt_ids = np.arange(src_transformations.shape[0], dtype=np.int32)
        # Take IDs presented in both src and tgt.
        ids, intersect_src, intersect_tgt = np.intersect1d(src_ids, tgt_ids, assume_unique=True, return_indices=True)
        src_transformations = src_transformations[intersect_src]
        tgt_transformations = tgt_transformations[intersect_tgt]
        # Map each ID in id_map to the corresponding transformation index, or -1 if not found.
        transformation_indices_map = utils3d.np.lookup(ids.astype(np.int32), id_map.astype(np.int32))
    else:
        assert src_transformations.shape[0] == tgt_transformations.shape[0], \
            "src_transformations and tgt_transformations must have the same number of entries if src_ids and tgt_ids are not provided."
        transformation_indices_map = id_map

    # Get transformations for each ID
    tgt_valid = np.linalg.cond(np.nan_to_num(tgt_transformations[:, :3, :3], nan=0.)) < 1e3
    src_valid = np.linalg.cond(np.nan_to_num(src_transformations[:, :3, :3], nan=0.)) < 1e3
    valid = tgt_valid & src_valid
    transformations = np.where(tgt_valid[:, None, None], tgt_transformations, np.eye(4, dtype=dtype)) \
        @ np.linalg.inv(np.where(src_valid[:, None, None], src_transformations, np.eye(4, dtype=dtype)))

    # Get transformations map
    valid_map = (transformation_indices_map >= 0) & valid[np.maximum(transformation_indices_map, 0)]
    transformation_map = transformations[np.maximum(transformation_indices_map, 0)]
    transformation_map[~valid_map] = np.nan

    return transformation_map