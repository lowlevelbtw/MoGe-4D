"""World-space scene statistics, projection and virtual-camera trajectories."""

import logging
import math
from typing import Literal, Sequence

import numpy as np
import torch
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d

from .options import RenderOptions, ViewMotion


@torch.no_grad()
def compute_scene_center_and_scale(self_points_world: dict[int, torch.Tensor], extrinsics: torch.Tensor | dict[int, torch.Tensor]) -> tuple[torch.Tensor, float]:
    """Compute the weighted world center and mean radius from dense or frame-keyed camera poses."""
    if isinstance(extrinsics, dict):
        if not extrinsics:
            raise ValueError('Scene statistics require at least one camera pose.')
        # Map frame IDs to dense pose rows without assuming contiguous keys or insertion order.
        pose_rows = {frame: row for row, frame in enumerate(extrinsics)}
        self_points_world = {pose_rows[source]: points for source, points in self_points_world.items()}
        extrinsics = torch.stack(list(extrinsics.values()))
    if not self_points_world:
        return extrinsics.new_zeros(3), 1.
    # Accumulate self-query statistics in at least float32, including mixed-precision model outputs.
    dtype = torch.promote_types(torch.float32, extrinsics.dtype)
    for point_map in self_points_world.values():
        dtype = torch.promote_types(dtype, point_map.dtype)
    self_points_world = {source: point_map.to(dtype=dtype) for source, point_map in self_points_world.items()}
    extrinsics = extrinsics.to(dtype=dtype)
    points = torch.cat([point_map.reshape(-1, 3) for point_map in self_points_world.values()])
    # Measure distance in world space instead of materializing camera-space point maps.
    camera_centers = -torch.einsum('tji,tj->ti', extrinsics[:, :3, :3], extrinsics[:, :3, 3])
    distances = torch.cat([(point_map - camera_centers[source]).norm(dim=-1).reshape(-1) for source, point_map in self_points_world.items()])
    valid = torch.isfinite(points).all(dim=-1) & torch.isfinite(distances) & (distances > 1e-6)
    points = points[valid]
    if points.shape[0] == 0:
        return extrinsics.new_zeros(3), 1.
    weights = distances[valid].reciprocal()
    weights /= weights.sum()
    center = torch.einsum('n,ni->i', weights, points)
    points -= center
    scale = torch.dot(weights, points.norm(dim=-1)).item()
    return center, 1. if scale <= 1e-6 else scale


def apply_camera_roll(extrinsics: np.ndarray, roll: float) -> np.ndarray:
    if roll == 0:
        return extrinsics
    # Rotate camera-space XY; positive roll turns the rendered image clockwise because Y points down.
    angle = math.radians(roll)
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]], dtype=extrinsics.dtype)
    result = extrinsics.copy()
    result[:3] = rotation @ extrinsics[:3]
    return result


def bird_camera_extrinsics(center_world: np.ndarray, scene_scale: float, anchor_extrinsics: np.ndarray | None, options: RenderOptions, world_up: np.ndarray | None = None) -> np.ndarray:
    """Orbit fixed world axes when anchor_extrinsics is None; otherwise orbit relative to the supplied camera."""
    azimuth, elevation = math.radians(options.azimuth), math.radians(options.elevation)
    radius = options.zoom * scene_scale
    if anchor_extrinsics is None:
        offset = radius * np.array([math.sin(azimuth) * math.cos(elevation), -math.cos(azimuth) * math.cos(elevation), math.sin(elevation)])
        up = np.array([0., 0., 1.])
    else:
        # Keep camera-relative orbits for follow views and unaligned baseline worlds.
        offset = radius * np.array([math.sin(azimuth) * math.cos(elevation), -math.sin(elevation), -math.cos(azimuth) * math.cos(elevation)])
        camera_to_world = anchor_extrinsics[:3, :3].T
        if world_up is not None:
            up = np.asarray(world_up, dtype=np.float32)
            if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-6:
                raise ValueError('World up must be a finite nonzero 3-vector.')
            up = up / np.linalg.norm(up)
            forward = camera_to_world[:, 2] - np.dot(camera_to_world[:, 2], up) * up
            if np.linalg.norm(forward) < 1e-6:
                forward = np.cross(up, camera_to_world[:, 0])
            right = np.cross(forward, up)
            right /= np.linalg.norm(right)
            camera_to_world = np.stack((right, -up, np.cross(up, right)), axis=-1)
        offset = camera_to_world @ offset
        up = camera_to_world @ np.array([0., -1., 0.])
    camera = utils3d.np.extrinsics_look_at(center_world + offset, center_world, up).astype(np.float32)
    return apply_camera_roll(camera, options.roll)


def animated_camera_extrinsics(center_world: np.ndarray, scene_scale: float, anchor_extrinsics: np.ndarray | None, options: RenderOptions, motion: ViewMotion, frame: float, view_mode: Literal['bird', 'follow'], world_up: np.ndarray | None = None) -> np.ndarray:
    if view_mode == 'follow':
        if anchor_extrinsics is None:
            raise ValueError('Follow views require an anchor camera.')
        # Place the follow look-at point one supplied depth scale ahead of the input camera.
        center_world = anchor_extrinsics[:3, :3].T @ (np.array([0., 0., scene_scale]) - anchor_extrinsics[:3, 3])
    elif view_mode != 'bird':
        raise ValueError(f'Unknown view mode: {view_mode}')
    return bird_camera_extrinsics(center_world, scene_scale, anchor_extrinsics, motion.at_frame(options, frame), world_up)


def harmonic_depth_statistics(depths: Sequence[np.ndarray], sky_masks: Sequence[np.ndarray] | None = None, sky_threshold: float = .5) -> tuple[np.ndarray, float]:
    """Return per-frame and all-pixel harmonic depths, interpolating only missing frame values."""
    if not len(depths) or (sky_masks is not None and len(sky_masks) != len(depths)):
        raise ValueError('Follow depth statistics require nonempty, frame-aligned depth and sky maps.')
    scales = np.full(len(depths), np.nan, dtype=np.float64)
    counts = np.zeros(len(depths), dtype=np.float64)
    for frame, depth in enumerate(depths):
        valid = np.isfinite(depth) & (depth > 0)
        if sky_masks is not None:
            if sky_masks[frame].shape != depth.shape:
                raise ValueError(f'Follow sky/depth shapes differ at frame {frame}.')
            valid &= sky_masks[frame] <= sky_threshold
        if valid.any():
            values = depth[valid].astype(np.float64)
            # Normalize reciprocals by the minimum to avoid overflow for very small depths.
            minimum = values.min()
            scales[frame] = minimum / np.mean(minimum / values)
            counts[frame] = values.size
    valid = np.isfinite(scales) & (scales > 0)
    if not valid.any():
        raise ValueError('Cannot build follow trajectory: no finite positive non-sky depth in any frame.')
    # Weight frame harmonic means by valid pixel counts before filling missing frames.
    minimum = scales[valid].min()
    weights = counts[valid] / counts[valid].sum()
    scene_scale = float(minimum / np.dot(weights, minimum / scales[valid]))
    if not valid.all():
        missing = np.flatnonzero(~valid)
        logging.getLogger(__name__).warning('Interpolating follow depth scale for frames without valid non-sky depth: %s; endpoints use the nearest valid frame.', missing.tolist())
        scales[missing] = np.interp(missing, np.flatnonzero(valid), scales[valid])
    return scales, scene_scale


def smooth_camera_extrinsics(extrinsics: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-smooth world camera centers and project averaged rotations onto SO(3)."""
    if sigma <= 0 or len(extrinsics) < 2:
        return extrinsics
    rotations = extrinsics[:, :3, :3].transpose(0, 2, 1)
    centers = -np.einsum('nij,nj->ni', rotations, extrinsics[:, :3, 3])
    radius = max(1, math.ceil(3 * sigma))
    smoothed = np.broadcast_to(np.eye(4, dtype=extrinsics.dtype), extrinsics.shape).copy()
    for frame in range(len(extrinsics)):
        lo, hi = max(0, frame - radius), min(len(extrinsics), frame + radius + 1)
        weights = np.exp(-.5 * ((np.arange(lo, hi) - frame) / sigma) ** 2)
        weights /= weights.sum()
        center = (weights[:, None] * centers[lo:hi]).sum(0)
        rotation = utils3d.np.kabsch((weights[:, None, None] * rotations[lo:hi]).sum(0)).T
        smoothed[frame, :3, :3] = rotation
        smoothed[frame, :3, 3] = -rotation @ center
    return smoothed


def follow_camera_trajectory(extrinsics: np.ndarray, depth_scales: np.ndarray, options: RenderOptions, motion: ViewMotion, frame_interp: int = 1, world_up: np.ndarray | None = None) -> np.ndarray:
    """Generate depth-scaled virtual poses, then smooth on the output timeline."""
    if len(extrinsics) == 0 or depth_scales.shape != (len(extrinsics),) or not np.all(np.isfinite(depth_scales) & (depth_scales > 0)):
        raise ValueError('Follow trajectory requires one finite positive depth scale per camera.')
    if frame_interp < 1:
        raise ValueError('frame_interp must be positive.')
    times = np.arange((len(extrinsics) - 1) * frame_interp + 1) / frame_interp
    if frame_interp > 1 and len(extrinsics) > 1:
        from scipy.spatial.transform import Rotation, Slerp

        # Interpolate input poses and depths before generating virtual camera positions.
        rotations = Slerp(np.arange(len(extrinsics)), Rotation.from_matrix(extrinsics[:, :3, :3]))(times).as_matrix()
        centers = -np.einsum('tji,tj->ti', extrinsics[:, :3, :3], extrinsics[:, :3, 3])
        centers = np.stack([np.interp(times, np.arange(len(extrinsics)), centers[:, axis]) for axis in range(3)], axis=-1)
        anchors = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
        anchors[:, :3, :3] = rotations
        anchors[:, :3, 3] = -np.einsum('tij,tj->ti', rotations, centers)
        scales = np.interp(times, np.arange(len(extrinsics)), depth_scales)
    else:
        anchors, scales = extrinsics, depth_scales
    poses = np.stack([animated_camera_extrinsics(np.zeros(3), float(scale), anchor, options, motion, float(time), 'follow', world_up) for anchor, scale, time in zip(anchors, scales, times)])
    poses = smooth_camera_extrinsics(poses, options.follow_smooth_sigma * frame_interp)
    if world_up is not None:
        # Restore the prescribed horizon after rotation smoothing, then apply only the explicit render roll.
        for index, pose in enumerate(poses):
            eye = -pose[:3, :3].T @ pose[:3, 3]
            poses[index] = apply_camera_roll(utils3d.np.extrinsics_look_at(eye, eye + pose[2, :3], world_up), options.roll)
    return poses
