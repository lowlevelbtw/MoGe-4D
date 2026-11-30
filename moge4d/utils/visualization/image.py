"""Color mapping, shading and image conversion/resizing primitives."""

from typing import Sequence, Tuple

import math
from functools import lru_cache

import numpy as np
import torch
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d
import matplotlib
import cv2
from ..geometry_numpy import norm3, dot3


def colorize_depth_affine(depth: np.ndarray, mask: np.ndarray = None, cmap: str = 'Spectral') -> np.ndarray:
    if mask is not None:
        depth = np.where(mask, depth, np.nan)

    min_depth, max_depth = np.nanquantile(depth, 0.001), np.nanquantile(depth, 0.999)
    depth = (depth - min_depth) / (max_depth - min_depth)
    colored = np.nan_to_num(matplotlib.colormaps[cmap](depth)[..., :3], 0)
    colored = np.ascontiguousarray((colored.clip(0, 1) * 255).astype(np.uint8))
    return colored


def colorize_disparity(disparity: np.ndarray, mask: np.ndarray = None, normalize: bool = True, cmap: str = 'Spectral') -> np.ndarray:
    if mask is not None:
        disparity = np.where(mask, disparity, np.nan)
    
    if normalize:
        min_disp, max_disp = np.nanquantile(disparity, 0.001), np.nanquantile(disparity, 0.999)
        disparity = (disparity - min_disp) / (max_disp - min_disp)
    colored = np.nan_to_num(matplotlib.colormaps[cmap](1.0 - disparity)[..., :3], 0)
    colored = np.ascontiguousarray((colored.clip(0, 1) * 255).astype(np.uint8))
    return colored


def colorize_mask(mask: np.ndarray, valid: np.ndarray | None = None, color_true: Tuple[int, int, int] = (0, 255, 0), color_false: Tuple[int, int, int] = (255, 0, 0)) -> np.ndarray:
    colored = np.where(mask[..., None], np.array(color_true, dtype=np.uint8), np.array(color_false, dtype=np.uint8))
    if valid is not None:
        colored = np.where(valid[..., None], colored, 0)
    return colored


def colorize_layers(layers: np.ndarray, mask: np.ndarray = None) -> np.ndarray:
    # FG: red (1, 0, 0); BG: blue (0, 0, 1); other: yellow (1, 1, 0)
    if layers.shape[-1] == 2:
        layers = np.concatenate([layers[..., :1], np.zeros_like(layers[..., :1]), layers[..., 1:]], axis=-1)
    colored = np.where(mask[..., None], (layers.clip(0, 1) * 255).astype(np.uint8), 0)
    return colored


def colorize_error_map(error_map: np.ndarray, mask: np.ndarray = None, cmap: str = 'plasma', value_range: Tuple[float, float] = None):
    vmin, vmax = value_range if value_range is not None else (np.nanmin(error_map), np.nanmax(error_map))
    cmap = matplotlib.colormaps[cmap]
    colorized_error_map = cmap(((error_map - vmin) / (vmax - vmin)).clip(0, 1))[..., :3]
    if mask is not None:
        colorized_error_map = np.where(mask[..., None], colorized_error_map, 0)
    colorized_error_map = np.ascontiguousarray((colorized_error_map.clip(0, 1) * 255).astype(np.uint8))
    return colorized_error_map


def colorize_uv(uv: np.ndarray, mask: np.ndarray = None, *, hue_cycles: float = 1.0) -> np.ndarray:
    # High-contrast 2D mapping: hue cycles with u across the full spectrum,
    # brightness ramps with v, saturation stays maxed -> vivid, distinct colors.
    # `hue_cycles` repeats the hue spectrum that many times from one side to the
    # other, so neighbouring regions differ more in color (easier to tell apart).
    u, v = uv[..., 0], uv[..., 1]
    hue = ((u * hue_cycles) % 1.0) * 179.0
    sat = np.full_like(hue, 255.0)
    val = 120.0 + (1.0 - np.clip(v, 0.0, 1.0)) * 135.0
    hsv = np.stack([hue, sat, val], axis=-1).clip(0, 255).astype(np.uint8)
    colored = cv2.cvtColor(hsv.reshape(-1, 1, 3), cv2.COLOR_HSV2RGB).reshape(*u.shape, 3)
    if mask is not None:
        colored = np.where(mask[..., None], colored, 0)
    return colored


@lru_cache(maxsize=1)
def _trajectory_noise_coefficients() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Share deterministic low/mid-frequency noise across backends without touching global RNG state."""
    rng = np.random.default_rng(731)
    # Spread directions across a rotated Fibonacci sphere instead of clustering random wave normals.
    z = 1 - 2 * (np.arange(16) + .5) / 16
    angle = np.arange(16) * (math.pi * (3 - math.sqrt(5)))
    radius = np.sqrt(1 - z * z)
    directions = np.stack((radius * np.cos(angle), radius * np.sin(angle), z))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    frequencies = (rotation @ directions) * (2 * math.pi * rng.uniform(.65, 1.35, size=16))
    phases = rng.uniform(-math.pi, math.pi, size=16)
    weights = rng.choice([-1., 1.], size=(16, 3)) / 4
    return frequencies.astype(np.float32), phases.astype(np.float32), weights.astype(np.float32)


def colorize_trajectories(points_world: Sequence[np.ndarray], *, period: float) -> np.ndarray:
    """Color trajectories sampled at shared times from world points [(..., 3), ...].

    Return fixed RGB uint8 colors (..., 3); nonfinite trajectories are black.
    Sample one fixed spatial field at first / period + .35 * tanh(weighted mean
    displacement / period), with normalized temporal weights proportional to 1..T.
    Period is shared across calls; the bounded displacement preserves anchor diversity.
    """
    if len(points_world) == 0 or not np.isfinite(period) or period <= 0:
        raise ValueError('Expected at least one frame and a finite positive period.')
    point_shape = points_world[0].shape
    if not point_shape or point_shape[-1] != 3:
        raise ValueError('World points must have shape (..., 3).')
    valid = np.isfinite(points_world[0]).all(axis=-1)
    first = np.where(valid[..., None], points_world[0], 0).astype(np.float32)
    displacement = np.zeros(point_shape, dtype=np.float32)
    weight_sum = len(points_world) * (len(points_world) + 1) / 2

    # Accumulate order-sensitive displacement in XYZ space without stacking frames or averaging noise.
    for frame_index in range(1, len(points_world)):
        frame_points = points_world[frame_index]
        if frame_points.shape != point_shape:
            raise ValueError('All frames must have the same point shape and correspondence order.')
        frame_valid = np.isfinite(frame_points).all(axis=-1)
        valid &= frame_valid
        delta = np.where(frame_valid[..., None], frame_points, 0).astype(np.float32) - first
        displacement += delta * ((frame_index + 1) / weight_sum / period)

    # Bound motion's contribution to the anchor, then evaluate the Fourier field only once.
    descriptor = first / period + .35 * np.tanh(displacement)
    frequencies, phases, weights = _trajectory_noise_coefficients()
    features = descriptor @ frequencies
    features += phases
    np.sin(features, out=features)
    noise = np.tanh(features @ weights)

    # Keep bright, saturated colors without discontinuous hashing or per-source normalization.
    hsv = np.empty((*point_shape[:-1], 3), dtype=np.float32)
    hsv[..., 0] = (.5 + .48 * noise[..., 0]) * 360
    hsv[..., 1] = .85 + .1 * noise[..., 1]
    hsv[..., 2] = .9 + .1 * noise[..., 2]
    if hsv.size == 0:
        return np.empty(hsv.shape, dtype=np.uint8)
    colored = cv2.cvtColor(hsv.reshape(-1, 1, 3), cv2.COLOR_HSV2RGB).reshape(hsv.shape)
    colored = np.rint(colored.clip(0, 1) * 255).astype(np.uint8)
    return np.where(valid[..., None], colored, 0)


def colorize_trajectories_pt(points_world: Sequence[torch.Tensor], *, period: float) -> torch.Tensor:
    """Return fixed float32 RGB colors (..., 3) in [0, 1] on the input device.

    Frames share shape (..., 3), device and correspondence order. Period is a
    shared smooth-noise scale in world units; any nonfinite trajectory receives black.
    Match the NumPy anchor plus bounded, time-weighted displacement descriptor,
    evaluating the fixed spatial field once with O(points) auxiliary memory.
    """
    if len(points_world) == 0 or not math.isfinite(period) or period <= 0:
        raise ValueError('Expected at least one frame and a finite positive period.')
    point_shape = points_world[0].shape
    if not point_shape or point_shape[-1] != 3:
        raise ValueError('World points must have shape (..., 3).')
    device = points_world[0].device
    valid = torch.isfinite(points_world[0]).all(dim=-1)
    first = torch.where(valid[..., None], points_world[0].float(), 0.)
    displacement = torch.zeros(point_shape, dtype=torch.float32, device=device)
    weight_sum = len(points_world) * (len(points_world) + 1) / 2

    # Accumulate order-sensitive displacement on narrow XYZ inputs with no temporal feature stack.
    for frame_index in range(1, len(points_world)):
        frame_points = points_world[frame_index]
        if frame_points.shape != point_shape:
            raise ValueError('All frames must have the same point shape and correspondence order.')
        if frame_points.device != device:
            raise ValueError('All frames must be on the same device.')
        frame_valid = torch.isfinite(frame_points).all(dim=-1)
        valid &= frame_valid
        delta = torch.where(frame_valid[..., None], frame_points.float(), 0.) - first
        displacement.add_(delta, alpha=(frame_index + 1) / weight_sum / period)

    # Evaluate the field once at the bounded descriptor, reusing the Fourier buffer for sine.
    descriptor = first / period + .35 * displacement.tanh()
    frequencies, phases, weights = [torch.as_tensor(array, device=device) for array in _trajectory_noise_coefficients()]
    features = descriptor @ frequencies
    features.add_(phases).sin_()
    noise = (features @ weights).tanh()

    # Convert the same bounded noise channels to HSV/RGB as the NumPy implementation.
    hue = (.5 + .48 * noise[..., 0]) * 6
    saturation = .85 + .1 * noise[..., 1]
    value = .9 + .1 * noise[..., 2]
    offsets = torch.tensor([0.0, 4.0, 2.0], dtype=torch.float32, device=device)
    colored = ((hue[..., None] + offsets).remainder(6) - 3).abs().sub(1).clamp(0, 1)
    colored = (colored * saturation[..., None] + 1 - saturation[..., None]) * value[..., None]
    return torch.where(valid[..., None], colored.clamp(0, 1), 0)


def visualize_correspondence(source_image: np.ndarray, target_image: np.ndarray, correspondence_map: np.ndarray, num_samples: int = 50, mask: np.ndarray = None) -> np.ndarray:
    source_h, source_w = source_image.shape[:2]
    target_h, target_w = target_image.shape[:2]
    
    if target_h != source_h:
        target_image = cv2.resize(target_image, (round(target_w * source_h / target_h), source_h), interpolation=cv2.INTER_LINEAR)
        target_h, target_w = target_image.shape[:2]

    out_image = np.ascontiguousarray(np.concatenate([source_image, target_image], axis=1))
    
    source_uv = utils3d.np.uv_map(source_h, source_w).reshape(-1, 2)  # (N, 2)
    tgt_uv = correspondence_map.reshape(-1, 2)              # (N, 2)
    valid = (tgt_uv[:, 0] >= 0) & (tgt_uv[:, 0] <= 1) & (tgt_uv[:, 1] >= 0) & (tgt_uv[:, 1] <= 1)
    if mask is not None:
        valid = valid & mask.reshape(-1)

    source_uv = source_uv[valid]
    tgt_uv = tgt_uv[valid]

    sample_indices = np.random.choice(source_uv.shape[0], size=min(num_samples, source_uv.shape[0]), replace=False)

    for idx in sample_indices:
        line_color = np.random.randint(0, 256, size=3).tolist()
        cv2.line(
            out_image,
            (round(source_uv[idx, 0] * source_w), round(source_uv[idx, 1] * source_h)),
            (round(source_w + tgt_uv[idx, 0] * target_w), round(tgt_uv[idx, 1] * target_h)),
            color=line_color,
            thickness=1
        )

    return out_image


def simple_shading_numpy(
    normal_dir: np.ndarray,
    light_dir: np.ndarray,
    view_dir: np.ndarray,
    albedo: np.ndarray | Tuple[float, float, float] = (1.0, 1.0, 1.0),
    metallic: np.ndarray | float = 0.2,
    roughness: np.ndarray | float = 0.5,
    light_color: np.ndarray | Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ambient: np.ndarray | float = 0.2,
    light_intensity: np.ndarray | float = 1.5,
) -> np.ndarray:
    normal_dir = np.asarray(normal_dir, dtype=np.float32)
    light_dir = np.asarray(light_dir, dtype=np.float32)
    view_dir = np.asarray(view_dir, dtype=np.float32)
    albedo = np.asarray(albedo, dtype=np.float32)
    metallic = np.asarray(metallic, dtype=np.float32)
    roughness = np.asarray(roughness, dtype=np.float32).clip(1e-3, 1.0)
    light_color = np.asarray(light_color, dtype=np.float32)
    ambient = np.asarray(ambient, dtype=np.float32)
    light_intensity = np.asarray(light_intensity, dtype=np.float32)

    def _normalize(vector: np.ndarray) -> np.ndarray:
        return vector / norm3(vector)[..., None].clip(1e-6)

    n = _normalize(normal_dir)
    l = _normalize(light_dir)
    v = _normalize(view_dir)
    h = _normalize(l + v)

    n_dot_l = np.clip(dot3(n, l)[..., None], 0.0, 1.0)
    n_dot_v = np.clip(dot3(n, v)[..., None], 0.0, 1.0)
    n_dot_h = np.clip(dot3(n, h)[..., None], 0.0, 1.0)
    v_dot_h = np.clip(dot3(v, h)[..., None], 0.0, 1.0)

    metallic = metallic[..., None]
    roughness = roughness[..., None]

    f0 = 0.04 * (1.0 - metallic) + albedo * metallic

    alpha = roughness * roughness
    alpha2 = alpha * alpha
    denom = (n_dot_h * n_dot_h) * (alpha2 - 1.0) + 1.0
    distribution = alpha2 / (np.pi * denom * denom + 1e-6)

    k = (roughness + 1.0) ** 2 / 8.0
    geometry_l = n_dot_l / (n_dot_l * (1.0 - k) + k + 1e-6)
    geometry_v = n_dot_v / (n_dot_v * (1.0 - k) + k + 1e-6)
    geometry = geometry_l * geometry_v

    fresnel = f0 + (1.0 - f0) * (1.0 - v_dot_h) ** 5
    specular = (distribution * geometry) * fresnel / (4.0 * n_dot_l * n_dot_v + 1e-6)

    diffuse = (1.0 - metallic) * albedo / np.pi
    radiance = light_color * light_intensity

    color = (diffuse + specular) * radiance * n_dot_l + ambient * albedo
    return color.clip(0.0, 1.0)


def simple_shading_torch(
    normal_dir: torch.Tensor,
    light_dir: torch.Tensor,
    view_dir: torch.Tensor,
    albedo: torch.Tensor | Tuple[float, float, float] = (1.0, 1.0, 1.0),
    metallic: torch.Tensor | float = 0.2,
    roughness: torch.Tensor | float = 0.5,
    light_color: torch.Tensor | Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ambient: torch.Tensor | float = 0.2,
    light_intensity: torch.Tensor | float = 1.5,
) -> torch.Tensor:
    device, dtype = normal_dir.device, normal_dir.dtype

    def _as_tensor(x) -> torch.Tensor:
        return torch.as_tensor(x, device=device, dtype=dtype)

    normal_dir = _as_tensor(normal_dir)
    light_dir = _as_tensor(light_dir)
    view_dir = _as_tensor(view_dir)
    albedo = _as_tensor(albedo)
    metallic = _as_tensor(metallic)
    roughness = _as_tensor(roughness).clamp(1e-3, 1.0)
    light_color = _as_tensor(light_color)
    ambient = _as_tensor(ambient)
    light_intensity = _as_tensor(light_intensity)

    n = torch.nn.functional.normalize(normal_dir, dim=-1, eps=1e-6)
    l = torch.nn.functional.normalize(light_dir, dim=-1, eps=1e-6)
    v = torch.nn.functional.normalize(view_dir, dim=-1, eps=1e-6)
    h = torch.nn.functional.normalize(l + v, dim=-1, eps=1e-6)

    n_dot_l = (n * l).sum(-1, keepdim=True).clamp(0.0, 1.0)
    n_dot_v = (n * v).sum(-1, keepdim=True).clamp(0.0, 1.0)
    n_dot_h = (n * h).sum(-1, keepdim=True).clamp(0.0, 1.0)
    v_dot_h = (v * h).sum(-1, keepdim=True).clamp(0.0, 1.0)

    metallic = metallic[..., None]
    roughness = roughness[..., None]

    f0 = 0.04 * (1.0 - metallic) + albedo * metallic

    alpha = roughness * roughness
    alpha2 = alpha * alpha
    denom = (n_dot_h * n_dot_h) * (alpha2 - 1.0) + 1.0
    distribution = alpha2 / (math.pi * denom * denom + 1e-6)

    k = (roughness + 1.0) ** 2 / 8.0
    geometry_l = n_dot_l / (n_dot_l * (1.0 - k) + k + 1e-6)
    geometry_v = n_dot_v / (n_dot_v * (1.0 - k) + k + 1e-6)
    geometry = geometry_l * geometry_v

    fresnel = f0 + (1.0 - f0) * (1.0 - v_dot_h) ** 5
    specular = (distribution * geometry) * fresnel / (4.0 * n_dot_l * n_dot_v + 1e-6)

    diffuse = (1.0 - metallic) * albedo / math.pi
    radiance = light_color * light_intensity

    color = (diffuse + specular) * radiance * n_dot_l + ambient * albedo
    return color.clamp(0.0, 1.0)


def to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize an arbitrary image to a contiguous uint8 RGB array."""
    if np.issubdtype(image.dtype, np.floating):
        image = (image.clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
    else:
        image = image.astype(np.uint8)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.shape[-1] == 4:
        image = image[..., :3]
    return np.ascontiguousarray(image)


def crop_to_fill(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Center-crop to the requested aspect ratio, then resize without stretching."""
    import cv2

    height, width = size
    source_h, source_w = image.shape[:2]
    if min(height, width, source_h, source_w) <= 0:
        raise ValueError('Crop and image dimensions must be positive.')
    crop_w = min(source_w, max(1, round(source_h * width / height)))
    crop_h = min(source_h, max(1, round(source_w * height / width)))
    left, top = (source_w - crop_w) // 2, (source_h - crop_h) // 2
    return cv2.resize(image[top:top + crop_h, left:left + crop_w], (width, height), interpolation=cv2.INTER_AREA)


def fit_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Fit an image with aspect-preserving resizing and centered padding."""
    height, width = size
    scale = min(height / image.shape[0], width / image.shape[1])
    target_height, target_width = max(1, round(image.shape[0] * scale)), max(1, round(image.shape[1] * scale))
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    top, left = (height - target_height) // 2, (width - target_width) // 2
    canvas[top:top + target_height, left:left + target_width] = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)
    return canvas
