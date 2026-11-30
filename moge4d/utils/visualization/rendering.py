"""GPU point/line rasterization with background and scene-depth compositing."""

import math
from typing import Iterable, Literal

import numpy as np
import torch
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d

from .options import PANEL_BACKGROUND_COLOR, RenderOptions


@torch.no_grad()
def make_ground_grid(point_maps: Iterable[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Build dark-gray 1-unit grid lines at the minimum finite world Z, spanning all maps' XY bounds."""
    bounds = []
    for points in point_maps:
        points = points.reshape(-1, 3)
        if not points.numel():
            continue
        finite = torch.isfinite(points).all(dim=-1, keepdim=True)
        bounds.append(torch.stack((torch.where(finite, points, torch.inf).amin(0), torch.where(finite, points, -torch.inf).amax(0))))
    if not bounds:
        raise ValueError('Ground grid requires finite world points.')
    # Reduce each map on-device; transfer only six bounds, not the dense point cloud.
    bounds = torch.stack(bounds)
    lower, upper = torch.stack((bounds[:, 0].amin(0), bounds[:, 1].amax(0))).cpu().tolist()
    if not all(math.isfinite(value) for value in (*lower, *upper)):
        raise ValueError('Ground grid requires finite world points.')
    xmin, ymin = math.floor(lower[0]), math.floor(lower[1])
    xmax, ymax = max(xmin + 1, math.ceil(upper[0])), max(ymin + 1, math.ceil(upper[1]))
    x, y = np.arange(xmin, xmax + 1, dtype=np.float32), np.arange(ymin, ymax + 1, dtype=np.float32)
    vertices = np.empty((len(x) + len(y), 2, 3), dtype=np.float32)
    vertices[:, :, 2] = lower[2]
    vertices[:len(x), :, 0], vertices[:len(x), :, 1] = x[:, None], (ymin, ymax)
    vertices[len(x):, :, 0], vertices[len(x):, :, 1] = (xmin, xmax), y[:, None]
    vertices = torch.as_tensor(vertices, device=bounds.device)
    return vertices, vertices.new_tensor([.25, .25, .25, 1.]).expand(len(vertices), 4)


def render_points(size: tuple[int, int], *, points: torch.Tensor, attributes: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor, point_size: float, point_shape: Literal['triangle', 'square', 'pentagon', 'hexagon', 'circle'] = 'square', background: torch.Tensor | None = None, return_depth: bool = False) -> dict[str, torch.Tensor]:
    rendered = utils3d.pt.rasterize_point_cloud(size, points=points.float(), attributes=attributes.float(), intrinsics=intrinsics.float(), extrinsics=extrinsics.float(), point_sizes=point_size, point_shape=point_shape, return_depth=return_depth)
    if background is not None:
        rendered['image'] = torch.where(rendered['mask'][..., None], rendered['image'], background)
    return rendered


def _camera_viewport(size: tuple[int, int], intrinsics: torch.Tensor) -> tuple[tuple[int, int, int, int], torch.Tensor]:
    height, width = size
    image_height, image_width = max(1, round(height * .8)), max(1, round(width * .8))
    top, left = (height - image_height) // 2, (width - image_width) // 2
    # Apply the exact integer-pixel inset transform to normalized camera coordinates.
    inset = intrinsics.new_tensor([[image_width / width, 0., left / width], [0., image_height / height, top / height], [0., 0., 1.]])
    return (top, left, image_height, image_width), inset @ intrinsics


def _draw_camera_image_border(canvas: torch.Tensor, viewport: tuple[int, int, int, int]) -> None:
    """Draw outside the image on HWC or batched NHWC canvases, clipping to available margins."""
    top, left, height, width = viewport
    canvas_height, canvas_width = canvas.shape[-3:-1]
    bottom, right = top + height, left + width
    canvas[..., max(0, top - 1):top, max(0, left - 1):min(canvas_width, right + 1), :] = 0
    canvas[..., bottom:min(canvas_height, bottom + 1), max(0, left - 1):min(canvas_width, right + 1), :] = 0
    canvas[..., top:bottom, max(0, left - 1):left, :] = 0
    canvas[..., top:bottom, right:min(canvas_width, right + 1), :] = 0


def tracking_point_overlay(image: torch.Tensor, points: torch.Tensor, colors: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor, point_size: float, point_shape: Literal['triangle', 'square', 'pentagon', 'hexagon', 'circle'] = 'circle', visibility: torch.Tensor | None = None) -> torch.Tensor:
    """Overlay black-outlined RGB tracking points on a centered image occupying 80% of each canvas dimension."""
    height, width = image.shape[:2]
    (top, left, image_height, image_width), render_intrinsics = _camera_viewport((height, width), intrinsics)
    background = (image.new_tensor(PANEL_BACKGROUND_COLOR) / 255).expand(height, width, 3).clone()
    background[top:top + image_height, left:left + image_width] = torch.nn.functional.interpolate(image.permute(2, 0, 1)[None], size=(image_height, image_width), mode='area')[0].permute(1, 2, 0)
    # Frame the image before compositing so tracking markers can cover the border.
    _draw_camera_image_border(background, (top, left, image_height, image_width))
    if visibility is not None:
        # Retain out-of-image predictions; visibility only gates occlusion inside the original image.
        projected = (points.float() @ extrinsics[:3, :3].float().mT + extrinsics[:3, 3].float()) @ intrinsics.float().mT
        uv, z = projected[:, :2], projected[:, 2]
        outside = (z > 0) & ((uv < 0) | (uv > z[:, None])).any(dim=-1)
        valid = (visibility > .5) | outside
        points, colors = points[valid], colors[valid]
    if not len(points):
        return background
    # Draw larger black markers first to leave a one-pixel outline around the colored centers.
    background = render_points((height, width), points=points, attributes=torch.zeros_like(colors), intrinsics=render_intrinsics, extrinsics=extrinsics, point_size=point_size + 2., point_shape=point_shape, background=background)['image']
    return render_points((height, width), points=points, attributes=colors, intrinsics=render_intrinsics, extrinsics=extrinsics, point_size=point_size, point_shape=point_shape, background=background)['image']


def line_overlay(size: tuple[int, int], vertices: torch.Tensor, colors: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor, depth: torch.Tensor | None, width: float) -> tuple[torch.Tensor, torch.Tensor]:
    if not len(vertices):
        return colors.new_zeros((*size, 3)), colors.new_zeros((*size, 1))
    rendered = utils3d.pt.rasterize_lines(size, vertices=vertices.float(), lines=None, attributes=colors.float(), attributes_domain='line', intrinsics=intrinsics.float(), extrinsics=extrinsics.float(), line_width=width, return_depth=depth is not None)
    visible = rendered['mask']
    # Compare camera-space depths before alpha blending; PyTorch rasterizers do not accept a depth background.
    if depth is not None:
        visible = visible & (rendered['depth'] < depth)
    return rendered['image'][..., :3], (visible * rendered['image'][..., 3])[..., None]


def camera_trajectory_overlay(images: torch.Tensor, vertices: torch.Tensor, colors: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor, depth: torch.Tensor, width: float) -> torch.Tensor:
    """Overlay shared trails on (N, H, W, 3) camera images inset to 80%, with occlusion only inside the images."""
    height, canvas_width = images.shape[1:3]
    (top, left, image_height, image_width), render_intrinsics = _camera_viewport((height, canvas_width), intrinsics)
    background = (images.new_tensor(PANEL_BACKGROUND_COLOR) / 255).expand_as(images).clone()
    background[:, top:top + image_height, left:left + image_width] = torch.nn.functional.interpolate(images.permute(0, 3, 1, 2), size=(image_height, image_width), mode='area').permute(0, 2, 3, 1)
    # Frame the image before compositing so trajectories can cover the border.
    _draw_camera_image_border(background, (top, left, image_height, image_width))
    # Preserve infinite invalid depths with nearest sampling and leave off-image tracks unoccluded.
    render_depth = depth.new_full((height, canvas_width), torch.inf)
    render_depth[top:top + image_height, left:left + image_width] = torch.nn.functional.interpolate(depth[None, None], size=(image_height, image_width), mode='nearest')[0, 0]
    overlay, alpha = line_overlay((height, canvas_width), vertices, colors, render_intrinsics, extrinsics, render_depth, width)
    return overlay[None] * alpha[None] + background * (1 - alpha[None])


def trajectory_segments(points_world: dict[int, torch.Tensor], valid_masks: dict[int, torch.Tensor], colors: dict[int, torch.Tensor], camera_centers: torch.Tensor, frame_time: float, options: RenderOptions) -> tuple[torch.Tensor, torch.Tensor]:
    """Build fading world-space trails, including a fractional current endpoint."""
    vertices, attributes = [], []
    frame_left = int(math.floor(frame_time))
    fraction = frame_time - frame_left
    nearest = int(math.floor(frame_time + 0.5))
    start = max(0, frame_left - options.trajectory_length)
    if options.trajectory_length == 0 or (frame_left == start and fraction == 0):
        return camera_centers.new_empty((0, 2, 3), dtype=torch.float32), camera_centers.new_empty((0, 4), dtype=torch.float32)
    for source, points in points_world.items():
        trail_points = points[start:frame_left + 1]
        trail_valid = valid_masks[source][start:frame_left + 1]
        trail_cameras = camera_centers[start:frame_left + 1]
        # Keep history at original frame times and append only the interpolated endpoint.
        if fraction:
            endpoint = torch.lerp(trail_points[-1], points[frame_left + 1], fraction)
            trail_points = torch.cat((trail_points, endpoint[None]), dim=0)
            trail_valid = torch.cat((trail_valid, (valid_masks[source][nearest] & torch.isfinite(endpoint).all(dim=-1))[None]), dim=0)
            trail_cameras = torch.cat((trail_cameras, camera_centers[nearest:nearest + 1]), dim=0)
        valid_count = trail_valid.sum(dim=0)
        lower = torch.where(trail_valid[..., None], trail_points, torch.inf).amin(dim=0)
        upper = torch.where(trail_valid[..., None], trail_points, -torch.inf).amax(dim=0)
        extent = (upper - lower).sum(dim=-1)
        distances = (trail_points - trail_cameras[:, None, None]).norm(dim=-1)
        mean_distance = torch.where(trail_valid, distances, 0).sum(dim=0) / valid_count.clamp_min(1)
        motion_ratio = torch.where((valid_count >= 2) & (mean_distance > 1e-6), extent / mean_distance.clamp_min(1e-6), 0)
        motion_alpha = ((motion_ratio - options.motion_threshold_min) / (options.motion_threshold - options.motion_threshold_min)).clamp(0, 1)
        # Select all visible segments together instead of synchronizing one boolean gather per history frame.
        mask = trail_valid[:-1] & trail_valid[1:] & (motion_alpha > 0)
        times = torch.arange(len(trail_points) - 1, device=points.device, dtype=torch.float32) + start
        fade = (1 - (frame_time - times) / options.trajectory_length).clamp_min(0)
        alpha = motion_alpha[None] * (options.trajectory_alpha_min + (1 - options.trajectory_alpha_min) * fade[:, None, None])
        vertices.append(torch.stack((trail_points[:-1][mask], trail_points[1:][mask]), dim=1))
        attributes.append(torch.cat((colors[source].expand(len(mask), *colors[source].shape)[mask], alpha[mask][:, None]), dim=-1))
    if not vertices:
        return camera_centers.new_empty((0, 2, 3), dtype=torch.float32), camera_centers.new_empty((0, 4), dtype=torch.float32)
    return torch.cat(vertices).float(), torch.cat(attributes).float()
