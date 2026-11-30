"""Independent 1280x720 reconstruction video: timeline, bird view, depth and follow view."""

from dataclasses import dataclass
import math
from typing import Iterator

import numpy as np
import torch
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d
from tqdm import trange

from .options import ReconstructionRenderOptions, RenderOptions, ViewMotion
from .camera import animated_camera_extrinsics, compute_scene_center_and_scale, follow_camera_trajectory, harmonic_depth_statistics
from ..torch_utils import to_numpy
from .panels import VideoQueryPanel
from .image import fit_image
from .rendering import render_points, line_overlay


@dataclass
class GaussianCovariances:
    """Volumetric Gaussians, distinct from the legacy 2DGS rotation/scale tuple."""

    covariances: torch.Tensor
    opacities: torch.Tensor


def _overlay_lines(image: torch.Tensor, segments: torch.Tensor, colors: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor, width: float, depth: torch.Tensor | None = None) -> torch.Tensor:
    if not len(segments):
        return image
    overlay, alpha = line_overlay(image.shape[:2], segments, colors, intrinsics, extrinsics, depth, width)
    return overlay * alpha + image * (1 - alpha)


@torch.no_grad()
def render_recon3d(
    points: torch.Tensor,
    colors: torch.Tensor,
    *,
    gaussians: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | GaussianCovariances | None,
    self_points_world: dict[int, torch.Tensor],
    intrinsics: dict[int, torch.Tensor] | None,
    extrinsics: dict[int, torch.Tensor],
    target: int | None,
    input_images: list[np.ndarray],
    depth_maps: list[np.ndarray],
    options: ReconstructionRenderOptions,
    motion: ViewMotion,
    world_up: np.ndarray | None = None,
    ground_grid: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> Iterator[np.ndarray]:
    """Stream CUDA-rendered composites, accepting prepared reconstruction tensors on CPU or CUDA."""
    num_frames = len(input_images)
    if not num_frames or len(depth_maps) != num_frames or set(extrinsics) != set(range(num_frames)):
        raise ValueError('Composite reconstruction requires frame-aligned RGB, depth and camera poses.')
    if not self_points_world or any(source not in extrinsics for source in self_points_world):
        raise ValueError('Composite reconstruction requires valid source frames.')
    if target is not None and target not in extrinsics:
        raise ValueError('Reconstruction target frame is outside the input sequence.')
    for frame, (image, depth) in enumerate(zip(input_images, depth_maps)):
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or image.shape[:2] != depth.shape:
            raise ValueError(f'Frame {frame} requires uint8 RGB and a pixel-aligned depth map.')

    center, bird_scale = compute_scene_center_and_scale(self_points_world, extrinsics)
    follow_scales, scene_scale = harmonic_depth_statistics(depth_maps)
    poses = np.stack([to_numpy(extrinsics[frame]) for frame in range(num_frames)])
    centers = -np.einsum('tji,tj->ti', poses[:, :3, :3], poses[:, :3, 3])
    sources = sorted(set(self_points_world) | ({target} if target is not None else set()))
    bird_anchor = None
    if world_up is None:
        bird_anchor = np.eye(4, dtype=np.float32)
        source_rotations = poses[list(self_points_world), :3, :3]
        bird_anchor[:3, :3] = utils3d.np.kabsch(source_rotations.mean(0))
    bird_options = RenderOptions(zoom=1.5, roll=0., fov=90.)
    bird_motion = ViewMotion(azimuth_range=(-25., 25.), elevation_range=(10., 15.), view_period=90)
    follow_options = RenderOptions(zoom=options.zoom, roll=options.roll, fov=options.fov, follow_smooth_sigma=options.follow_smooth_sigma)
    follow_poses = follow_camera_trajectory(poses, follow_scales, follow_options, motion, world_up=world_up)
    # Frame the scene and the entire camera path together so nearby input cameras stay in front of the bird view.
    center_np = center.cpu().numpy()
    lower = np.minimum(center_np - bird_scale, centers.min(axis=0))
    upper = np.maximum(center_np + bird_scale, centers.max(axis=0))
    center_np = (lower + upper) * .5
    bird_scale = float(np.linalg.norm(upper - lower) * .5)
    # Upload render assets once; retain an existing CUDA device and leave framing-only source maps in place.
    device = points.device if points.is_cuda else torch.device('cuda')
    if not torch.cuda.is_available():
        raise RuntimeError('Reconstruction rendering requires CUDA for point, line and Gaussian rasterization.')
    points, colors = points.to(device), colors.to(device)
    if ground_grid is not None:
        ground_grid = ground_grid[0].to(device), ground_grid[1].to(device)
    if isinstance(gaussians, GaussianCovariances):
        gaussians = GaussianCovariances(gaussians.covariances.to(device), gaussians.opacities.to(device))
    elif gaussians is not None:
        quats, scales, opacities = gaussians
        gaussians = quats.to(device), scales.to(device), opacities.to(device)
    view_sizes = {'bird': (640, 640), 'follow': (600 * options.ssaa, 980 * options.ssaa)}
    view_intrinsics = {name: torch.as_tensor(utils3d.np.intrinsics_from_fov(fov_max=math.radians(90. if name == 'bird' else options.fov), aspect_ratio=size[1] / size[0]), device=points.device) for name, size in view_sizes.items()}
    if gaussians is not None:
        try:
            import gsplat
        except ImportError as exc:
            raise ImportError('Gaussian splatting rendering requires `gsplat>=1.4` (install with `pip install "gsplat>=1.4"` or `pip install -e ".[demo]"`).') from exc

        if not isinstance(gaussians, GaussianCovariances):
            quats, scales, opacities = gaussians
        view_K = {name: utils3d.pt.denormalize_intrinsics(view_intrinsics[name], size)[None] for name, size in view_sizes.items()}
        background_pt = torch.ones((1, 3), device=points.device, dtype=torch.float32)

    def rasterize(name: str, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        size = view_sizes[name]
        need_depth = ground_grid is not None or (options.cameras and name == 'follow')
        if not len(points):
            return points.new_ones((*size, 3)), points.new_full(size, torch.inf) if need_depth else None
        if gaussians is None:
            result = render_points(size, points=points, attributes=colors, point_size=options.point_size * (options.ssaa if name == 'follow' else 1), point_shape='circle', intrinsics=view_intrinsics[name], extrinsics=pose, background=points.new_ones(3), return_depth=need_depth)
            return result['image'], result['depth'] if need_depth else None
        if isinstance(gaussians, GaussianCovariances):
            # Render the full fused volume; expected depth replaces the 2DGS-only median depth.
            image, alpha, _ = gsplat.rasterization(
                means=points, quats=None, scales=None, covars=gaussians.covariances, opacities=gaussians.opacities, colors=colors,
                viewmats=pose[None], Ks=view_K[name],
                width=size[1], height=size[0], render_mode='RGB+ED' if need_depth else 'RGB',
            )
            depth = torch.where(alpha[0, ..., 0] > 1e-3, image[0, ..., 3], torch.inf) if need_depth else None
            # Composite white from alpha; packed gsplat backgrounds have version-dependent batch broadcasting.
            rgb = image[0, ..., :3] + (1 - alpha[0])
            return rgb.float(), depth
        image, alpha, *_, median, _ = gsplat.rasterization_2dgs(
            means=points, quats=quats, scales=scales, opacities=opacities, colors=colors[None],
            viewmats=pose[None], Ks=view_K[name],
            width=size[1], height=size[0], backgrounds=background_pt, render_mode='RGB+D' if need_depth else 'RGB',
        )
        depth = torch.where(alpha[0, ..., 0] > 1e-3, median[0, ..., 0], torch.inf) if need_depth else None
        return image[0, ..., :3].float(), depth

    if options.cameras:
        if intrinsics is None or set(intrinsics) != set(extrinsics):
            raise ValueError('Camera rendering requires intrinsics for every input frame.')
        frustums = {}
        for frame in range(num_frames):
            vertices, edges, _ = utils3d.np.create_camera_frustum_mesh(extrinsics=poses[frame], intrinsics=to_numpy(intrinsics[frame]), depth=options.frustum_depth * scene_scale)
            frustums[frame] = torch.as_tensor(vertices[edges], device=points.device)
        centers_pt = torch.as_tensor(centers, device=points.device)
        full_path = torch.stack((centers_pt[:-1], centers_pt[1:]), dim=1)
        yellow, green, red = [points.new_tensor(color, dtype=torch.float32) for color in ((1., 1., 0., 1.), (.1, 1., 0., 1.), (1., .1, 0., 1.))]

    valid_depths = [np.isfinite(depth) & (depth > 0) for depth in depth_maps]
    near = min(float(depth[valid].min()) for depth, valid in zip(depth_maps, valid_depths) if valid.any())
    far = max(float(depth[valid].max()) for depth, valid in zip(depth_maps, valid_depths) if valid.any())
    far = max(far, near * 1.001)
    inset_width = min(300, max(1, round(108 * input_images[0].shape[1] / input_images[0].shape[0])) + 12)
    panel = VideoQueryPanel((120, 1280 - inset_width), input_images, num_frames, background_color=(240, 240, 240))
    for frame in trange(num_frames, desc='Rendering 3D reconstruction'):
        bird_pose = torch.as_tensor(animated_camera_extrinsics(center_np, bird_scale, bird_anchor, bird_options, bird_motion, frame, 'bird', world_up), device=points.device)
        follow_pose = torch.as_tensor(follow_poses[frame], device=points.device)
        bird, bird_depth = rasterize('bird', bird_pose)
        follow, follow_depth = rasterize('follow', follow_pose)
        if ground_grid is not None:
            bird = _overlay_lines(bird, *ground_grid, view_intrinsics['bird'], bird_pose, 640 / 300, bird_depth)
            follow = _overlay_lines(follow, *ground_grid, view_intrinsics['follow'], follow_pose, options.ssaa, follow_depth)
        if options.cameras:
            # Keep the current-camera dot fixed in output pixels after the 640-to-300 bird resize.
            bird = _overlay_lines(bird, full_path, yellow.expand(len(full_path), 4), view_intrinsics['bird'], bird_pose, options.frustum_line_width)
            bird = render_points(
                view_sizes['bird'], points=centers_pt[frame:frame + 1], attributes=red[None, :3],
                point_size=options.bird_camera_point_size * view_sizes['bird'][0] / 300, point_shape='circle',
                intrinsics=view_intrinsics['bird'], extrinsics=bird_pose, background=bird,
            )['image']
            displayed = sorted(set(sources) | {frame})
            path = torch.stack((centers_pt[displayed[:-1]], centers_pt[displayed[1:]]), dim=1)
            regular_segments, regular_colors = [path], [yellow.expand(len(path), 4)]
            for source in sources:
                if source != frame:
                    regular_segments.append(frustums[source])
                    regular_colors.append((red if source == target else green).expand(len(frustums[source]), 4))
            follow = _overlay_lines(follow, torch.cat(regular_segments), torch.cat(regular_colors), view_intrinsics['follow'], follow_pose, options.frustum_line_width * options.ssaa, follow_depth)
            current = centers_pt[frame] + (frustums[frame] - centers_pt[frame]) * options.current_camera_scale
            follow = _overlay_lines(follow, current, red.expand(len(current), 4), view_intrinsics['follow'], follow_pose, options.frustum_line_width * options.current_camera_line_scale * options.ssaa, follow_depth)

        # Use one clip-wide depth color range and letterbox rather than stretch non-square depth maps.
        depth_image = np.zeros((*depth_maps[frame].shape, 3), dtype=np.uint8)
        if valid_depths[frame].any():
            depth_image = utils3d.np.colorize_depth_map(depth_maps[frame], mask=valid_depths[frame], near=near, far=far)
        canvas = np.full((720, 1280, 3), 245, dtype=np.uint8)
        canvas[6:114, 6:inset_width - 6] = fit_image(input_images[frame], (108, inset_width - 12))
        canvas[:120, inset_width:] = panel.draw(queries=[], self_frames=[frame])
        bird = torch.nn.functional.interpolate(bird.permute(2, 0, 1)[None], size=(300, 300), mode='area')[0].permute(1, 2, 0)
        follow = torch.nn.functional.interpolate(follow.permute(2, 0, 1)[None], size=(600, 980), mode='area')[0].permute(1, 2, 0)
        canvas[120:420, :300] = (bird.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        canvas[420:, :300] = fit_image(depth_image, (300, 300))
        canvas[120:, 300:] = (follow.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        yield canvas