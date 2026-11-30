import os
import json
import time
import random
from typing import *
import itertools
from numbers import Number
import io

import numpy as np
import cv2
from PIL import Image
import torch
import torchvision.transforms.v2.functional as TF
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d
from scipy.signal import fftconvolve

from ..utils.geometry_numpy import harmonic_mean_numpy, norm3, depth_occlusion_edge_numpy


def rectify_perspective(
    intrinsics: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rectify the tile-shifted perspective intrinsics to a centered one. 
    Return the new intrinsics and the rotation matrix for homography warping.
    """
    aspect = intrinsics[1, 1] / intrinsics[0, 0]
    direction = utils3d.np.unproject_cv(np.array([[0.5, 0.5]], dtype=np.float32), np.array([1.0], dtype=np.float32), intrinsics=intrinsics)[0]
    R = utils3d.rotation_matrix_from_vectors(direction, np.array([0, 0, 1], dtype=np.float32))

    # shrink the target view to fit into the warped image
    corners = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float32)
    corners = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1) @ (np.linalg.inv(intrinsics).T @ R.T)   # corners in viewport's camera plane
    corners = corners[:, :2] / corners[:, 2:3]
    horizontal, vertical = float('inf'), float('inf')
    for i in range(4):
        intersection, _ = utils3d.np.ray_intersection(
            np.array([0., 0.]), np.array([[aspect, 1.0], [aspect, -1.0]]),
            corners[i - 1], corners[i] - corners[i - 1],
        )
        horizontal, vertical = min(horizontal, 2 * np.abs(intersection[:, 0]).min()), min(vertical, 2 * np.abs(intersection[:, 1]).min())
    
    # obtain the target intrinsics
    fx, fy = 1 / horizontal, 1 / vertical
    new_intrinsics = utils3d.np.intrinsics_from_focal_center(fx, fy, 0.5, 0.5).astype(np.float32)
    return new_intrinsics, R


def sample_perspective(
    src_intrinsics: np.ndarray, 
    tgt_aspect: float, 
    center_augmentation: float, 
    fov_range_absolute: Tuple[float, float], 
    fov_range_relative: Tuple[float, float], 
    rng: np.random.Generator = None
):  
    raw_horizontal, raw_vertical = abs(1.0 / src_intrinsics[0, 0]), abs(1.0 / src_intrinsics[1, 1])
    raw_fov_x, raw_fov_y = utils3d.np.intrinsics_to_fov(src_intrinsics)

    # 1. set target fov
    fov_range_absolute_min, fov_range_absolute_max = fov_range_absolute
    fov_range_relative_min, fov_range_relative_max = fov_range_relative
    tgt_fov_x_min = min(fov_range_relative_min * raw_fov_x, utils3d.focal_to_fov(utils3d.fov_to_focal(fov_range_relative_min * raw_fov_y) / tgt_aspect))
    tgt_fov_x_max = min(fov_range_relative_max * raw_fov_x, utils3d.focal_to_fov(utils3d.fov_to_focal(fov_range_relative_max * raw_fov_y) / tgt_aspect))
    tgt_fov_x_min, tgt_fov_max = max(np.deg2rad(fov_range_absolute_min), tgt_fov_x_min), min(np.deg2rad(fov_range_absolute_max), tgt_fov_x_max)
    tgt_fov_x = rng.uniform(min(tgt_fov_x_min, tgt_fov_x_max), tgt_fov_x_max)
    tgt_fov_y = utils3d.focal_to_fov(utils3d.np.fov_to_focal(tgt_fov_x) * tgt_aspect)

    # 2. set target image center (principal point) and the corresponding z-direction in raw camera space
    center_dtheta = center_augmentation * rng.uniform(-0.5, 0.5) * (raw_fov_x - tgt_fov_x)
    center_dphi = center_augmentation * rng.uniform(-0.5, 0.5) * (raw_fov_y - tgt_fov_y)
    cu, cv = 0.5 + 0.5 * np.tan(center_dtheta) / np.tan(raw_fov_x / 2), 0.5 + 0.5 *  np.tan(center_dphi) / np.tan(raw_fov_y / 2)
    direction = utils3d.unproject_cv(np.array([[cu, cv]], dtype=np.float32), np.array([1.0], dtype=np.float32), intrinsics=src_intrinsics)[0]
    
    # 3. obtain the rotation matrix for homography warping (new_ext = R * old_ext)
    R = utils3d.rotation_matrix_from_vectors(direction, np.array([0, 0, 1], dtype=np.float32))

    # 4. shrink the target view to fit into the warped image
    corners = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float32)
    corners = np.concatenate([corners, np.ones((4, 1), dtype=np.float32)], axis=1) @ (np.linalg.inv(src_intrinsics).T @ R.T)   # corners in viewport's camera plane
    corners = corners[:, :2] / corners[:, 2:3]
    tgt_horizontal, tgt_vertical = np.tan(tgt_fov_x / 2) * 2, np.tan(tgt_fov_y / 2) * 2
    warp_horizontal, warp_vertical = float('inf'), float('inf')
    for i in range(4):
        intersection, _ = utils3d.np.ray_intersection(
            np.array([0., 0.]), np.array([[tgt_aspect, 1.0], [tgt_aspect, -1.0]]),
            corners[i - 1], corners[i] - corners[i - 1],
        )
        warp_horizontal, warp_vertical = min(warp_horizontal, 2 * np.abs(intersection[:, 0]).min()), min(warp_vertical, 2 * np.abs(intersection[:, 1]).min())
    tgt_horizontal, tgt_vertical = min(tgt_horizontal, warp_horizontal), min(tgt_vertical, warp_vertical)
    
    # 5. obtain the target intrinsics
    fx, fy = 1 / tgt_horizontal, 1 / tgt_vertical
    tgt_intrinsics = utils3d.np.intrinsics_from_focal_center(fx, fy, 0.5, 0.5).astype(np.float32)

    return tgt_intrinsics, R


def warp_perspective(
    src_map: np.ndarray = None, 
    H: np.ndarray = None,
    tgt_size: Tuple[int, int] = None, 
    interpolation: Literal['nearest', 'bilinear', 'lanczos'] = 'nearest',
    sparse_mask: np.ndarray = None,
):
    """Perspective warping with careful resampling.
    - For `lanczos`, use PIL to resize first to reduce aliasing.
    - For `nearest` with sparse input, use mask-aware nearest resize to avoid losing points.
    - For `bilinear` or `nearest` with dense input, directly use cv2.remap.

    - `H` is the matrix that transforms homogeneous pixel coordinates of source image to those of target image, i.e., `tgt_uv_homo = H @ src_uv_homo`.
    """
    
    tgt_height, tgt_width = tgt_size
    src_height, src_width = src_map.shape[:2]

    # source to target transform
    H_pixel = np.array([[tgt_width, 0, -0.5], [0, tgt_height, -0.5], [0, 0, 1]], dtype=np.float32) @ H @ np.array([[1 / src_width, 0, 0.5 / src_width], [0, 1 / src_height, 0.5 / src_height], [0, 0, 1]], dtype=np.float32)
    # Get scale factor at the target center (target pixels per source pixel).
    w = np.dot(np.linalg.inv(H_pixel)[2, :], np.array([tgt_width / 2, tgt_height / 2, 1], dtype=np.float32))
    scale_x, scale_y = w * np.linalg.norm(H_pixel[:2, :2], axis=0)
    if not (np.isfinite(scale_x) and np.isfinite(scale_y)):
        # Degenerate / near-singular homography: skip prefiltering rather than risk
        # a garbage (possibly gigantic) resize target.
        scale_x, scale_y = 1.0, 1.0

    # Prefilter (downsample) the source to reduce aliasing before warping.
    # IMPORTANT: clamp the resize target to the original source size so we only ever
    # SHRINK, never enlarge. An anisotropic warp can make one axis' scale >> 1 while the
    # other is < 0.8; the old code then enlarged that axis by an unbounded factor, which
    # produced huge intermediates (very slow PIL/cv2 resize, OOM, and cv2's SHRT_MAX
    # assertion) -- that stalled the dataloader worker and caused NCCL timeouts.
    if interpolation == 'lanczos' and (scale_x < 0.8 or scale_y < 0.8):
        new_height = min(max(round(src_height * scale_y * 1.25), 16), src_height)
        new_width = min(max(round(src_width * scale_x * 1.25), 16), src_width)
        if (new_height, new_width) != (src_height, src_width):
            src_map = np.array(Image.fromarray(src_map).resize((new_width, new_height), Image.Resampling.LANCZOS))
            src_height, src_width = new_height, new_width
    elif interpolation == 'nearest' and sparse_mask is not None and (scale_x < 1 or scale_y < 1):
        # If nearest and sparse, use mask-aware nearest resize first to avoid losing points
        new_height = min(max(round(src_height * scale_y), 16), src_height)
        new_width = min(max(round(src_width * scale_x), 16), src_width)
        if (new_height, new_width) != (src_height, src_width):
            src_map, _ = utils3d.np.masked_nearest_resize(src_map, mask=sparse_mask, size=(new_height, new_width))
            src_height, src_width = new_height, new_width

    # Hard safety cap: cv2.warpPerspective/remap require both source and destination
    # dimensions to be < SHRT_MAX (32767). Guard against pathological / corrupt samples
    # (e.g. an unexpectedly huge source) so a worker never crashes or hangs on them.
    SRC_MAX = 16384
    if src_height > SRC_MAX or src_width > SRC_MAX:
        s = SRC_MAX / max(src_height, src_width)
        src_height, src_width = max(round(src_height * s), 16), max(round(src_width * s), 16)
        src_map = cv2.resize(src_map, (src_width, src_height), interpolation=cv2.INTER_AREA)

    # Recompute the pixel-space transform after resizing source map
    H_pixel = np.array([[tgt_width, 0, -0.5], [0, tgt_height, -0.5], [0, 0, 1]], dtype=np.float32) @ H @ np.array([[1 / src_width, 0, 0.5 / src_width], [0, 1 / src_height, 0.5 / src_height], [0, 0, 1]], dtype=np.float32)

    # Remap
    cv2_interpolation = {'nearest': cv2.INTER_NEAREST, 'bilinear': cv2.INTER_LINEAR, 'lanczos': cv2.INTER_LANCZOS4}[interpolation]
    tgt_map = cv2.warpPerspective(src_map, H_pixel, (tgt_width, tgt_height), flags=cv2_interpolation)

    return tgt_map


def matrix_inverse_2x2(m: np.ndarray) -> np.ndarray:
    m00, m01, m10, m11 = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    det = m00 * m11 - m01 * m10
    inv_m = np.stack([m11, -m01, -m10, m00], axis=-1).reshape((*m.shape[:-2], 2, 2)) / det[..., None, None]
    return inv_m


def warp_depth_map_perspective(src_depth_map: np.ndarray, H: np.ndarray, tgt_size: Tuple[int, int], interpolation: Literal['nearest', 'bilinear', 'edge-aware'] = 'edge-aware', edge_threshold: float = 0.02) -> np.ndarray:
    H_inv = np.linalg.inv(H)

    if interpolation == 'nearest':
        warped_depth_map = warp_perspective(src_depth_map, H, tgt_size, interpolation='nearest')
    elif interpolation == 'bilinear':
        warped_depth_map = 1 / warp_perspective(1 / src_depth_map, H, tgt_size, interpolation='bilinear')
    elif interpolation == 'edge-aware':
        depth_edge_mask = utils3d.np.depth_map_edge(src_depth_map, ltol=edge_threshold)
        depth_bilinear_mask = np.isfinite(src_depth_map) & ~depth_edge_mask
        warped_depth_bilinear_mask = warp_perspective(depth_bilinear_mask.astype(np.float32), H, tgt_size, interpolation='bilinear')
        warped_depth_map_nearest = warp_perspective(src_depth_map, H, tgt_size, interpolation='nearest')
        warped_depth_map_bilinear = 1 / warp_perspective(1 / src_depth_map, H, tgt_size, interpolation='bilinear')
        warped_depth_map = np.where(warped_depth_bilinear_mask == 1., warped_depth_map_bilinear, warped_depth_map_nearest)

    tgt_uv = utils3d.np.uv_map(tgt_size)
    tgt_u, tgt_v = tgt_uv[..., 0], tgt_uv[..., 1]

    tgt_depth_map = warped_depth_map / (H_inv[2, 0] * tgt_u + H_inv[2, 1] * tgt_v + H_inv[2, 2])
    return tgt_depth_map


def small_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Small matrix multiplication for numpy arrays with shape (..., M, N) and (..., N, K). """
    C = np.zeros(A.shape[:-1] + (B.shape[-1],), dtype=A.dtype)
    for i in range(A.shape[-2]):
        for j in range(A.shape[-1]):
            for k in range(B.shape[-1]):
                C[..., i, k] += A[..., i, j] * B[..., j, k]
    return C

def warp_tangent_map_perspective(src_tangent_map: np.ndarray, H: np.ndarray, R: np.ndarray, tgt_size: Tuple[int, int]) -> np.ndarray:
    warped_tangent_map = warp_perspective(src_tangent_map.reshape(*src_tangent_map.shape[:2], 6), H, tgt_size, interpolation='bilinear').reshape(*tgt_size, 2, 3)
    tgt_uv = utils3d.np.uv_map(tgt_size)
    Jw = H[:2, :2] - np.stack([tgt_uv * H[2, 0], tgt_uv * H[2, 1]], axis=-1)
    Jw_inv = matrix_inverse_2x2(Jw)
    tgt_tangent_map = (small_matmul(Jw_inv.mT, warped_tangent_map).reshape(-1, 3) @ R.T).reshape(*tgt_size, 2, 3)           # Jw_inv.mT @ warped_tangent_map @ R.T
    return tgt_tangent_map


def image_color_augmentation(image: np.ndarray, augmentations: List[Dict[str, Any]], rng: np.random.Generator = None, depth: np.ndarray = None):
    height, width = image.shape[:2]
    if rng is None:
        rng = np.random.default_rng()
    if 'jittering' in augmentations:
        image = torch.from_numpy(image).permute(2, 0, 1)
        image = TF.adjust_brightness(image, rng.uniform(0.9, 1.1))
        image = TF.adjust_contrast(image, rng.uniform(0.9, 1.1))
        image = TF.adjust_saturation(image, rng.uniform(0.9, 1.1))
        image = TF.adjust_hue(image, rng.uniform(-0.05, 0.05))
        image = TF.adjust_gamma(image, rng.uniform(0.9, 1.1))
        image = image.permute(1, 2, 0).numpy()
    if 'dof' in augmentations:
        assert depth is not None, 'Depth map is required for DOF augmentation'
        if rng.uniform() < 0.5:
            # Only strictly positive, finite depths yield a valid disparity.
            valid_depth_mask = np.isfinite(depth) & (depth > 0)
            if valid_depth_mask.any():
                with np.errstate(divide='ignore', invalid='ignore'):
                    disp = np.where(valid_depth_mask, 1.0 / np.where(valid_depth_mask, depth, 1.0), np.nan)
                disp_min = float(np.nanmin(disp[valid_depth_mask]))
                disp_max = float(np.nanmax(disp[valid_depth_mask]))
                # Guard against degenerate / non-finite ranges that would crash rng.uniform.
                if np.isfinite(disp_min) and np.isfinite(disp_max) and disp_max > disp_min:
                    dof_strength = rng.integers(6)
                    disp = cv2.inpaint(np.nan_to_num(disp, nan=1), (~np.isfinite(disp)).astype(np.uint8), 3, cv2.INPAINT_TELEA).clip(0, disp_max)
                    dof_focus = rng.uniform(disp_min, disp_max)
                    image = depth_of_field(image, disp, dof_focus, dof_strength)
    if 'shot_noise' in augmentations:
        if rng.uniform() < 0.5: 
            k = np.exp(rng.uniform(np.log(100), np.log(10000))) / 255
            image = (rng.poisson(image * k) / k).clip(0, 255).astype(np.uint8)
    if 'blurring' in augmentations:
        if rng.uniform() < 0.5:    
            ratio = rng.uniform(0.25, 1)
            image = cv2.resize(cv2.resize(image, (int(width * ratio), int(height * ratio)), interpolation=cv2.INTER_AREA), (width, height), interpolation=rng.choice([cv2.INTER_LINEAR_EXACT, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]))
    if 'jpeg_loss' in augmentations:
        if rng.uniform() < 0.5: 
            image = cv2.imdecode(cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, rng.integers(25, 100)])[1], cv2.IMREAD_COLOR)
    
    return image


def center_crop(image: np.ndarray, new_size: tuple[int, int]) -> np.ndarray:
    """Center crop an image to the specified height and width.

    Args:
        image (np.ndarray): Input image. (H, W, ...)
        new_size (tuple[int, int]): Desired (height, width) after cropping.

    Returns:
        np.ndarray: Center-cropped image.
    """
    new_height, new_width = new_size
    height, width = image.shape[:2]
    top = (height - new_height) // 2
    left = (width - new_width) // 2
    return image[top:top + new_height, left:left + new_width]


def disk_kernel(radius: int) -> np.ndarray:
    """
    Generate disk kernel with given radius.
    
    Args:
        radius (int): Radius of the disk (in pixels).
    
    Returns:
        np.ndarray: (2*radius+1, 2*radius+1) normalized convolution kernel.
    """
    # Create coordinate grid centered at (0,0)
    L = np.arange(-radius, radius + 1)
    X, Y = np.meshgrid(L, L)
    # Generate disk: region inside circle with radius R is 1
    kernel = ((X**2 + Y**2) <= radius**2).astype(np.float32)
    # Normalize the kernel
    kernel /= np.sum(kernel)
    return kernel


def disk_blur(image: np.ndarray, radius: int) -> np.ndarray:
    """
    Apply disk blur to an image using FFT convolution.

    Args:
        image (np.ndarray): Input image, can be grayscale or color.
        radius (int): Blur radius (in pixels).

    Returns:
        np.ndarray: Blurred image.
    """
    if radius == 0:
        return image
    kernel = disk_kernel(radius)
    if image.ndim == 2:
        blurred = fftconvolve(image, kernel, mode='same')
    elif image.ndim == 3:
        channels = []
        for i in range(image.shape[2]):
            blurred_channel = fftconvolve(image[..., i], kernel, mode='same')
            channels.append(blurred_channel)
        blurred = np.stack(channels, axis=-1)
    else:
        raise ValueError("Image must be 2D or 3D.")
    return blurred


def depth_of_field(
    img: np.ndarray, 
    disp: np.ndarray, 
    focus_disp : float, 
    max_blur_radius : int = 10,
) -> np.ndarray:
    """
    Apply depth of field effect to an image.

    Args:
        img (numpy.ndarray): (H, W, 3) input image.
        depth (numpy.ndarray): (H, W) depth map of the scene.
        focus_depth (float): Focus depth of the lens.
        strength (float): Strength of the depth of field effect.
        max_blur_radius (int): Maximum blur radius (in pixels).
        
    Returns:
        numpy.ndarray: (H, W, 3) output image with depth of field effect applied.
    """
    # Precalculate dialated depth map for each blur radius
    max_disp = np.max(disp)
    disp = disp / max_disp
    focus_disp = focus_disp / max_disp
    dilated_disp = []
    for radius in range(max_blur_radius + 1):
        dilated_disp.append(cv2.dilate(disp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)), iterations=1))
        
    # Determine the blur radius for each pixel based on the depth map
    blur_radii = np.clip(np.abs(disp - focus_disp) * max_blur_radius, 0, max_blur_radius).astype(np.int32)
    for radius in range(max_blur_radius + 1):
        dialted_blur_radii = np.clip(np.abs(dilated_disp[radius] - focus_disp) * max_blur_radius, 0, max_blur_radius).astype(np.int32)
        mask = (dialted_blur_radii >= radius) & (dialted_blur_radii >= blur_radii) & (dilated_disp[radius] > disp)
        blur_radii[mask] = dialted_blur_radii[mask]
    blur_radii = np.clip(blur_radii, 0, max_blur_radius)
    blur_radii = cv2.blur(blur_radii, (5, 5))

    # Precalculate the blured image for each blur radius
    unique_radii = np.unique(blur_radii)
    precomputed = {}
    for radius in range(max_blur_radius + 1):
        if radius not in unique_radii:
            continue
        precomputed[radius] = disk_blur(img, radius)
        
    # Composit the blured image for each pixel
    output = np.zeros_like(img)
    for r in unique_radii:
        mask = blur_radii == r
        output[mask] = precomputed[r][mask]
        
    return output

