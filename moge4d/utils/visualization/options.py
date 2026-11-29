"""Rendering configuration, validation and Click option decorators."""

from dataclasses import dataclass, fields, replace
import math
from typing import Literal

import click


PANEL_BACKGROUND_COLOR = (242, 242, 242)


@dataclass
class RenderOptions:
    azimuth: float = 15.
    elevation: float = 20.
    roll: float = 0.
    zoom: float = 2.2
    fov: float = 90.
    follow_smooth_sigma: float = 2.
    world_width: int = 960
    world_height: int = 720
    ssaa: int = 2
    point_size: float = 2.
    point_shape: Literal['triangle', 'square', 'pentagon', 'hexagon', 'circle'] = 'circle'
    background_color: tuple[float, float, float] = (1., 1., 1.)
    geom_background_color: tuple[float, float, float] = (245 / 255, 245 / 255, 245 / 255)
    confidence: float = 0.
    sky_threshold: float = 0.5
    edge_rtol: float = 0.1
    edge_ltol: float = 0.01
    edge_kernel_size: int = 3
    # Omit None terms from the tolerance sum; both None disables tangent-edge filtering.
    tangent_edge_atol: float | None = 1.
    tangent_edge_rtol: float | None = 1.
    trajectory_stride: int = 12
    track_point_stride: int = 16
    track_point_size: float = 4
    trajectory_length: int = 20
    trajectory_width: float = 1.2
    trajectory_alpha_min: float = 0.2
    trajectory_color_period: float = 0.2
    motion_threshold: float = 0.1
    motion_threshold_min: float = 0.03
    cameras: bool = True
    source_frustum_depth: float = 0.05
    target_frustum_depth: float = 0.05
    preview_frustum_scale: float = 2.
    frustum_line_width: float = 2.
    source_frustum_color: tuple[float, float, float, float] = (0.1, 1., 0., 1.)
    target_frustum_color: tuple[float, float, float, float] = (1., 0.1, 0., 1.)

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            values = value if isinstance(value, tuple) else (value,)
            if any(isinstance(component, float) and not math.isfinite(component) for component in values):
                raise ValueError(f'{field.name} must be finite.')
        if self.zoom <= 0 or not -89 <= self.elevation <= 89 or not 0 < self.fov < 180:
            raise ValueError('Expected zoom > 0, elevation in [-89, 89] and fov in (0, 180).')
        if self.world_width < 16 or self.world_height < 16 or self.ssaa < 1:
            raise ValueError('Expected world_width/world_height >= 16 and ssaa >= 1.')
        if self.follow_smooth_sigma < 0:
            raise ValueError('follow_smooth_sigma must be nonnegative.')
        if isinstance(self.track_point_stride, bool) or not isinstance(self.track_point_stride, int) or self.track_point_stride < 1:
            raise ValueError('track_point_stride must be a positive integer.')
        if self.track_point_size <= 0:
            raise ValueError('track_point_size must be positive.')
        if self.preview_frustum_scale <= 0:
            raise ValueError('preview_frustum_scale must be positive.')
        for name in ('tangent_edge_atol', 'tangent_edge_rtol'):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f'{name} must be nonnegative or None.')


@dataclass
class ViewMotion:
    azimuth_range: tuple[float, float] = (-25., 25.)
    elevation_range: tuple[float, float] = (20., 25.)
    view_period: int = 90

    def __post_init__(self) -> None:
        for name in ('azimuth_range', 'elevation_range'):
            lower, upper = getattr(self, name)
            if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
                raise ValueError(f'{name} must contain finite MIN <= MAX.')
        if not -89 <= self.elevation_range[0] <= self.elevation_range[1] <= 89:
            raise ValueError('Elevation range must lie in [-89, 89].')
        if not isinstance(self.view_period, int) or self.view_period < 1:
            raise ValueError('view_period must be a positive integer frame count.')

    def at_frame(self, options: RenderOptions, frame: float) -> RenderOptions:
        # Traverse a closed ellipse in angular coordinates; modulo makes exact period boundaries coincide.
        phase = 2 * math.pi * (frame % self.view_period) / self.view_period
        azimuth_min, azimuth_max = self.azimuth_range
        elevation_min, elevation_max = self.elevation_range
        azimuth = (azimuth_min + azimuth_max) / 2 + (azimuth_max - azimuth_min) / 2 * math.sin(phase)
        elevation = (elevation_min + elevation_max) / 2 + (elevation_max - elevation_min) / 2 * math.cos(phase)
        return replace(options, azimuth=azimuth, elevation=elevation)


def world_render_options(command):
    """Expose video-view motion and shared output dimensions, keeping confidence semantics caller-specific."""
    specifications = [
        ('zoom', click.FloatRange(min=0, min_open=True), 'Orbit radius divided by scene scale (bird) or current harmonic mean depth (follow), before smoothing.'),
        ('roll', float, 'Image roll in degrees; positive rotates clockwise.'),
        ('fov', click.FloatRange(min=1, max=179), 'Maximum render field of view in degrees.'),
        ('world_width', click.IntRange(min=16), 'World-space render width; independent of camera and summary sizes.'),
        ('world_height', click.IntRange(min=16), 'World-space render height; independent of camera and summary sizes.'),
        ('ssaa', click.IntRange(min=1), 'World-space supersampling factor; 1 disables supersampling.'),
        ('point_size', click.FloatRange(min=0, min_open=True), 'World point diameter in output pixels.'),
        ('sky_threshold', click.FloatRange(min=0, max=1), 'Exclude sky probabilities above this value when masks are available.'),
    ]
    for name, type_, help_ in reversed(specifications):
        # Render inference videos at native resolution by default without changing paper-render defaults.
        default = 1 if name == 'ssaa' else getattr(RenderOptions, name)
        command = click.option(f'--{name.replace("_", "-")}', type=type_, default=default, show_default=True, help=help_)(command)
    command = click.option('--follow-smooth', 'follow_smooth_sigma', type=click.FloatRange(min=0), default=RenderOptions.follow_smooth_sigma, show_default=True, help='Temporal Gaussian sigma in original frames for the final depth-scaled follow-camera trajectory; 0 disables smoothing. Only used with --view-mode follow.')(command)
    command = click.option('--view-period', type=click.IntRange(min=1), default=ViewMotion.view_period, show_default=True, help='Frames per closed orbit, independent of clip length; used by bird and follow.')(command)
    command = click.option('--elevation', 'elevation_range', type=(float, float), default=ViewMotion.elevation_range, metavar='MIN MAX', show_default=True, help='Elevation range in degrees for bird/follow; equal endpoints give a fixed angle.')(command)
    command = click.option('--azimuth', 'azimuth_range', type=(float, float), default=ViewMotion.azimuth_range, metavar='MIN MAX', show_default=True, help='Azimuth range in degrees for bird/follow; equal endpoints give a fixed angle.')(command)
    return command


@dataclass
class ReconstructionRenderOptions:
    zoom: float = 1.1
    roll: float = 0.
    fov: float = 90.
    follow_smooth_sigma: float = 2.
    ssaa: int = 1
    point_size: float = 2.
    sky_threshold: float = .5
    confidence: float = 0.
    cameras: bool = True
    edge_rtol: float = .1
    edge_ltol: float = .01
    edge_kernel_size: int = 3
    frustum_depth: float = .05
    frustum_line_width: float = 2.
    bird_camera_point_size: float = 10.
    current_camera_scale: float = 2.
    current_camera_line_scale: float = 2.

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f'{field.name} must be finite.')
        if self.zoom <= 0 or not 0 < self.fov < 180:
            raise ValueError('Expected zoom > 0 and fov in (0, 180).')
        if self.follow_smooth_sigma < 0 or self.ssaa < 1 or self.point_size <= 0:
            raise ValueError('Expected follow_smooth_sigma >= 0, ssaa >= 1 and point_size > 0.')
        if not 0 <= self.sky_threshold <= 1:
            raise ValueError('sky_threshold must be in [0, 1].')
        if min(self.frustum_depth, self.frustum_line_width, self.bird_camera_point_size, self.current_camera_scale, self.current_camera_line_scale) <= 0:
            raise ValueError('Camera sizes and line widths must be positive.')


def reconstruction_render_options(command):
    specifications = [
        ('zoom', click.FloatRange(min=0, min_open=True), 'Follow orbit radius divided by current harmonic mean depth, before smoothing.'),
        ('roll', float, 'Follow-view image roll in degrees.'),
        ('fov', click.FloatRange(min=1, max=179), 'Follow-view maximum field of view in degrees.'),
        ('follow_smooth_sigma', click.FloatRange(min=0), 'Smooth the final follow trajectory; sigma in original frames, 0 disables smoothing.'),
        ('ssaa', click.IntRange(min=1), 'Follow-view supersampling factor. Bird always renders at 640x640.'),
        ('point_size', click.FloatRange(min=0, min_open=True), 'Point diameter in native view pixels, before supersampling.'),
        ('sky_threshold', click.FloatRange(0, 1), 'Exclude sky probabilities above this threshold.'),
    ]
    for name, type_, help_ in reversed(specifications):
        flag = '--follow-smooth' if name == 'follow_smooth_sigma' else f'--{name.replace("_", "-")}'
        command = click.option(flag, name, type=type_, default=getattr(ReconstructionRenderOptions, name), show_default=True, help=help_)(command)
    command = click.option('--view-period', type=click.IntRange(min=1), default=90, show_default=True, help='Original frames per follow orbit.')(command)
    command = click.option('--elevation', 'elevation_range', type=(float, float), default=(10., 15.), metavar='MIN MAX', show_default=True, help='Follow elevation range in degrees.')(command)
    command = click.option('--azimuth', 'azimuth_range', type=(float, float), default=(-25., 25.), metavar='MIN MAX', show_default=True, help='Follow azimuth range in degrees.')(command)
    return command
