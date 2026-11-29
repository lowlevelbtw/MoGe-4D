"""Video query panels, preview strips and composite layout masks."""

import math
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from .image import to_uint8_rgb


def draw_image_border(canvas: np.ndarray, bounds: tuple[int, int, int, int]) -> None:
    """Draw a one-pixel black frame outside image bounds (top, left, height, width)."""
    top, left, height, width = bounds
    cv2.rectangle(canvas, (left - 1, top - 1), (left + width, top + height), (0, 0, 0), thickness=1)


def _draw_gradient_arc(
    canvas: np.ndarray,
    p0: Tuple[int, int],
    p1: Tuple[int, int],
    start_color: Tuple[int, int, int],
    end_color: Tuple[int, int, int],
    thickness: int,
    *,
    num_segments: int = 48,
) -> None:
    """Draw a cubic arc whose color transitions from source to target."""
    (x0, y0), (x3, y3) = p0, p1
    arc_height = max(6, min(y0 - 2, abs(x3 - x0) // 4 + 6))
    control_y = max(1, min(y0, y3) - arc_height)
    if x0 == x3:
        radius = max(6, thickness * 3)
        control = np.array([[x0, y0], [x0 - radius, control_y], [x3 + radius, control_y], [x3, y3]], dtype=np.float32)
    else:
        control = np.array([[x0, y0], [x0, control_y], [x3, control_y], [x3, y3]], dtype=np.float32)
    t = np.linspace(0.0, 1.0, num_segments + 1, dtype=np.float32)[:, None]
    pts = (1 - t) ** 3 * control[0] + 3 * (1 - t) ** 2 * t * control[1] + 3 * (1 - t) * t ** 2 * control[2] + t ** 3 * control[3]
    points = pts.round().astype(np.int32)
    start = np.asarray(start_color, dtype=np.float32)
    end = np.asarray(end_color, dtype=np.float32)
    for segment in range(num_segments):
        color = tuple(np.rint(start + (end - start) * ((segment + 0.5) / num_segments)).astype(np.uint8).tolist())
        cv2.line(canvas, tuple(points[segment]), tuple(points[segment + 1]), color=color, thickness=thickness, lineType=cv2.LINE_AA)


class VideoQueryPanel:
    """Reusable query-panel renderer with precomputed/cached assets.

    The panel has one filmstrip with source and target highlights plus curved
    gradient links connecting them. Building the filmstrip background and
    resizing every video frame is expensive, so all of that is done once in the
    constructor and cached:

    - ``_strip_bg``: the faded, tiled single-row filmstrip background.
    - ``_thumbs[idx]``: per-frame highlight thumbnail (resized once) together
      with its temporal x-position inside the bar.

    Each :meth:`draw` call only pastes the cached highlight thumbnails for the
    requested ``source_indices`` / ``target_index`` and draws the spline links, so it
    is cheap enough to call once per output frame.
    """

    def __init__(
        self,
        size: Tuple[int, int],
        all_frames: List[np.ndarray],
        num_frames: int,
        *,
        background_color: Tuple[int, int, int] = (255, 255, 255),
        source_border_color: Tuple[int, int, int] = (0, 200, 0),
        target_border_color: Tuple[int, int, int] = (255, 40, 40),
        link_thickness: int = 2,
        border_thickness: int = 2,
        margin: int = 6,
        strip_fade: float = 0.5,
    ) -> None:
        height, width = size
        self.height, self.width = height, width
        self.background_color = background_color
        self.source_border_color = source_border_color
        self.target_border_color = target_border_color
        self.link_thickness = link_thickness
        self.border_thickness = border_thickness
        self.margin = margin
        self.num_frames = num_frames

        # Cap filmstrip thumbnails at 64 pixels and leave the remaining height for links.
        self.arc_h = max(8, height // 3, height - (64 + 2 * margin))
        self.bar_y0 = self.arc_h
        self.bar_h = height - self.bar_y0
        thumb_h = max(1, self.bar_h - 2 * margin)
        inner_w = max(1, width - 2 * margin)
        denom = max(1, num_frames - 1)
        self.thumb_h = thumb_h
        self.inner_w = inner_w
        self._bg_arr = np.array(background_color, dtype=np.uint8)

        # Font metrics depend only on thumbnail height -> compute once.
        self.font_scale = max(0.3, thumb_h / 160)
        self.font_thickness = max(1, round(self.font_scale * 2))

        # Cache the tiled filmstrip background.
        first_h, first_w = all_frames[0].shape[:2]
        tile_w = max(1, round(thumb_h * first_w / first_h))
        n_tiles = max(1, inner_w // tile_w)
        strip_bg = np.empty((height, width, 3), dtype=np.uint8)
        strip_bg[:] = self._bg_arr
        fade_bg = np.array(background_color, dtype=np.float32) * strip_fade
        for k in range(n_tiles):
            x0 = margin + round(k * inner_w / n_tiles)
            x1 = margin + round((k + 1) * inner_w / n_tiles)
            idx = min(num_frames - 1, int(round((k + 0.5) / n_tiles * denom)))
            thumb = cv2.resize(to_uint8_rgb(all_frames[idx]), (max(1, x1 - x0), thumb_h), interpolation=cv2.INTER_AREA)
            if strip_fade > 0:
                thumb = (thumb.astype(np.float32) * (1.0 - strip_fade) + fade_bg).round().astype(np.uint8)
            strip_bg[self.bar_y0 + margin:self.bar_y0 + margin + thumb_h, x0:x1] = thumb
        self._strip_bg = strip_bg

        # --- Cache per-frame highlight thumbnails + temporal x-positions. ---
        self._thumbs: List[Tuple[np.ndarray, int, int]] = []  # (thumb, thumb_w, x0)
        for frame_index in range(num_frames):
            image_u8 = to_uint8_rgb(all_frames[frame_index])
            h, w = image_u8.shape[:2]
            thumb_w = max(1, round(thumb_h * w / h))
            thumb = cv2.resize(image_u8, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            t = float(np.clip(frame_index / denom, 0.0, 1.0))
            x0 = margin + int(np.clip(round(t * (inner_w - thumb_w)), 0, max(0, inner_w - thumb_w)))
            self._thumbs.append((thumb, thumb_w, x0))

    def _paste_highlight(
        self,
        bar: np.ndarray,
        frame_index: float,
        border_color: Tuple[int, int, int],
    ) -> Tuple[int, int, int, int]:
        """Place a nearest-frame thumbnail and label at a continuous temporal position."""
        frame_time = frame_index
        frame_index = int(math.floor(frame_time + 0.5))
        thumb, thumb_w, x0 = self._thumbs[frame_index]
        margin, thumb_h, bt = self.margin, self.thumb_h, self.border_thickness
        if frame_time != frame_index:
            t = float(np.clip(frame_time / max(1, self.num_frames - 1), 0.0, 1.0))
            x0 = margin + int(np.clip(round(t * (self.inner_w - thumb_w)), 0, max(0, self.inner_w - thumb_w)))
        y0 = self.bar_y0 + margin
        x1, y1 = x0 + thumb_w, y0 + thumb_h
        bar[y0:y1, x0:x1] = thumb
        cv2.rectangle(bar, (x0, y0), (x1 - 1, y1 - 1), border_color, thickness=bt)

        # Frame index label at the thumbnail's top-left corner, with a filled
        # background so the digits stay readable over any image content.
        label = str(int(frame_index))
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, self.font_thickness)
        bg_x1 = min(x1, x0 + text_w + 2 * bt + 4)
        bg_y1 = min(y1, y0 + text_h + baseline + 2 * bt)
        cv2.rectangle(bar, (x0, y0), (bg_x1, bg_y1), border_color, thickness=-1)
        cv2.putText(
            bar, label, (x0 + bt + 2, y0 + bt + text_h),
            cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (0, 0, 0), self.font_thickness, lineType=cv2.LINE_AA,
        )
        return (x0, y0, x1, y1)

    def draw(self, queries: List[Tuple[int, float]], *, self_frames: Sequence[int] = ()) -> np.ndarray:
        """Render the panel for arbitrary ``(source, target)`` query pairs.

        Every unique source and target frame is highlighted on the shared
        filmstrip; each query draws a gradient arc from source to target.
        Target thumbnails, borders and labels are composited last.

        Args:
            queries: ``(source_index, target_time)`` pairs; fractional target positions use nearest-frame images.
            self_frames: Currently displayed self reconstructions, highlighted gray without links below sources and targets.

        Returns:
            ``(height, width, 3)`` uint8 panel image.
        """
        panel = self._strip_bg.copy()
        # Composite self reconstructions below all cross-query highlights and links.
        for frame_index in dict.fromkeys(self_frames):
            self._paste_highlight(panel, frame_index, (128, 128, 128))

        source_boxes: Dict[int, Tuple[int, int, int, int]] = {}
        target_boxes: Dict[float, Tuple[int, int, int, int]] = {}
        for source, target in queries:
            if source not in source_boxes:
                source_boxes[source] = self._paste_highlight(panel, source, self.source_border_color)
            if target not in target_boxes and target not in source_boxes:
                target_boxes[target] = self._paste_highlight(panel, target, self.target_border_color)
            elif target in source_boxes:
                target_boxes[target] = source_boxes[target]

        # Draw links above the filmstrip so they do not obscure the thumbnails.
        for source, target in queries:
            sx0, sy0, sx1, _ = source_boxes[source]
            rx0, ry0, rx1, _ = target_boxes[target]
            source_anchor = (int(round((sx0 + sx1) / 2)), sy0)
            target_anchor = (int(round((rx0 + rx1) / 2)), ry0)
            _draw_gradient_arc(panel, source_anchor, target_anchor, self.source_border_color, self.target_border_color, self.link_thickness)

        # Composite targets above all sources and links, including source/target self queries.
        for frame_index in target_boxes:
            self._paste_highlight(panel, frame_index, self.target_border_color)

        return panel


def diagonal_region_map(size: tuple[int, int], time_seconds: float, period_seconds: float = 10.) -> np.ndarray:
    """Assign four sliding bands (0/1/2/3), tilted 30 degrees from vertical."""
    height, width = size
    if height <= 0 or width <= 0 or not math.isfinite(time_seconds) or not math.isfinite(period_seconds) or period_seconds <= 0:
        raise ValueError('Expected positive dimensions/period and finite time.')
    # Extend the cycle across the diagonal span so all four bands appear at time zero.
    slope = math.tan(math.radians(30))
    x = np.arange(width, dtype=np.float32)[None, :] + .5
    y = np.arange(height, dtype=np.float32)[:, None] + .5
    phase = (x + (height - y) * slope) / (width + height * slope)
    return np.floor(((phase - (time_seconds % period_seconds) / period_seconds) % 1.) * 4).astype(np.uint8)


def compose_source_preview_strip(images: Sequence[np.ndarray], sources: Sequence[int], frame_time: float, width: int) -> np.ndarray:
    """Compose paired 160x120 RGB previews, shrinking only to fit; require one pixel per source."""
    import cv2

    if isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer)) or width <= 0:
        raise ValueError('Preview width must be a positive integer.')
    if isinstance(frame_time, (bool, np.bool_)) or not isinstance(frame_time, (int, float, np.integer, np.floating)) or not math.isfinite(frame_time) or frame_time < 0:
        raise ValueError('Preview frame time must be finite and nonnegative.')
    if len(images) != len(sources):
        raise ValueError('Preview images and sources must have matching lengths.')
    if any(isinstance(source, (bool, np.bool_)) or not isinstance(source, (int, np.integer)) or source < 0 for source in sources):
        raise ValueError('Preview sources must be nonnegative integers.')
    if any(not isinstance(image, np.ndarray) or image.shape != (120, 160, 3) or image.dtype != np.uint8 for image in images):
        raise ValueError('Preview images must be uint8 RGB arrays of shape (120, 160, 3).')
    if not len(images):
        return np.empty((0, 0, 3), dtype=np.uint8)
    if width < len(images):
        raise ValueError('Preview width must allow at least one pixel per source.')

    strip_width = min(int(width), 160 * len(images))
    height = max(1, round(120 * strip_width / (160 * len(images))))
    strip = np.empty((height, strip_width, 3), dtype=np.uint8)
    border = (0, 0, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    target = str(math.floor(frame_time + .5))
    for index, (image, source) in enumerate(zip(images, sources)):
        # Round shared tile boundaries so uniform row scaling leaves no gaps or overlap.
        left = index * strip_width // len(images)
        right = (index + 1) * strip_width // len(images)
        tile_width = right - left
        tile = image.copy() if (height, tile_width) == (120, 160) else cv2.resize(image, (tile_width, height), interpolation=cv2.INTER_AREA)

        # Draw labels at display resolution, reducing the font only when the label itself cannot fit.
        source_text = str(source)
        source_size = cv2.getTextSize(source_text, font, .45, 1)[0]
        target_size = cv2.getTextSize(target, font, .45, 1)[0]
        label_scale = min(1., max(1, tile_width - 6) / (source_size[0] + target_size[0] + 18), max(1, height - 6) / 16)
        font_scale = .45 * label_scale
        source_size = cv2.getTextSize(source_text, font, font_scale, 1)[0]
        target_size = cv2.getTextSize(target, font, font_scale, 1)[0]
        text_height = max(source_size[1], target_size[1])
        arrow_width = max(3, round(12 * label_scale))
        padding = max(1, round(3 * label_scale))
        arrow_start = padding + source_size[0] + padding
        target_x = arrow_start + arrow_width + padding
        cv2.putText(tile, source_text, (padding, padding + text_height), font, font_scale, (0, 200, 0), 1, cv2.LINE_AA)
        cv2.putText(tile, target, (target_x, padding + text_height), font, font_scale, (255, 40, 40), 1, cv2.LINE_AA)
        arrow_y = padding + text_height // 2
        cv2.arrowedLine(tile, (arrow_start, arrow_y), (arrow_start + arrow_width, arrow_y), border, 1, cv2.LINE_AA, tipLength=.3)
        cv2.rectangle(tile, (0, 0), (tile_width - 1, height - 1), border, 1)
        strip[:, left:right] = tile
    return strip
