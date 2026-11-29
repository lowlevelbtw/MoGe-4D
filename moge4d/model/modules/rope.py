import math
from numbers import Number

import torch
from torch import Tensor
import torch.nn as nn


class TimeRoPE(nn.Module):
    "Continuous RoPE for encoding time information. "
    freq: torch.nn.Buffer
    freq_index: torch.nn.Buffer

    def __init__(
        self, 
        dim: int, 
        min_period: float = 2 * math.pi / 30, 
        max_period: float = 2 * math.pi * 1000 / 30,
        rotary_fraction: float = 0.5,
    ):
        """
        Parameters
        ----------
        - `dim`: Dimension of the RoPE features. Must be divisible by 2.
        - `min_period`: Minimum period of the RoPE in the same unit as the input (e.g., second)
        - `max_period`: Maximum period of the RoPE in the same unit as the input (e.g., second)
        - `rotary_fraction`: Fraction of the dimensions to apply rotation to. For example,
            if `rotary_fraction=0.5` and `dim=64`, then the first 32 dimensions will be rotated by RoPE as 16 pairs of real-imaginary parts, 
                and the last 32 dimensions will be passed without rotation.
        """
        super().__init__()
        assert dim % 2 == 0, "RoPE dimension must be divisible by 2."
        self.dim = dim
        self.min_period = min_period
        self.max_period = max_period
        self.rotary_fraction = rotary_fraction

        self.rotation_dim = int(dim * rotary_fraction // 2 * 2)  # Round to the nearest even number
        pass_dim = dim - self.rotation_dim

        freq = torch.cat([
            2 * math.pi / torch.exp(torch.linspace(math.log(min_period), math.log(max_period), self.rotation_dim // 2, dtype=torch.float32)),
            torch.zeros(pass_dim // 2, dtype=torch.float32)
        ])      # freq[0]: highest frequency, freq[d // 2 - 1] lowest frequency
        freq_index = torch.arange(self.dim // 2, dtype=torch.float32)
        self.register_buffer("freq", freq)
        self.register_buffer("freq_index", freq_index)

    def forward(self, time: Tensor, scale: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Given time (..., ), return the corresponding RoPE features (cosine and sine) of shape (..., dim // 2).
        `scale`: optional NTK-aware scaling factor, length_inference / length_training.
        """
        with torch.autocast(device_type=time.device.type, enabled=False):
            if scale is None:
                freq = self.freq.float()
            else:
                freq = self.freq.float() / scale ** (self.freq_index.float() / (self.rotation_dim // 2 - 1))
            angle = freq * time[..., None].float()  # (..., dim // 2)
            cos, sin = torch.cos(angle), torch.sin(angle)
            cos, sin = cos.to(time.dtype), sin.to(time.dtype)
        return (cos, sin)


def apply_rope_interleaved(x: Tensor, rope: Tensor | tuple[Tensor, Tensor]) -> Tensor:
    cos, sin = rope if isinstance(rope, tuple) else rope.unbind(-1)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    

def _apply_rope_interleaved_complex(x: Tensor, rope: Tensor | tuple[Tensor, Tensor]) -> Tensor:
    # Complex based rotation is the fastest when not compiled. But it does not support bf16.
    rope = rope if isinstance(rope, Tensor) else torch.stack(rope, dim=-1)
    x_complex = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
    x_rotated = x_complex * torch.view_as_complex(rope)
    return torch.view_as_real(x_rotated).flatten(-2)


def apply_rope_half(x: Tensor, rope: Tensor | tuple[Tensor, Tensor]) -> Tensor:
    cos, sin = rope if isinstance(rope, tuple) else rope.unbind(-1)
    x1, x2 = x.chunk(2, dim=-1)
    return (x.unflatten(-1, (2, -1)) * cos[..., None, :] + torch.stack((-x2, x1), dim=-2) * sin[..., None, :]).flatten(-2)


class AxialRoPE(nn.Module):
    """Multi-axis (axial) RoPE with precomputed rotation tables.

    The per-head channel dimension is partitioned into groups ``dims =
    (d_0, ..., d_{G-1})``. Group ``g`` is rotated by its own scalar coordinate
    (e.g. temporal / height / width position); a trailing ``rest`` group is
    typically left unrotated by feeding coordinate ``0``.

    Because RoPE only enters attention through the ``q·k`` dot product (and
    ``v`` is untouched), the *output* channel ordering of :meth:`apply_rope_*`
    is irrelevant as long as ``q`` and ``k`` use the same pairing/frequency
    layout. This lets every layer share a single precomputed ``(cos, sin)``
    tuple built once by :meth:`forward` and reused verbatim.

    Per group ``g`` of width ``d_g`` the angular frequencies are
    ``omega_i = 1 / base ** (i / (d_g // 2))`` for ``i = 0 .. d_g // 2 - 1``
    (``base`` is a PERIOD scale, NOT a frequency -- see :meth:`__init__`).

    Optional YaRN NTK-by-parts length extension is configured PER AXIS via
    ``lengths`` / ``alpha`` / ``beta`` at construction and activated at call time
    through :meth:`forward`'s ``scale`` argument. The class stays agnostic to
    what each axis means -- it only knows "axis ``g`` had training length
    ``lengths[g]``".
    """

    # (sum(dims) // 2,), concatenated per-group angular frequencies omega (rad
    # per unit coordinate). NOTE: RoPE convention misleadingly calls this
    # "inv_freq"; despite the name it is a FREQUENCY (angle = coord * omega),
    # not a period. See __init__ for the base/period relationship.
    ang_freq: Tensor

    def __init__(
        self,
        dims: tuple[int, ...],
        base: float = 10000.0,
        lengths: tuple[Number | None, ...] | None = None,
        alpha: float = 0.5,
        beta: float = 1.0,
    ):
        super().__init__()
        assert all(d % 2 == 0 for d in dims), f"every group dim must be even, got {dims}"
        self.dims = tuple(int(d) for d in dims)
        self.base = float(base)
        # YaRN NTK-by-parts config (see :meth:`forward`). ``lengths`` gives each
        # axis' TRAINING coordinate length ``L_train`` (``None`` disables YaRN on
        # that axis); ``alpha`` / ``beta`` are the shared rotations-over-training
        # ramp thresholds. Axis SEMANTICS live entirely with the caller.
        if lengths is not None:
            assert len(lengths) == len(self.dims), \
                f"lengths must have one entry per group ({len(self.dims)}), got {len(lengths)}"
        self.lengths = lengths
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.group_half = [d // 2 for d in self.dims]  # frequencies per group
        # NOTE on naming: the RoPE literature calls this "inv_freq" and calls
        # ``base`` (=10000) the "frequency base", but that is loose terminology.
        # ``base`` is a PERIOD scale (the longest period is ~ 2*pi*base), so
        # ``base ** (2i/d)`` is period-like and its reciprocal below is a true
        # ANGULAR FREQUENCY omega_i (rad per unit coordinate): angle = coord *
        # omega. We therefore name the buffer ``ang_freq`` rather than the
        # misleading ``inv_freq``. omega_0 = 1 (shortest period 2*pi); omega
        # decays geometrically to ~ 1/base (longest period ~ 2*pi*base).
        ang_freq = torch.cat([
            1.0 / base ** (torch.arange(half, dtype=torch.float32) / half)
            for half in self.group_half
        ])
        self.register_buffer("ang_freq", ang_freq, persistent=False)

    def forward(
        self,
        coords: tuple[Tensor, ...],
        ntk_scale: tuple[float, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Build ``(cos, sin)`` rotation tables from per-group coordinates.

        - `coords`: one coordinate tensor per group, each broadcastable to a
            common token shape ``(...,)``. Group ``g``'s coordinate rotates its
            ``d_g // 2`` frequencies; pass ``0`` for an unrotated ``rest`` group.
        - `scale`: optional per-group extension factor ``s_g = L_infer / L_train``
            (one entry per group). YaRN NTK-by-parts is applied to group ``g`` iff
            this module was built with a non-``None`` ``lengths[g]`` AND
            ``s_g > 1``. With ``L = lengths[g]``, each of the group's angular
            frequencies ``omega_i`` is rescaled by how many full rotations
            ``r_i = L * omega_i / (2*pi)`` it completes over the TRAINING length:
              - ``r_i <= alpha`` (long wavelength, under a rotation): full
                Position Interpolation ``omega_i / s_g`` -- keeps the angle inside
                the trained range;
              - ``r_i >= beta`` (short wavelength, wrapped many times): left
                UNTOUCHED -- training already saw the full circle, so keeping the
                frequency preserves fine (adjacent-coordinate) discriminability;
              - linear ramp in between (requires ``beta > alpha``).
            Groups with ``lengths[g] is None`` (or ``s_g <= 1``, or ``scale is
            None``) are left unscaled.

        Returns ``(cos, sin)`` each of shape ``(..., sum(dims) // 2)`` (float32).
        """
        assert len(coords) == len(self.dims), f"expected {len(self.dims)} coords, got {len(coords)}"
        ang_freq_groups = list(self.ang_freq.split(self.group_half))
        if ntk_scale is not None and self.lengths is not None:
            assert len(ntk_scale) == len(self.dims), f"expected {len(self.dims)} scale, got {len(ntk_scale)}"
            two_pi = 2.0 * math.pi
            for g, (length, s) in enumerate(zip(self.lengths, ntk_scale)):
                if length is None or s <= 1.0:
                    continue
                w = ang_freq_groups[g]
                rotations = length * w / two_pi                              # turns over training
                gamma = ((rotations - self.alpha) / (self.beta - self.alpha)).clamp_(0.0, 1.0)  # 0 interp -> 1 keep
                ang_freq_groups[g] = w * ((1.0 - gamma) / s + gamma)
        angle = torch.cat([
            coord[..., None].float() * ang_freq_g
            for coord, ang_freq_g in zip(coords, ang_freq_groups)
        ], dim=-1)  # (..., sum(dims) // 2)
        return angle.cos(), angle.sin()

    @staticmethod
    def apply_rope_interleaved(x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        """Rotate ``x`` pairing adjacent channels ``(2i, 2i+1)`` as (real, imag)."""
        cos, sin = rope
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    @staticmethod
    def apply_rope_half(x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        """Rotate ``x`` pairing split-halves ``(i, i + D/2)`` as (real, imag)."""
        cos, sin = rope
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
