"""Shared varlen (packed) attention metadata.

The encoder / querier stack supports two token layouts:

- **Batched dense** ``(B, N, C)`` (or ``(Q, N, C)``): every sequence has the
  same length, attention runs through ``scaled_dot_product_attention``. No
  varlen metadata is needed -- the whole :class:`VarlenMeta` bundle is ``None``.
- **Packed varlen** ``(N_total, C)``: heterogeneous per-frame sizes concatenated
  along the token axis, attention runs through ``varlen_attn``. The four fields
  below describe the segmentation and are threaded together as one object.

Bundling them avoids passing ``seqlens`` / ``seqlens_t`` / ``cu_seqlens`` /
``max_seqlen`` as four separate arguments through every encoder, block and
attention forward; a dense stream simply passes ``None`` for the whole bundle.
"""

from dataclasses import InitVar, dataclass

import torch
from torch import Tensor


@dataclass
class VarlenMeta:
    """Packed-attention segmentation metadata.

    - ``seqlens``: python ``list[int]`` per-segment token counts, used to
      ``split`` a packed tensor back into its per-frame / per-query chunks.
    - ``cu_seqlens``: int32 ``(S + 1,)`` cumulative segment boundaries
      (prefix-sum of ``seqlens`` with a leading 0), consumed by ``varlen_attn``.
    - ``seqlens_t``: int32 ``(S,)`` tensor form of ``seqlens`` (e.g. for
      ``repeat_interleave`` when building packed time-RoPE).
    - ``max_seqlen``: longest segment length (``max(seqlens)``).

    Construction only requires **one** of ``seqlens`` / ``cu_seqlens`` /
    ``seqlens_t`` -- the remaining fields are derived in :meth:`__post_init__`.
    Pass whichever is already on hand to avoid recompute (and pass a python
    ``seqlens`` list to avoid a host-device sync). ``device`` is only needed
    when constructing from a python ``seqlens`` list alone (no tensor to infer
    it from). A single global segment is just ``VarlenMeta(seqlens=[n_total],
    device=...)``.
    """

    seqlens: list[int] | None = None
    cu_seqlens: Tensor | None = None
    seqlens_t: Tensor | None = None
    max_seqlen: int | None = None
    device: InitVar[torch.device | str | None] = None

    def __post_init__(self, device: torch.device | str | None):
        # Resolve device from any supplied tensor when not given explicitly.
        if device is None:
            if self.cu_seqlens is not None:
                device = self.cu_seqlens.device
            elif self.seqlens_t is not None:
                device = self.seqlens_t.device

        # `seqlens` (python list) is the source of truth for splitting / max.
        # Prefer a caller-provided list; only fall back to a tensor `.tolist()`
        # (host-device sync) when it is the only thing available.
        if self.seqlens is None:
            if self.seqlens_t is not None:
                self.seqlens = self.seqlens_t.tolist()
            elif self.cu_seqlens is not None:
                self.seqlens = torch.diff(self.cu_seqlens).tolist()
            else:
                raise ValueError("VarlenMeta needs one of seqlens / cu_seqlens / seqlens_t.")

        if self.seqlens_t is None or self.cu_seqlens is None:
            assert device is not None, (
                "VarlenMeta could not resolve a device; pass `device=` when "
                "constructing from a python `seqlens` list alone."
            )
        if self.seqlens_t is None:
            self.seqlens_t = torch.tensor(self.seqlens, dtype=torch.int32, device=device)
        if self.cu_seqlens is None:
            s = 0
            cu = [0]
            for n in self.seqlens:
                s += n
                cu.append(s)
            self.cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
        if self.max_seqlen is None:
            self.max_seqlen = max(self.seqlens)
