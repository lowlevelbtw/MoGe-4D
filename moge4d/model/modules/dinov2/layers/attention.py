# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging
import os
import warnings
from typing import *

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn

from ...varlen import VarlenMeta
from ...rope import apply_rope_half, apply_rope_interleaved


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        rope_layout: Literal["half", "interleaved"] | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.rope_layout = rope_layout
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(self, q: Tensor, k: Tensor, rope: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        if self.rope_layout is None:
            raise ValueError("Attention.apply_rope: `rope_layout` must be set to use RoPE.")
        
        rope_cos, rope_sin = rope
        rope_h = (rope_cos[:, None, :], rope_sin[:, None, :])  # (..., 1, Dh//2)
        if self.rope_layout == "half":
            q = apply_rope_half(q, rope_h)
            k = apply_rope_half(k, rope_h)
        elif self.rope_layout == "interleaved":
            q = apply_rope_interleaved(q, rope_h)
            k = apply_rope_interleaved(k, rope_h)
        else:
            raise ValueError(f"Unsupported rope_layout: {self.rope_layout}")
        return q, k

    def forward(self, x: Tensor, varlen: VarlenMeta | None = None, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        """Self-attention with two supported layouts:

        - Batched dense (``varlen is None``): 
            -``x`` is ``(B, N, C)`` (all sequences equal length); uses ``scaled_dot_product_attention``.
            -`rope` is a precomputed (cos, sin) tuple of shape ``(B, N, Dh // 2)`` for the dense path.
        - Packed varlen (``varlen`` given): 
            - ``x`` is ``(N_total, C)`` packedtokens across the batch; uses ``varlen_attn``
            - ``rope`` is a precomputed (cos, sin) tuple of shape ``(N_total, Dh // 2)`` for the packed path.

        """
        H = self.num_heads
        if varlen is None:
            # (B, N, 3, H, Dh) -> 3 x (B, H, N, Dh)
            B, N, C = x.shape
            Dh = C // H
            q, k, v = self.qkv(x).reshape(B, N, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(0)
            if rope is not None:
                q, k = self.apply_rope(q, k, rope)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2).reshape(B, N, C)
            out = self.proj(out)
            out = self.proj_drop(out)
            return out

        N_total, C = x.shape
        Dh = C // H
        # (N_total, 3, H, Dh) -> 3 x (N_total, H, Dh)
        q, k, v = self.qkv(x).reshape(N_total, 3, H, Dh).unbind(1)
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        out = varlen_attn(q, k, v, varlen.cu_seqlens, varlen.cu_seqlens, varlen.max_seqlen, varlen.max_seqlen)
        out = out.reshape(N_total, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out
